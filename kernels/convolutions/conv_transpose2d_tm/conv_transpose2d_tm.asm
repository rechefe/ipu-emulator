{#- ==========================================================================
    conv_transpose2d_tm.asm -- pixel-major ConvTranspose2d, kernel = stride = k, padding 0:
    y[k y + dy, k x + dx] = act(b + W[dy, dx] x[y, x]), FP32

    PointPillars' neck deconvs (128 -> 128 k2, 256 -> 128 k4), Depth
    Anything's DPT reassemble (4x4 s4, 2x2 s2), SAM 2's mask-decoder ConvTs
    (2x2 s2). With kernel = stride the k x k output windows do not overlap:
    output pixel (Y, X) is input pixel (Y // k, X // k) times the sub-pixel
    slice W[dy, dx] = w[:, :, Y % k, X % k]^T, one tap. Today's route, a 1x1
    GEMM to k^2 cout then a pixel-shuffle regroup, writes rows in the wrong
    order; here each output row is written at its upsampled position, so the
    regroup pass disappears. cin, cout, h_in, w_in, k and act reach the
    program only through CRs: one binary for every shape.

    LAYOUT (pixel-major: channels in the lanes)
      x  ["h_in", "w_in", "cin"]: row (y w_in + x) ct_in + it.
      w  ["cin", "cout", k, k] torch's, packed by pack.py: row ((dy k + dx)
         ct_out + ot) cin + i holds w[i, 128 ot + j, dy, dx] in lane j.
      b  ["cout"], packed k^2 times: row (dy k + dx) ct_out + ot.
      y  ["k h_in", "k w_in", "cout"]: row (Y w_out + X) ct_out + ot.

    MAPPING (gemm_tm's VE tile): one output row-tile in R_ACC, seeded with
    the bias row (MULT.VE of R1, .FIRST), then per input channel i one
    MULT.RC.VE of the weight row (R_CYCLIC slot 0) by x[y, x, i] (element i %
    128 of R0), ct_in - 1 x-tile reloads, one store word. LOOPS: per input
    row y, per run (dy, dx, ot) (run index r = bias row, weight rows r cin ..),
    per input pixel x: the run's rows sit p = k ct_out apart in y and its
    weight rows are the same cin for every x. x is the innermost loop so the
    bias row stays in R1 for the whole run and the store word rewinds the
    weight walk by cin (the only reload of a weight row). Within an input row
    y the runs (dy, dx, ot) are in y order: the run after r starts one y row
    later (dx, ot) or, after the last of a dy, one output row down.
    CYCLES = 4 + act + R (cin + ct_in + 1) + 2 h_in k^2 ct_out + 2 h_in,
    R = k^2 h_in w_in ct_out the y rows; test_ pins it.
    SLOT FLOOR: one MULT a word in the MAC words, one weight row a MAC (the
    LOAD floor): cin + ct_in + 1 a row is gemm_tm's VE tile with a seed.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]): CR2 x, CR3 w, CR4 b,
    CR5 y, CR6 (.L ct_in, .H ct_in - 1), CR7 (.L last tile lanes - 2, .H p),
    CR8 cin, CR9 w_in p - 1, CR10 p - 1, CR11 w_in ct_in, CR12 (w_in - 1)
    ct_in, CR13 k^2 ct_out - 1, CR14 h_out w_out ct_out - p, CR15 (.L DS, .H
    act). QF is CR0.L (FP32 ignores it). Every LR read is set first; R_ACC
    is seeded by .FIRST.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead). The y pointer is pre-offset by -p (the store word adds p).
========================================================================== -#}
{%- set DS = cr.mode ~ ".L" %}
{%- set ACT = cr.mode ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set CT_IN = cr.ct ~ ".L" %}
{%- set CTL = cr.ct ~ ".H" %}
{%- set LBL = cr.lp ~ ".L" %}
{%- set P = cr.lp ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, R0 in Ra -#}
{%- set lane = "LR1" %}    {#- element index of x[y, x, i] in R0 -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row (reloads) -#}
{%- set tc = "LR4" %}      {#- x tiles begun in this row-tile -#}
{%- set c126 = "LR5" %}    {#- the full tile's lane bound, 128 - 2 -#}
{%- set c128 = "LR6" %}    {#- 128: R1 in Ra -#}
{%- set xb = "LR7" %}      {#- this pixel's first x row -#}
{%- set yp = "LR8" %}      {#- y row (pre-offset by -p) -#}
{%- set bo = "LR9" %}      {#- run index = bias row -#}
{%- set xr0 = "LR10" %}    {#- the input row's first x row -#}
{%- set xl = "LR11" %}     {#- the input row's last pixel's first x row -#}
{%- set gend = "LR12" %}   {#- the run that ends this dy -#}

{%- macro path(s, fn) %}
ts_{{s}}:
    SUB {{lane}} {{zero}} CR1 ; SET {{tc}} CR1 ;
    LD.MULT R0 {{xb}} {{cr.x}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{CTL}} CR0 last_{{s}} ;;
full_{{s}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} full_{{s}} ;;
    ADD {{xp}} {{xb}} {{tc}} ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{tc}} {{CTL}} full_{{s}} ;;
last_{{s}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{LBL}} last_{{s}} ;;
{#- row-tile end: store at the next y row of the run, rewind the weights;
    the next input pixel, or the run is done #}
    ADD {{yp}} {{yp}} {{P}} ; ADD {{xb}} {{xb}} {{CT_IN}} ; SUB {{wp}} {{wp}} {{cr.cin}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{yp}} ;
    BLT.S {{xb}} {{xl}} ts_{{s}} ;;
{#- run end: back to the row's first pixel, the next run's weights and bias #}
    SET {{xb}} {{xr0}} ; ADD {{wp}} {{wp}} {{cr.cin}} ; INC {{bo}} 1 ;
    LD.MULT R1 {{bo}} {{cr.b}} ;
    BEQ {{bo}} {{gend}} dy_{{s}} ;;
    SUB {{yp}} {{yp}} {{cr.wpm1}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    B ts_{{s}} ;;
{#- the dy's last run: one output row down; the next dy, or the next input row #}
dy_{{s}}:
    SUB {{yp}} {{yp}} {{cr.pm1}} ; ADD {{gend}} {{gend}} {{P}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    BLE.S {{bo}} {{cr.lastb}} ts_{{s}} ;;
    ADD {{xr0}} {{xr0}} {{cr.xrow}} ; ADD {{xl}} {{xl}} {{cr.xrow}} ; SET {{bo}} CR0 ;
    LD.MULT R1 {{zero}} {{cr.b}} ;
    BGE.S {{yp}} {{cr.yend}} done ;;
    SET {{xb}} {{xr0}} ; SET {{wp}} CR0 ; SET {{gend}} {{cr.pm1}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.w}} {{zero}} ;
    B ts_{{s}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SET {{xr0}} CR0 ;;
    SET {{xb}} CR0 ; SET {{xl}} {{cr.xlast0}} ; SET {{wp}} CR0 ;
    LD.MULT R1 {{zero}} {{cr.b}} ;;
    SET {{bo}} CR0 ; SET {{gend}} {{cr.pm1}} ; SUB {{yp}} {{zero}} {{P}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    BEQ {{ACT}} CR0 ts_id ;;
    B ts_relu ;;
{{ path("id", "identity") }}
{{ path("relu", "relu") }}
done:
    HALT ;;
