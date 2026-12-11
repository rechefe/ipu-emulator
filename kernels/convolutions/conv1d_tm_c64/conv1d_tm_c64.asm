{#- ==========================================================================
    conv1d_tm_c64.asm -- time-major Conv1d for cout <= 64, two output steps an
    accumulator row, y[t, o] = b[o] + SUM_{i, kk} w[o, i, kk] * x[t*stride + kk - pad, i], FP32

    conv1d_tm's variant for the narrow levels of a temporal UNet (NoMaD's and
    Diffusion Policy's 64-channel blocks): conv1d_tm puts one output step's
    channels in the lanes, so at cout = 64 half the lanes multiply zero
    weights. Here an accumulator row holds a PAIR of output steps, lanes 0-63
    step t = 2p, lanes 64-127 step t + 1. One x scalar x[t', i] feeds both:
    it is tap d of step t and tap d - stride of step t + 1 (t' = t*stride +
    d - pad), so the weight row of union tap d is [w[:, i, d] | w[:, i, d -
    stride]] (zero where a tap is out of 0 .. k - 1). A pair reads the union
    of the two windows, ku = k + stride taps, against 2 k for two rows: at
    k 5 stride 1, 6 / 10 of conv1d_tm's MULTs (k 3 stride 2: 5 / 6).
    Same x, b, y layouts as conv1d_tm (one step a row, channels in the lanes,
    zero past cout): a drop-in, nothing around it repacks.

    THE PAIR IS conv1d_tm WITH ku TAPS AND STRIDE 2 stride: its tap bounds,
    edge clamps and walks (one weight row and one x scalar a MULT.RC.VE, an
    x row a crossing) are conv1d_tm's code with ct_out = 1; the step is a
    pair. Taps outside [0, t_in) contribute nothing (zero padding).

    SPLIT: the pair row is stored to the scratch row pb, reloaded into
    R_CYCLIC slot 1 and written as two y rows, each a MULT.RC.VE by 1.0
    under R_MASK slot 1 (lanes 0-63): the window at element 128 (step t) and
    at 192 (step t + 1: slot 1's upper half). An odd t_out drops the last
    pair's upper half (the conv one step past the end; never stored), and
    that pair's walk stops at the lower step's last tap (xend = min(t_in,
    tlo + k), the clamp CR9.H: earlier pairs never reach it).

    LAYOUT (kernel.toml binds every table)
      x   ["t_in", "cin"]: row t * ct_in + it, channels it*128 .. (conv1d_tm's)
      w   ["cout", "cin", "k"] packed by pack.py (conv1d_tm_c64_weights): row
          d * cin + i, d = 0 .. ku - 1: lane j < 64 w[j, i, d], lane 64 + j
          w[j, i, d - stride]; zero out of range and past cout.
      b   ["cout"]: one row, lanes o and 64 + o (conv1d_tm_c64_bias).
      y   ["t_out", "cout"]: row t, lanes past cout 0 (conv1d_tm's).
      pb  scratch, one row: the pair. lanes: the R_MASK image (gen.py).

    CYCLES = 7 + (ct_in > 1) + (pad = 0) + (t_out even)
             + SUM_p [ntaps(p) * (cin + ct_in) + 5 + (tlo < 0) + (tlo + ku > xend)]
             + 2 (npairs - 1)
    with tlo = 2 p stride - pad, ntaps(p) = min(ku, xend - tlo) - max(0, -tlo)
    the union taps in range, xend = t_in (t_out even)
    (test_conv1d_tm_c64 checks it exactly). conv1d_tm spends ntaps * (cin +
    ct_in) + 6 .. 9 a STEP; here 7 .. 9 a pair.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 w, CR4 b, CR5 y, CR6 ctl = ct_in - 1, CR7 lbl = last-tile
      lanes - 2, CR8 steps (.L 2 stride ct_in, .H 2 stride cin), CR9 xlim
      (.L ku ct_in - 1, .H xend ct_in - 1), CR10 start (.L -pad ct_in, .H
      pad cin), CR11 pairs (.L npairs, .H t_out % 2), CR12 pb, CR13 lanes,
      CR15 DS (.L, all lanes) and QF (.H).
    The program sets every LR it reads; R_ACC is seeded by .FIRST; nothing
    is multiplied before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead); ACTIVATE.QUANTIZE stores this word's R_ACC.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, bias / pb row 0 -#}
{%- set lane = "LR1" %}    {#- element index of x[t', i] in R0 -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set tile = "LR4" %}    {#- x tiles begun in this tap (multi path) -#}
{%- set c126 = "LR5" %}    {#- the full tile's lane bound, 128 - 2 -#}
{%- set c128 = "LR6" %}    {#- 128: R1 in Ra, R_CYCLIC slot 1 -#}
{%- set xr0 = "LR7" %}     {#- the pair's first x row - 1 -#}
{%- set xl = "LR8" %}      {#- the pair's last x row -#}
{%- set ws = "LR9" %}      {#- the pair's first weight row -#}
{%- set yp = "LR10" %}     {#- y row -#}
{%- set pc = "LR11" %}     {#- pairs done -#}
{%- set xb = "LR12" %}     {#- tlo * ct_in -#}
{%- set wn = "LR13" %}     {#- -tlo * cin -#}
{%- set c192 = "LR14" %}   {#- 192: slot 1's upper half -#}

{%- macro split(rc) -%}
    INC {{yp}} 1 ;
    MULT.RC.VE {{rc}} CR1 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}}
{%- endmacro %}

{%- macro path(s, multi) %}
{%- if multi %}
full_{{s}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} full_{{s}} ;;
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ; INC {{tile}} 1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{tile}} {{cr.ctl}} full_{{s}} ;;
{%- endif %}
last_{{s}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ; SET {{tile}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{cr.lbl}} last_{{s}} ;;
xrow_{{s}}:
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{xp}} {{xl}} {{ "full_" if multi else "last_" }}{{s}} ;;
{#- pair end: store the pair, step tlo by 2 stride #}
    INC {{pc}} 1 ; ADD {{xb}} {{xb}} {{cr.steps}}.L ; SUB {{wn}} {{wn}} {{cr.steps}}.H ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.pb}} {{zero}} ;;
{#- reload it into slot 1; the next pair's bounds; the last pair -> fin #}
    SUB {{xr0}} {{xb}} CR1 ; ADD {{xl}} {{xb}} {{cr.xlim}}.L ; SET {{ws}} CR0 ;
    LD.MULT.CYCLIC {{zero}} {{cr.pb}} {{c128}} ;
    BGE.S {{pc}} {{cr.pairs}}.L fin ;;
{{ split(c128) }} ;;
{{ split(c192) }} ;
    BGE.S {{xb}} CR0 clamp_{{s}} ;;
lclip_{{s}}:
    SUB {{xr0}} {{zero}} CR1 ; ADD {{ws}} {{wn}} CR0 ;;         {#- tlo < 0: skip kmin taps #}
clamp_{{s}}:
    BLE.S {{xl}} {{cr.xlim}}.H row_{{s}} ;;
    SET {{xl}} {{cr.xlim}}.H ;;                                  {#- taps past t_in #}
{#- pair start: prime the first weight, R_ACC = bias #}
row_{{s}}:
    ADD {{wp}} {{ws}} CR0 ; ADD {{xp}} {{xr0}} CR0 ; SET {{tile}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    B xrow_{{s}} ;;
entry_{{s}}:
    SUB {{xr0}} {{xb}} CR1 ; ADD {{xl}} {{xb}} {{cr.xlim}}.L ; SET {{ws}} CR0 ;
    BLT.S {{xb}} CR0 lclip_{{s}} ;;
    B clamp_{{s}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SET {{c192}} CR0 ;;
    INC {{c192}} 192 ; SUB {{yp}} {{zero}} CR1 ; SET {{pc}} CR0 ;
    LD.MULT R1 {{zero}} {{cr.b}} ;;
    SET {{xb}} {{cr.start}}.L ; SET {{wn}} {{cr.start}}.H ;
    LD.MASK {{zero}} {{cr.lanes}} ;
    BEQ {{cr.ctl}} CR0 entry_one ;;
    B entry_multi ;;
{{ path("multi", true) }}
{{ path("one", false) }}
{#- the last pair: step t, then t + 1 unless t_out is odd #}
fin:
{{ split(c128) }} ;
    BNE {{cr.pairs}}.H CR0 done ;;
{{ split(c192) }} ;;
done:
    HALT ;;
