{#- ==========================================================================
    conv1d_tm.asm -- time-major Conv1d, y[t, o] = b[o] + SUM_{i, kk} w[o, i, kk] * x[t*stride + kk - pad, i], FP32

    The DP3 / Diffusion Policy temporal UNet's convolutions: Conv1dBlock (k 5,
    pad 2), Downsample1d (k 3, stride 2, pad 1), the residual and final 1x1
    convs (k 1). Taps outside [0, t_in) contribute nothing (zero padding).
    One binary for every shape: cin, cout, t_in, k, stride and pad reach the
    program only through CRs (no Jinja on a shape).

    LAYOUT (time-major: channels in the lanes, kernel.toml binds every table)
      x   ["t_in", "cin"]: row t * ct_in + it holds channels it*128 .. of step
          t (ct_in = ceil(cin / 128)), zero past cin.
      w   ["cout", "cin", "k"] packed by pack.py (conv1d_tm_weights): row
          (ot * k + kk) * cin + i holds w[ot*128 + j, i, kk] in lane j. The
          host packs the constant torch weight once.
      b   ["cout"]: ceil(cout / 128) rows, lane o % 128.
      y   ["t_out", "cout"]: row t * ct_out + ot, t_out = (t_in + 2 pad - k)
          // stride + 1. Lanes past cout hold 0 (zero weights and bias).

    MAPPING: one output row (t, ot) is accumulated in R_ACC. R_ACC = b[ot]
    (MULT.VE of R1 = the bias row, .FIRST), then for every tap kk in range and
    every input channel i one MULT.RC.VE: the weight row w[ot, kk, i] (128
    output channels) in R_CYCLIC slot 0 times the scalar x[t', i], element
    i % 128 of R0 = x row (t', i // 128). The rows of the taps in range are
    contiguous in both x (t' then it) and w (kk then i), so one walk serves
    them: the weight pointer steps every word, the x pointer once per x row.

    EDGE TAPS: run-time tap bounds, no padded copy and no wasted MULT. Per
    output step, with tlo = t*stride - pad, kmin = max(0, -tlo) and kend =
    min(k, t_in - tlo): the first x row is max(tlo, 0) * ct_in, the last
    min(tlo + k, t_in) * ct_in - 1, and the first weight row of block ot is
    ot * k * cin + kmin * cin. The program keeps xb = tlo * ct_in and wn =
    -tlo * cin (stepped by stride * ct_in, stride * cin per step) and clamps
    with two branches. pad < k (pad_ok) so every step has a tap in range.

    LOOPS (words; MULT and LOAD are the busy slots):
      inner  1 word per (tap, channel): INC lane, INC wp, LD.MULT.CYCLIC the
             NEXT weight row, MULT.RC.VE the current one, ACC.ADD, BLT.S.
             full_*: 128 lanes (an x tile not the last); last_*: the last
             tile's cin - 128 (ct_in - 1) lanes.
      x row  1 word: LD.MULT R0 the next x row (the LOAD slot is the only
             one free of weights), reset lane; COND picks the next loop:
             after a full tile, full or last (tile counter vs ct_in - 1);
             after the last tile, the next tap's first tile or row end
             (x pointer vs the step's last x row). The next tap's first tile
             is full when ct_in > 1 and last when ct_in = 1, so the program
             holds the row machinery twice (path "multi" and "one", one
             macro) and picks the path once at start: no shape in Jinja.
      row    2 words: store R_ACC (ACTIVATE.QUANTIZE identity) and load the
             next bias row; prime slot 0 with the next row's first weight
             and R_ACC = bias.
      step   2 to 5 words per output step t: 1 (t > 0) + 2 + 1 (tlo < 0)
             + 1 (tlo + k > t_in).
    CYCLES = SUM_t [ct_out * (ntaps(t) * (cin + ct_in) + 3) + step words]
             + 5 + (ct_in > 1)      (test_conv1d_tm checks it exactly).
    Measured (kernel.toml [benchmark]): 512 -> 512 T16 k5 152 985 cycles
    (99.1% MULT busy, LOAD floor + 0.12%); 2048 T4 462 549 (+0.03%); 26 ->
    512 T16 8 240 (+2.3%: per-step overhead against 26-word taps).
    SLOT FLOOR: MULT needs one word per (t, ot, i, tap in range) + 1 bias;
    LOAD needs one weight row per MULT (a weight row serves one output row:
    there is one accumulator, so no reuse across t) plus one x row per
    (t', it) and the bias row: LOAD = ntaps * (cin + ct_in) + 1 a row, the
    binding slot. The program loads in every word; its row costs the LOAD
    floor + 2 (the speculative x row and the last weight prefetch): 0.1% at
    cin 512. Over the MULT floor it is ct_in / cin: 0.8% at cin >= 128, 4%
    at cin = 26.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 w, CR4 b, CR5 y, CR6 ctl = ct_in - 1, CR7 lbl = last-tile
      lanes - 2, CR8 steps (.L stride*ct_in, .H stride*cin), CR9 xlim (.L
      k*ct_in - 1, .H t_in*ct_in - 1), CR10 start (.L -pad*ct_in, .H
      pad*cin), CR11 wblock = k*cin, CR12 ctl_out = ct_out - 1, CR13 ylast =
      t_out*ct_out - 1, CR15 DS (.L, all lanes) and QF (.H).
    The program sets every LR it reads; R_ACC is seeded by .FIRST; nothing
    is multiplied before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead). Store and load pointers start one before their first row.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, bias row 0 -#}
{%- set lane = "LR1" %}    {#- element index of x[t', i] in R0 -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set tile = "LR4" %}    {#- x tiles begun in this tap (multi path) -#}
{%- set c126 = "LR5" %}    {#- the full tile's lane bound, 128 - 2 -#}
{%- set c128 = "LR6" %}    {#- 128: R1 in Ra -#}
{%- set xr0 = "LR7" %}     {#- the step's first x row - 1 -#}
{%- set xl = "LR8" %}      {#- the step's last x row -#}
{%- set ws = "LR9" %}      {#- the row's first weight row -#}
{%- set yp = "LR10" %}     {#- y row -#}
{%- set bo = "LR11" %}     {#- output tile = bias row -#}
{%- set xb = "LR12" %}     {#- tlo * ct_in -#}
{%- set wn = "LR13" %}     {#- -tlo * cin -#}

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
{#- row end: store y, load the next bias row; last output tile -> next step #}
    INC {{yp}} 1 ; INC {{bo}} 1 ; ADD {{ws}} {{ws}} {{cr.wblock}} ;
    LD.MULT R1 {{bo}} {{cr.b}} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BGE.S {{bo}} {{cr.ctl_out}} step_{{s}} ;;
{#- row start: prime the first weight, R_ACC = bias #}
row_{{s}}:
    ADD {{wp}} {{ws}} CR0 ; ADD {{xp}} {{xr0}} CR0 ; SET {{tile}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    B xrow_{{s}} ;;
{#- next output step: tlo += stride; done after the last y row #}
step_{{s}}:
    ADD {{xb}} {{xb}} {{cr.steps}}.L ; SUB {{wn}} {{wn}} {{cr.steps}}.H ; SET {{bo}} CR0 ;
    LD.MULT R1 {{zero}} {{cr.b}} ;
    BGE.S {{yp}} {{cr.ylast}} done ;;
first_{{s}}:
    SUB {{xr0}} {{xb}} CR1 ; SET {{ws}} CR0 ; ADD {{xl}} {{xb}} {{cr.xlim}}.L ;
    BGE.S {{xb}} CR0 clamp_{{s}} ;;
    SUB {{xr0}} {{zero}} CR1 ; ADD {{ws}} {{wn}} CR0 ;;         {#- tlo < 0: skip kmin taps #}
clamp_{{s}}:
    BLE.S {{xl}} {{cr.xlim}}.H row_{{s}} ;;
    SET {{xl}} {{cr.xlim}}.H ; B row_{{s}} ;;                   {#- taps past t_in #}
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SUB {{yp}} {{zero}} CR1 ;;
    SET {{xb}} {{cr.start}}.L ; SET {{wn}} {{cr.start}}.H ; SET {{bo}} CR0 ;
    LD.MULT R1 {{zero}} {{cr.b}} ;
    BEQ {{cr.ctl}} CR0 first_one ;;
    B first_multi ;;
{{ path("multi", true) }}
{{ path("one", false) }}
done:
    HALT ;;
