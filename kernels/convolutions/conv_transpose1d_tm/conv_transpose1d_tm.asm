{#- ==========================================================================
    conv_transpose1d_tm.asm -- time-major ConvTranspose1d(k 4, stride 2, pad 1): y[2m] = b + W1 x[m] + W3 x[m-1], y[2m+1] = b + W2 x[m] + W0 x[m+1], FP32

    DP3 / Diffusion Policy's Upsample1d, torch ConvTranspose1d(cin, cout, 4,
    stride 2, padding 1): t_out = 2 t_in, and with Wk = w[:, :, k]^T
        y[2m]     = b + W1 x[m] + W3 x[m - 1]
        y[2m + 1] = b + W2 x[m] + W0 x[m + 1]       (x zero outside [0, t_in))
    (from y[j] = SUM_{m, k: j = 2m - 1 + k} w[i, o, k] x[m, i]; test_ checks
    it against torch). Each output parity is a stride-1, 2-tap Conv1d over x:
    even rows taps (x[m-1], x[m]) with (W3, W1), odd rows (x[m], x[m+1]) with
    (W2, W0). k, stride and pad are fixed by the op; cin, cout and t_in reach
    the program only through CRs: one binary for every shape.

    LAYOUT (time-major: channels in the lanes)
      x   ["t_in", "cin"]: row m * ct_in + it (ct_in = ceil(cin / 128)).
      w   ["cin", "cout", 4] torch's ConvTranspose1d weight, packed by pack.py
          (conv_transpose1d_tm_weights): row ((p * ct_out + ot) * 2 + kk) *
          cin + i holds w[i, ot*128 + j, KMAP[p][kk]] in lane j, KMAP = ((3,
          1), (2, 0)): parity p, its taps kk = 0, 1 in x order.
      b   ["cout"]: ceil(cout / 128) rows. y ["2 * t_in", "cout"]: row j *
          ct_out + ot.

    MAPPING and LOOPS are conv1d_tm's (see its header): one output row in
    R_ACC, bias by MULT.VE .FIRST, one MULT.RC.VE per (tap in range, input
    channel) with the weight row in R_CYCLIC slot 0 and x[t', i] by element
    index from R0, one x-row word per (t', tile), two words a row (store,
    prime), the row machinery twice (ct_in = 1 or > 1, picked at start).
    Only the output-step update differs: step j has tlo = j // 2 - 1 + j % 2
    (the first tap's x step) and weight offset wpar = (j % 2) * ct_out * 2 *
    cin; even -> odd adds 1 to tlo, odd -> even keeps it. Taps clipped at the
    ends (m - 1 < 0 at j = 0, m + 1 = t_in at j = 2 t_in - 1) are skipped by
    the same run-time bounds: no padded copy, no wasted MULT.
    CYCLES = SUM_j [ct_out * (ntaps(j) * (cin + ct_in) + 3) + 2 (j > 0) + 2
             + 1 (j = 0) + 1 (j = 2 t_in - 1)] + 7 + (ct_in > 1),
    ntaps = 2 but at the two end steps (1); test_ checks it exactly.
    SLOT FLOOR: as conv1d_tm, LOAD = ntaps * (cin + ct_in) + 1 a row (one
    weight row per MULT, one x row per (t', tile), the bias); 2 words a row
    over it. Splitting by parity is what keeps it there: the zero-stuffed
    form (a 4-tap conv over x upsampled with zeros) would spend half its
    MULTs on zeros.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 w, CR4 b, CR5 y, CR6 ctl = ct_in - 1, CR7 lbl = last-tile
      lanes - 2, CR8 steps (.L ct_in, .H cin), CR9 xlim (.L 2 ct_in - 1, .H
      t_in ct_in - 1), CR10 par = ct_out * 2 * cin, CR11 wblock = 2 cin,
      CR12 ctl_out = ct_out - 1, CR13 ylast = 2 t_in ct_out - 1, CR15 DS
      (.L) and QF (.H). Every LR read is set first; R_ACC is seeded by .FIRST.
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
{%- set wpar = "LR14" %}   {#- the parity's weight offset: 0 or par -#}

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
{#- next output step: an even step is followed by its odd one (tlo + 1);
    after an odd step the next even one keeps tlo; done after the last y row #}
step_{{s}}:
    SET {{bo}} CR0 ;
    LD.MULT R1 {{zero}} {{cr.b}} ;
    BEQ {{wpar}} CR0 odd_{{s}} ;;
    SET {{wpar}} CR0 ;
    BGE.S {{yp}} {{cr.ylast}} done ;;
first_{{s}}:
    SUB {{xr0}} {{xb}} CR1 ; ADD {{ws}} {{wpar}} CR0 ; ADD {{xl}} {{xb}} {{cr.xlim}}.L ;
    BGE.S {{xb}} CR0 clamp_{{s}} ;;
    SUB {{xr0}} {{zero}} CR1 ; ADD {{ws}} {{wpar}} {{wn}} ;;     {#- j = 0: skip x[-1] #}
clamp_{{s}}:
    BLE.S {{xl}} {{cr.xlim}}.H row_{{s}} ;;
    SET {{xl}} {{cr.xlim}}.H ; B row_{{s}} ;;                   {#- the last step: skip x[t_in] #}
odd_{{s}}:
    ADD {{xb}} {{xb}} {{cr.steps}}.L ; SUB {{wn}} {{wn}} {{cr.steps}}.H ;
    ADD {{wpar}} {{wpar}} {{cr.par}} ; B first_{{s}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SET {{wpar}} CR0 ;;
    SUB {{yp}} {{zero}} CR1 ; SUB {{xb}} {{zero}} {{cr.steps}}.L ; SET {{wn}} {{cr.steps}}.H ;
    LD.MULT R1 {{zero}} {{cr.b}} ;;                             {#- tlo = -1 at j = 0 #}
    SET {{bo}} CR0 ;
    BEQ {{cr.ctl}} CR0 first_one ;;
    B first_multi ;;
{{ path("multi", true) }}
{{ path("one", false) }}
done:
    HALT ;;
