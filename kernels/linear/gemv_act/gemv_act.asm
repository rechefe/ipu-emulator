{#- ==========================================================================
    gemv_act.asm -- small-batch linear with activations, y[b, o] = act_out(bias[o] + SUM_i w[o, i] * act_in(x[b, i])), FP32

    DP3 / Diffusion Policy's linears that are not convolutions: the diffusion
    step encoder (Linear 128 -> 512, Mish, Linear 512 -> 128), the 12 FiLM
    cond encoders (Mish(cond[384]) -> Linear 384 -> 2C, C = 512 / 1024 /
    2048), the obs encoder's state_mlp (24 -> 64, ReLU, 64 -> 64) and
    final_projection (256 -> 64) at batch 2. act_in and act_out are each
    none (0), relu (1) or mish (2), chosen at run time from CR halves: one
    binary for every shape AND every activation pair.

    LAYOUT (features in the lanes, time-major like conv1d_tm; kernel.toml)
      x   ["batch", "in"]: row b * ct_in + it holds features it*128 .. of
          batch row b (ct_in = ceil(in / 128)), zero past in.
      w   ["out", "in"] (torch's Linear weight) packed by pack.py
          (gemv_weights): row ot * in + i holds w[ot*128 + j, i] in lane j,
          zero past out. One spare row after it (overhead_rows).
      b   ["out"]: ceil(out / 128) rows, lane o % 128.
      y   ["batch", "out"]: row b * ct_out + ot. Lanes past out hold
          act_out(0) = 0 (zero weights and bias).
      ax  scratch, x's layout: act_in(x), written once per call.

    MAPPING: output tile (b, ot) is accumulated in the one R_ACC.
    R_ACC = bias[ot] (MULT.VE of R1 = the bias row, .FIRST), then per input
    feature i one MULT.RC.VE: the weight row (ot, i) in R_CYCLIC slot 0
    times the scalar ax[b, i], element i % 128 of R0 = ax row (b, i // 128).
    The weight pointer steps every word, across tiles too; R0 is reloaded
    once per 128 features.

    PASSES (words)
      act_in  2 words per x row: LD.MULT R0, then pass it through the
              multiplier (MULT.VE x 1.0, .FIRST) into ACTIVATE.EXACT fn -> ax.
              B * ct_in rows: 6 words for a cond encoder.
      inner   1 word per (tile, feature): INC lane, INC wp, LD.MULT.CYCLIC
              the NEXT weight row, MULT.RC.VE the current one, ACC.ADD,
              BLT.S. full: 128 lanes (an ax tile not the last); last: the
              last tile's in - 128 (ct_in - 1) lanes (bound lbl).
      ax row  1 word: LD.MULT R0 the next ax row, reset lane; COND picks
              the next loop (tile counter vs ct_in - 1: full or last).
      tile    2 words: TS (R0 = the tile's first ax row, R_ACC = bias,
              n = 1 goes straight to last) and TE (ACTIVATE.EXACT act_out
              stores y, loads the next bias row into R1).
      batch   2 words: bias row 0, weight row 0 (the pointers restart).
    The act_out store is the only word that differs by activation, so the
    GEMV body is held three times (one macro) and picked once at start; the
    act_in pass likewise. 37 words in all.

    CYCLES = 6 + 2 (act_in > 0) + 2 B ct_in + (act_out > 0) + (act_out = 2)
             + B (2 + ct_out (in + ct_in + 1))
    (test_gemv_act checks it exactly.) Measured ([benchmark]; util =
    B in out / (cycles 128)): cond encoder 384 -> 1024 3120 cycles (98.5%),
    -> 2048 6224 (98.7%), -> 4096 12432 (98.8%), all 12 concatenated
    384 -> 28672 86928 (99.0%); step encoder 128 -> 512 532 (96.2%),
    512 -> 128 533 (96.1%); batch 2: 24 -> 64 67 (35.8%), 64 -> 64 146
    (43.8%), 256 -> 64 536 (47.8%: out = 64 fills half the lanes).

    SLOT FLOOR: MULT needs in + 1 words a tile (in MACs + the bias); LOAD
    needs one weight row per MAC (one accumulator: a weight row serves one
    (b, ot) only, so batch > 1 cannot reuse it -- R_ACC is the limit, not
    R_CYCLIC) + the bias row + ct_in ax rows: in + ct_in + 1, the binding
    slot. The tile loop is AT that LOAD floor (it loads in every word);
    over the MULT floor it is ct_in / (in + 1), 0.78% at any in a
    multiple of 128. Keeping the ax rows resident in R0/R1 (bias moved to an
    R_CYCLIC slot) would save ct_in words a tile only for in <= 256: not
    taken (a second code path for < 1%). Utilisation is also bounded by the
    lane padding of out: out = 64 fills half the lanes.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 w, CR4 b, CR5 y, CR6 ax, CR7 acts (.L act_in, .H act_out),
      CR8 ct_in, CR9 ctl = ct_in - 1, CR10 lbl = last-tile lanes - 2,
      CR11 ctl_out = ct_out - 1, CR12 ylast = B ct_out - 1, CR13 xlast =
      B ct_in - 1, CR15 DS (.L, all lanes) and QF (.H).
    The program sets every LR it reads; R_ACC is seeded by .FIRST; nothing
    is multiplied before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead). Store and load pointers start one before their first row.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set ACT_IN = cr.acts ~ ".L" %}
{%- set ACT_OUT = cr.acts ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, R0 in Ra -#}
{%- set lane = "LR1" %}    {#- element index of ax[b, i] in R0 -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- ax row -#}
{%- set tc = "LR4" %}      {#- ax tiles begun in this output tile -#}
{%- set c126 = "LR5" %}    {#- the full tile's lane bound, 128 - 2 -#}
{%- set c128 = "LR6" %}    {#- 128: R1 in Ra -#}
{%- set xb = "LR7" %}      {#- this batch row's first ax row -#}
{%- set yp = "LR8" %}      {#- y row -#}
{%- set bo = "LR9" %}      {#- output tile = bias row -#}
{%- set rp = "LR10" %}     {#- act_in pass: x row -#}
{%- set ap = "LR11" %}     {#- act_in pass: ax row -#}

{#- act_in pass: ax = fn(x), 2 words a row #}
{%- macro act_pass(name, fn, last) %}
act_{{name}}:
    LD.MULT R0 {{rp}} {{cr.x}} ;;
    INC {{rp}} 1 ; INC {{ap}} 1 ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.ax}} {{ap}} ;
    BLT.S {{rp}} {{cr.xlast}} act_{{name}} ;;
{%- if not last %}
    B gemv ;;
{%- endif %}
{%- endmacro %}

{#- the GEMV, its store applying fn; entered at g_<name> (batch start) #}
{%- macro gemv(name, fn) %}
ts_{{name}}:
    SET {{xp}} {{xb}} ; SUB {{lane}} {{zero}} CR1 ; SET {{tc}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.ax}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{cr.ctl}} CR0 last_{{name}} ;;
full_{{name}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} full_{{name}} ;;
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{cr.ax}} ;
    BLT.S {{tc}} {{cr.ctl}} full_{{name}} ;;
last_{{name}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{cr.lbl}} last_{{name}} ;;
{#- tile end: store y = fn(R_ACC), load the next bias row; last tile -> batch end #}
    INC {{yp}} 1 ; INC {{bo}} 1 ;
    LD.MULT R1 {{bo}} {{cr.b}} ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{yp}} ;
    BLT.S {{bo}} {{cr.ctl_out}} ts_{{name}} ;;
{#- batch start: bias row 0, weight row 0, the next ax rows; done after the last y row #}
g_{{name}}:
    SET {{bo}} CR0 ; SET {{wp}} CR0 ; ADD {{xb}} {{xb}} {{cr.ct_in}} ;
    LD.MULT R1 {{bo}} {{cr.b}} ;
    BGE.S {{yp}} {{cr.ylast}} done ;;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    B ts_{{name}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SUB {{yp}} {{zero}} CR1 ;;
    SET {{rp}} CR0 ; SUB {{ap}} {{zero}} CR1 ; SUB {{xb}} {{zero}} {{cr.ct_in}} ;
    BEQ {{ACT_IN}} CR0 act_none ;;
    BEQ {{ACT_IN}} CR1 act_relu ;;
{{ act_pass("mish", "mish", false) }}
{{ act_pass("relu", "relu", false) }}
{{ act_pass("none", "identity", true) }}
gemv:
    BEQ {{ACT_OUT}} CR0 g_none ;;
    BEQ {{ACT_OUT}} CR1 g_relu ;;
    B g_mish ;;
{{ gemv("none", "identity") }}
{{ gemv("relu", "relu") }}
{{ gemv("mish", "mish") }}
done:
    HALT ;;
