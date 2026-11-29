{#- ==========================================================================
    gemm_tm.asm -- token-major linear, y[t, o] = act_out(seed[t, o] + SUM_i W[o, i] * a[t, i]), FP32

    SmolVLA's projections (SigLIP q/k/v/out_proj, fc1, fc2, the connector,
    the VLM's and the action expert's q/k/v/o_proj and gate/up/down_proj, the
    suffix MLPs). seed = nothing, bias[o], a residual row r[t, o] (o_proj /
    down_proj / out_proj / fc2 with the residual add fused as the
    accumulator seed) or bias + residual. a = x, or (gated) silu(g) * u read
    from the gate/up GEMM's output (SwiGLU down_proj: the swiglu pass runs
    here, 3 words a row). act_out: 0 none, 1 silu, 2 gelu_tanh, 3 relu. One
    binary for every shape, seed, activation and layout: all are CRs.

    LAYOUT (token-major, features in the lanes; kernel.toml)
      x   ["tokens", "in"]: row t * ct_in + j holds features 128 j .. ;
          ct_in = ceil(in / 128), zero past in. Not with gated.
      gu  (gated) ["tokens", "2 * 128 ct_in"]: per token the tiles of g and
          u alternate, row t * 2 ct_in + 2 j = g tile j, + 1 = u tile j
          (pack.concat_gate_up's GEMM writes exactly this).
      ax  (gated) scratch: silu(g) * u in x's layout, + one row (silu(g)).
      w   torch's [out, in], packed by pack.py (gemm_weights), see MAPPING.
      b   ["out"], r and y ["tokens", "out"]: row t * ct_out + ot.
      yc  (cm_out) ["out", "tokens"]: row o * n_tt + tt, tokens in lanes.

    MAPPING (token-major). Per token, output tiles 0 .. n_ve - 1 are VE
    tiles: R_ACC = seed, then per input feature i one MULT.RC.VE, the weight
    row (ot, i) (lane j = W[128 ot + j, i]) times the scalar a[t, i] (lane
    i % 128 of R0 = a's tile). The last output tile, when out % 128 leaves
    it part-empty and in fills its tiles better, is an AGG tile instead:
    per (input tile it, output o) one MULT.RC.VV of the weight row
    W[o, 128 it ..] by a's tile and AGG.SUM into lane o % 128: the lanes
    are input features, so out = 320 / 960 / 720 / 32 lose no lanes to
    the output padding (agg = 1 when in + 1 > ct_in * r, r = its lanes;
    agg_last forces it). The weight walk is one pass a token: VE rows
    ot * in + i, then AGG rows n_ve * in + it * r + o.

    MAPPING (cm_out, K/V for attention, keys in lanes): per token tile tt
    and output o, per input tile it: the weight row W[o, 128 it ..] in R1,
    then per token one MULT.RC.VV with a's row (t, it) and AGG.SUM into
    lane t % 128. Weight rows o * ct_in + it. No seed or activation.

    PASSES (words)
      gated   3 + 3 R, R = tokens * ct_in: LD g, LD u, LD silu(g) a row, the
              stores silu(g) -> the spare ax row, silu(g) * u -> ax.
      VE tile in + ct_in + s (s = seed rows 0 / 1 / 2): TS (seed, or the
              first MAC .FIRST without one), in MAC words, ct_in - 1 a-tile
              reloads, TE (store act_out(R_ACC), load the next seed).
      AGG     aw + ct_in (r + 1) (aw = 1, 2 with both seeds): AS (seed),
              per it r MAC words + 1 reload word that also stores (the same
              y row, the last store final). Without agg AS runs 1 word.
      token   2: R1 (weight row 0, exit test) and R2 (the first seed).
    The store and the seed loads are the only words that differ by act_out
    and seed, so the token loop is held 16 times (one macro) and picked
    once at start; cm_out is one more body (no seed, no act).

    CYCLES (token-major) = 9 + 3 G (R + 1) + act_out + tokens * (2 + n_ve
             (in + ct_in + s) + (agg ? aw + ct_in (r + 1) : 1))
    G = gated (the 9: start, dispatch, the last R1, HALT); test_gemm_tm pins
    it for every case, and the cm_out count:
      cm_out = 9 + 3 G (R + 1) + SUM_tt (4 + out + out ct_in (nt + 1))
    with nt the tokens of tile tt.

    SLOT FLOOR (token-major). MULT: in + s a VE tile, ct_in r an AGG tile.
    LOAD: one weight row per MAC word (one R_ACC: a weight row serves one
    (token, tile), so tokens cannot share it), + ct_in a-tile rows + the
    seed rows: in + ct_in + s, the binding slot, reached by every VE tile
    (every word loads); an AGG tile loads ct_in (r + 1), also every word.
    What is left is 3 words a token (R1, R2, AS) and the dispatch.
    Utilisation = MACs / (128 cycles): output padding costs only in the
    AGG tile's input padding (in % 128), never both.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x | ax, CR3 w, CR4 b, CR5 r, CR6 y | yc, CR7 gu, CR8 R - 1,
      CR9 (.L ct_in, .H ct_in - 1), CR10 (.L lbl = in tile lanes - 2,
      .H rl2 = r - 2 | cm: .L nbl = last tile tokens - 3, .H n_tt),
      CR11 (.L n_ve - 1, .H agg | cm: 128 ct_in), CR12 tokens ct_out - 1
      (| cm: -1 - (out - 1) n_tt, negative: selects cm), CR13 (.L has_bias,
      .H has_residual), CR14 (.L act_out, .H gated), CR15 DS (.L).
    The QF operand is CR0.L (FP32 ignores it). The program sets every LR it
    reads; R_ACC is seeded by .FIRST; nothing is multiplied before it is
    loaded (the zero seed multiplies a loaded row by 0.0).

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead). Store and load pointers start one before their first row.
========================================================================== -#}
{%- set X = cr.ax if gated else cr.x %}            {#- CR2 either way: one binary -#}
{%- set Y = cr.yc if cm_out else cr.y %}             {#- CR6 either way -#}
{%- set CR10 = cr.cm_bounds if cm_out else cr.bounds %}
{%- set CR11 = cr.cm_stride if cm_out else cr.split %}
{%- set CR12 = cr.cm_neg if cm_out else cr.ylast %}
{%- set CR13 = "CR13" %}                             {#- seeds: four exclusive bindings -#}
{%- set CR14 = "CR14" %}                             {#- modes: two exclusive bindings -#}
{%- set B = "CR4" %}                                 {#- b, when has_bias -#}
{%- set R = "CR5" %}                                 {#- r, when has_residual -#}
{%- set GU = "CR7" %}                                {#- gu, when gated -#}
{%- set PLAST = "CR8" %}                             {#- plast, when gated -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set CT_IN = cr.ct_pair ~ ".L" %}
{%- set CTL = cr.ct_pair ~ ".H" %}
{%- set LBL = CR10 ~ ".L" %}
{%- set RL2 = CR10 ~ ".H" %}
{%- set NVE_M1 = CR11 ~ ".L" %}
{%- set AGG = CR11 ~ ".H" %}
{%- set YLAST = CR12 %}
{%- set HAS_B = CR13 ~ ".L" %}
{%- set HAS_R = CR13 ~ ".H" %}
{%- set ACT = CR14 ~ ".L" %}
{%- set GATED = CR14 ~ ".H" %}
{%- set NBL = CR10 ~ ".L" %}
{%- set NTT = CR10 ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, R0 in Ra -#}
{%- set lane = "LR1" %}    {#- element index / AGG lane -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- a row -#}
{%- set tc = "LR4" %}      {#- a tiles begun in this output tile; cm: xi -#}
{%- set c126 = "LR5" %}    {#- VE full-tile lane bound; cm: 125 -#}
{%- set c128 = "LR6" %}    {#- 128: R1 in Ra, R_CYCLIC slot 1 -#}
{%- set xb = "LR7" %}      {#- this token's first a row; cm: tile base -#}
{%- set yp = "LR8" %}      {#- y row -#}
{%- set bo = "LR9" %}      {#- output tile = bias row; cm: yend -#}
{%- set rp = "LR10" %}     {#- residual row = the next y row; cm: xie -#}
{%- set c2 = "LR11" %}     {#- 2 (dispatch); cm: nb -#}
{%- set pg = "LR12" %}     {#- gated pass: g row; cm: tile counter -#}
{%- set pu = "LR13" %}     {#- gated pass: u row; cm: n_tt - 1 -#}
{%- set pa = "LR14" %}     {#- gated pass: ax row; cm: -1 -#}
{%- set srow = "LR15" %}   {#- gated pass: silu(g) row; cm: (out - 1) n_tt -#}

{#- the token-major token loop for one (seed, act_out); entered at r1_<k> #}
{%- macro tm(S, fn, k) %}
ts_{{k}}:
{%- if S == "n" %}
    SET {{lane}} CR0 ; SET {{tc}} CR1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{CTL}} CR0 last_{{k}} ;;
{%- elif S == "br" %}
    SUB {{lane}} {{zero}} CR1 ; SET {{tc}} CR1 ;
    LD.MULT.CYCLIC {{rp}} {{R}} {{c128}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT R0 {{xb}} {{X}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BEQ {{CTL}} CR0 last_{{k}} ;;
{%- else %}
    SUB {{lane}} {{zero}} CR1 ; SET {{tc}} CR1 ;
    LD.MULT R0 {{xb}} {{X}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{CTL}} CR0 last_{{k}} ;;
{%- endif %}
full_{{k}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} full_{{k}} ;;
    ADD {{xp}} {{xb}} {{tc}} ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{X}} ;
    BLT.S {{tc}} {{CTL}} full_{{k}} ;;
last_{{k}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{LBL}} last_{{k}} ;;
{#- tile end: store act_out(R_ACC), load the next tile's seed (or a row 0) #}
    INC {{yp}} 1 ; INC {{bo}} 1 ; INC {{rp}} 1 ;
{%- if S in ("b", "br") %}
    LD.MULT R1 {{bo}} {{B}} ;
{%- elif S == "r" %}
    LD.MULT R1 {{rp}} {{R}} ;
{%- else %}
    LD.MULT R0 {{xb}} {{X}} ;
{%- endif %}
    ACTIVATE.EXACT {{fn}} {{DS}} {{Y}} {{yp}} ;
    BLT.S {{bo}} {{NVE_M1}} ts_{{k}} ;;
as_{{k}}:
{{ agg_start(S, k, "BEQ " ~ AGG ~ " CR0 r1_" ~ k) }}
aloop_{{k}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    BLT.S {{lane}} {{RL2}} aloop_{{k}} ;;
    ADD {{xp}} {{xb}} {{tc}} ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{X}} ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{Y}} {{yp}} ;
    BLT.S {{tc}} {{CT_IN}} aloop_{{k}} ;;
{#- token restart: weight row 0, the first seed; done after the last y row #}
r1_{{k}}:
    SET {{wp}} CR0 ; ADD {{xb}} {{xb}} {{CT_IN}} ; SET {{bo}} CR0 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    BGE.S {{yp}} {{YLAST}} done ;;
{%- if S == "n" %}
    LD.MULT R0 {{xb}} {{X}} ;
{%- elif S == "b" %}
    LD.MULT R1 {{bo}} {{B}} ;
{%- elif S == "r" %}
    ADD {{rp}} {{yp}} CR1 ;
    LD.MULT R1 {{rp}} {{R}} ;
{%- else %}
    ADD {{rp}} {{yp}} CR1 ;
    LD.MULT R1 {{bo}} {{B}} ;
{%- endif %}
    BGE.S {{NVE_M1}} CR0 ts_{{k}} ;;
{#- no VE tile (out <= 128 by AGG): the AGG start again, then its loop #}
{{ agg_start(S, k, "B aloop_" ~ k if S != "br" else "B as2_" ~ k, true) }}
{%- endmacro %}

{#- AGG tile start: R_ACC = seed (zero without one), a row 0 in R0; y row
    advances by agg (this word also runs, and skips, without an AGG tile) #}
{%- macro agg_start(S, k, cond, copy=false) %}
    SUB {{lane}} {{zero}} CR1 ; SET {{tc}} CR1 ; ADD {{yp}} {{yp}} {{AGG}} ;
{%- if S == "n" %}
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
{%- elif S == "br" %}
    LD.MULT.CYCLIC {{rp}} {{R}} {{c128}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
{%- else %}
    LD.MULT R0 {{xb}} {{X}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
{%- endif %}
    {{ cond }} ;;
{%- if S == "br" and not copy %}
as2_{{k}}:
    LD.MULT R0 {{xb}} {{X}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;;
{%- endif %}
{%- endmacro %}

{#- seed -> act dispatch: 4 words at most #}
{%- macro acts(S) %}
    BEQ {{ACT}} CR0 r1_{{S}}0 ;;
    BEQ {{ACT}} CR1 r1_{{S}}1 ;;
    BEQ {{ACT}} {{c2}} r1_{{S}}2 ;;
    B r1_{{S}}3 ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SUB {{yp}} {{zero}} CR1 ;;
    SUB {{xb}} {{zero}} {{CT_IN}} ; SET {{c2}} CR0 ; SET {{pg}} CR0 ;
    BEQ {{GATED}} CR0 dispatch ;;
{#- gated pass: ax[k] = silu(g[k]) * u[k], g / u rows 2k / 2k + 1 of gu #}
    SUB {{pa}} {{zero}} CR1 ; SET {{srow}} {{PLAST}} ;
    LD.MULT R0 {{pg}} {{GU}} ;;
    INC {{srow}} 1 ; SET {{pu}} CR1 ;
    LD.MULT R1 {{pu}} {{GU}} ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT silu {{DS}} {{X}} {{srow}} ;;
    LD.MULT.CYCLIC {{srow}} {{X}} {{zero}} ;;
gate_loop:
    INC {{pa}} 1 ; INC {{pg}} 2 ;
    LD.MULT R0 {{pg}} {{GU}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{X}} {{pa}} ;;
    ADD {{pu}} {{pg}} CR1 ;
    LD.MULT R1 {{pu}} {{GU}} ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT silu {{DS}} {{X}} {{srow}} ;;
    LD.MULT.CYCLIC {{srow}} {{X}} {{zero}} ;
    BLT.S {{pa}} {{PLAST}} gate_loop ;;
dispatch:
    INC {{c2}} 2 ;
    BLT.S {{YLAST}} CR0 cm_init ;;
    BEQ {{HAS_B}} CR0 d_nob ;;
    BEQ {{HAS_R}} CR0 d_b ;;
{{ acts("br") }}
d_b:
{{ acts("b") }}
d_nob:
    BEQ {{HAS_R}} CR0 d_n ;;
{{ acts("r") }}
d_n:
{{ acts("n") }}
{%- for S in ["n", "b", "r", "br"] %}
{%- for fn in ["identity", "silu", "gelu_tanh", "relu"] %}
{{ tm(S, fn, S ~ loop.index0) }}
{%- endfor %}
{%- endfor %}

{#- channel-major output: per token tile (tt), output o, input tile it:
    W[o, it] in R1, the tile's tokens' a rows streamed through R_CYCLIC
    slot 0, AGG.SUM into lane t. LR roles: tc = xi (a row (t0, it)), xb =
    tile base row, bo = yend, rp = xie, c2 = nb, pg = tile, pu = n_tt - 1,
    pa = -1, srow = (out - 1) n_tt, c126 = 125. #}
cm_init:
    SET {{pg}} CR0 ; SET {{xb}} CR0 ; SUB {{pa}} {{zero}} CR1 ;;
    SET {{pu}} {{NTT}} ; SUB {{srow}} {{pa}} {{YLAST}} ; DEC {{c126}} 1 ;;
    DEC {{pu}} 1 ;;
cm_tile:
    SET {{c2}} {{c126}} ; SUB {{yp}} {{pg}} {{NTT}} ; ADD {{bo}} {{pg}} {{srow}} ;
    LD.MULT.CYCLIC {{xb}} {{X}} {{zero}} ;
    BLT.S {{pg}} {{pu}} cm_head ;;
    SET {{c2}} {{NBL}} ;;
cm_head:
    SUB {{wp}} {{zero}} CR1 ; ADD {{rp}} {{xb}} {{CTL}} ;;
    SET {{xp}} {{xb}} ; SET {{tc}} {{xb}} ; ADD {{yp}} {{yp}} {{NTT}} ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
cm_w:
    SUB {{lane}} {{zero}} CR1 ; INC {{wp}} 1 ;
    LD.MULT R1 {{wp}} {{cr.w}} ;
    BLT.S {{c2}} {{pa}} cm_ml ;;
cm_loop:
    ADD {{xp}} {{xp}} {{CT_IN}} ; INC {{lane}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    BLT.S {{lane}} {{c2}} cm_loop ;;
cm_ml:
    ADD {{xp}} {{tc}} CR1 ; INC {{tc}} 1 ; INC {{lane}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    ACTIVATE.EXACT identity {{DS}} {{Y}} {{yp}} ;
    BLT.S {{tc}} {{rp}} cm_w ;;
    SET {{xp}} {{xb}} ; SET {{tc}} {{xb}} ; ADD {{yp}} {{yp}} {{NTT}} ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BLT.S {{yp}} {{bo}} cm_w ;;
    INC {{pg}} 1 ; ADD {{xb}} {{xb}} {{CR11}} ;
    BLT.S {{pg}} {{pu}} cm_tile ;;
done:
    HALT ;;
