{#- ==========================================================================
    gemm_tm.asm -- token-major linear, y[t, o] = act_out(seed[t, o] + SUM_i W[o, i] * a[t, i]), FP32

    SmolVLA's projections (SigLIP q/k/v/out_proj, fc1, fc2, the connector,
    the VLM's and the action expert's q/k/v/o_proj and gate/up/down_proj, the
    suffix MLPs). seed = nothing, bias[o], a residual row r[t, o] (o_proj /
    down_proj / out_proj / fc2 with the residual add fused as the
    accumulator seed) or bias + residual. a = x, or (gated) gate(g) * u read
    from the gate/up GEMM's output (SwiGLU / GeGLU down_proj: the gating
    pass runs here, 3 words a row; gate_act 0 silu, 1 gelu_tanh (Gemma's
    GeGLU), 2 gelu (erf), 3 relu, one pass copy each). act_out: 0 none,
    1 silu, 2 gelu_tanh, 3 relu, 4 gelu (erf), 5 relu6, 6 elu (alpha 1),
    7 tanh. One
    binary for every shape, seed, activation and layout: all are CRs.

    LAYOUT (token-major, features in the lanes; kernel.toml)
      x   ["tokens", "in"]: row t * ct_in + j holds features 128 j .. ;
          ct_in = ceil(in / 128), zero past in. Not with gated.
      gu  (gated) ["tokens", "2 * 128 ct_in"]: per token the tiles of g and
          u alternate, row t * 2 ct_in + 2 j = g tile j, + 1 = u tile j
          (pack.concat_gate_up's GEMM writes exactly this).
      ax  (gated) scratch: act(g) * u in x's layout, + one row (act(g)),
          act = gate_act (silu / gelu_tanh / gelu / relu).
      w   torch's [out, in], packed by pack.py (gemm_weights), see MAPPING.
      b   ["out"], r and y ["tokens", "out"]: row t * ct_out + ot.
      yc  (cm_out) ["out", "lk"]: row o * T + kt, keys in lanes, T = ceil(lk /
          128) (attn_scores_tm / attn_v_tm's K^T / V^T). Token t is key
          key_offset + t (lk = cache_keys, default tokens).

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

    MAPPING (cm_out, K/V for attention, keys in lanes): per key tile kt the
    key window [key_offset, + tokens) touches and output o, per input tile
    it: the weight row W[o, 128 it ..] in R1, then per token one MULT.RC.VV
    with a's row (t, it) and AGG.SUM into lane (key_offset + t) % 128 (an
    unaligned window costs one more tile walk, not a shift). Weight rows
    o * ct_in + it. A kmask row per key tile (LD.MASK once a tile) gives the
    seed MULT the window: seed zero; or (has_bias) the broadcast bias row of
    o through the window lanes; or (cache_write, the KV-cache append) the
    cache's own row through the lanes outside the window, so the store puts
    the other keys back bit-unchanged. No residual, no act_out; bias with
    cache_write is refused (CR13 unbound). SigLIP needs no bias here:
    pack.fold_kv_bias moves V's into out_proj's, K's cancels in softmax.

    BATCHES (batch > 1, its own program: batch 1 pays nothing): groups of
    `tokens` rows stacked in a. Token-major they are more rows (CR12). cm_out
    gives each its own K^T, yc row (b out + o) T + kt with the batch's token t
    in key lane t (attn_scores_hd / attn_v_hd number their KV heads through
    the batches), where one call over all the rows would run the batches on
    along the lanes. The key-tile walk runs once a batch: yk = kt + b out T
    places the yc rows, a's rows run on. The key window must be the whole yc.

    PASSES (words)
      gated   3 + 3 R, R = batch tokens ct_in: LD g, LD u, LD act(g) a row, the
              stores act(g) -> the spare ax row, act(g) * u -> ax.
      VE tile in + ct_in + s (s = seed rows 0 / 1 / 2): TS (seed, or the
              first MAC .FIRST without one), in MAC words, ct_in - 1 a-tile
              reloads, TE (store act_out(R_ACC), load the next seed).
      AGG     aw + ct_in (r + 1) (aw = 1, 2 with both seeds): AS (seed),
              per it r MAC words + 1 reload word that also stores (the same
              y row, the last store final). Without agg AS runs 1 word.
      token   2: R1 (weight row 0, exit test) and R2 (the first seed).
    The store and the seed loads are the only words that differ by act_out
    and seed, so the token loop is held 32 times (one macro) and picked
    once at start; cm_out is one more body (no seed, no act).

    CYCLES (token-major) = 9 + 3 G (R + 1) + act_out + tokens * (2 + n_ve
             (in + ct_in + s) + (agg ? aw + ct_in (r + 1) : 1))
    G = gated, + 4 + gate_act with a gate other than silu (the silu
    copy's first word, gsel, the return); the 9: start, dispatch, the last
    R1, HALT; act_out k takes 1 + k dispatch words. test_gemm_tm pins
    it for every case, and the cm_out count:
      cm_out = 11 + 3 G (R + 1) + sel + SUM_kt (6 + out (ct_in (nt + 1) + 1
               + c0)), sel = 0 / 1 / 2 (zero / bias / cache), c0 = sel > 0,
    nt the window's tokens in key tile kt. batch > 1: 9 + 3 G (R + 1) + sel,
    and a batch that sum - T + 4. cmr (one token, cheaper or
    cm_row = 1, T <= 255): 15 + c0 + 3 G (R + 1) + ct_out (in + ct_in + 1)
    + 2 out (the VE walk into a staging row, then per output a seed word
    and a MULT.EE word that stores yc's row; Llama-2 4096 -> 4096 decode
    K/V: 140,336 vs 270,355 by the key-tile walk). pitched: y / r row
    t * out_pitch + ot (CR15.H = out_pitch - ct_out, added at R1), no
    extra word; the column offset is the region's base row. SLOT FLOOR (cm): LOAD, nt a rows +
    1 weight row an (o, kt, it) (one R_ACC: a row of x cannot serve two
    outputs), reached; + 1 (+ c0) words an (o, kt).

    SLOT FLOOR (token-major). MULT: in + s a VE tile, ct_in r an AGG tile.
    LOAD: one weight row per MAC word (one R_ACC: a weight row serves one
    (token, tile), so tokens cannot share it), + ct_in a-tile rows + the
    seed rows: in + ct_in + s, the binding slot, reached by every VE tile
    (every word loads); an AGG tile loads ct_in (r + 1), also every word.
    What is left is 3 words a token (R1, R2, AS) and the dispatch.
    Utilisation = MACs / (128 cycles): output padding costs only in the
    AGG tile's input padding (in % 128), never both.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x | ax, CR3 w, CR4 b, CR5 r, CR6 y | yc, CR7 gu, CR8 R - 1 (cm batches: read too),
      CR9 (.L ct_in, .H ct_in - 1 | cm: .H T), CR10 (.L lbl = in tile lanes
      - 2, .H rl2 = r - 2 | cm: lane bounds of the first / last window
      tile), CR11 (.L n_ve - 1, .H agg | cm: .L 128 ct_in, .H window tiles),
      CR12 tokens ct_out - 1 (| cm: -1 - (out - 1) T, negative: selects cm),
      CR13 (.L has_bias, .H has_residual | cm: .L seed 0 / 1 / 2, .H first
      lane - 1), CR14 (.L act_out | cm: first window tile, .H gated), CR15
      (.L DS, .H pitch gap | cm: .H the second window tile's first a row; batches: the a rows
      the last key tile lacks); cm: CR5 kmask.
      cmr: CR10 (.L ct_in - 1, .H in tile lanes - 2), CR11.L 128 T, CR13.L
      3 + seed, kmask row T = the staging row.
    The QF operand is CR0.L (FP32 ignores it). The program sets every LR it
    reads; R_ACC is seeded by .FIRST; nothing is multiplied before it is
    loaded (the zero seed multiplies a loaded row by 0.0).

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead). Store and load pointers start one before their first row.
========================================================================== -#}
{%- set X = cr.ax if gated else cr.x %}            {#- CR2 either way: one binary -#}
{%- set Y = cr.yc if cm_out else (cr.ys if pitched else cr.y) %}             {#- CR6 either way -#}
{%- set CR10 = cr.cm_bounds if cm_out else cr.bounds %}
{%- set CR11 = cr.cm_tiles if cm_out else cr.split %}
{%- set CR12 = cr.cm_neg if cm_out else cr.ylast %}
{%- set CR9 = cr.cm_ct if cm_out else cr.ct_pair %}
{%- set CM_T = CR9 ~ ".H" %}
{%- set NB0 = CR10 ~ ".L" %}
{%- set TSTRIDE = CR11 ~ ".L" %}
{%- set NKW = CR11 ~ ".H" %}
{%- set S_M1 = "CR13.H" %}
{%- set SEL = "CR13.L" %}
{%- set KT0 = "CR14.L" %}
{%- set TB1 = "CR15.H" %}
{%- set KMASK = "CR5" %}                             {#- kmask, when cm_out -#}
{%- set CR13 = "CR13" %}                             {#- seeds: four exclusive bindings -#}
{%- set CR14 = "CR14" %}                             {#- modes: two exclusive bindings -#}
{%- set B = "CR4" %}                                 {#- b, when has_bias -#}
{%- set R = "CR5" %}                                 {#- r, when has_residual -#}
{%- set GU = "CR7" %}                                {#- gu, when gated -#}
{%- set PLAST = "CR8" %}                             {#- plast, when gated -#}
{%- set DS = "CR15.L" %}
{%- set GAP = "CR15.H" %}                            {#- pitched: y rows skipped a token -#}
{%- set CTLR = CR10 ~ ".L" %}                        {#- cmr: ct_in - 1 -#}
{%- set LBLR = CR10 ~ ".H" %}                        {#- cmr: in tile lanes - 2 -#}
{%- set C128T = CR11 ~ ".L" %}                       {#- cmr: 128 T -#}
{%- set QF = "CR0.L" %}
{%- set CT_IN = "CR9.L" %}
{%- set CTL = "CR9.H" %}
{%- set LBL = CR10 ~ ".L" %}
{%- set RL2 = CR10 ~ ".H" %}
{%- set NVE_M1 = CR11 ~ ".L" %}
{%- set AGG = CR11 ~ ".H" %}
{%- set YLAST = CR12 %}
{%- set HAS_B = CR13 ~ ".L" %}
{%- set HAS_R = CR13 ~ ".H" %}
{%- set ACT = CR14 ~ ".L" %}
{%- set GATED = CR14 ~ ".H" %}
{%- set NBL = CR10 ~ ".H" %}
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
{%- set pg = "LR12" %}     {#- gated pass: g row; cm: key tile kt -#}
{%- set pu = "LR13" %}     {#- gated pass: u row; cm: last window tile -#}
{%- set pa = "LR14" %}     {#- gated pass: ax row; cm: first lane - 1 -#}
{%- set srow = "LR15" %}   {#- gated pass: gate(g) row; cm: bias row -#}
{%- set c4 = "LR13" %}     {#- 4 (dispatch) -#}
{%- set c6 = "LR15" %}     {#- 6 (dispatch) -#}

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
    SET {{wp}} CR0 ; ADD {{xb}} {{xb}} {{CT_IN}} ; ADD {{yp}} {{yp}} {{GAP}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    BGE.S {{yp}} {{YLAST}} done ;;
{%- if S == "n" %}
    SET {{bo}} CR0 ;
    LD.MULT R0 {{xb}} {{X}} ;
{%- elif S == "b" %}
    SET {{bo}} CR0 ;
    LD.MULT R1 {{bo}} {{B}} ;
{%- elif S == "r" %}
    ADD {{rp}} {{yp}} CR1 ; SET {{bo}} CR0 ;
    LD.MULT R1 {{rp}} {{R}} ;
{%- else %}
    ADD {{rp}} {{yp}} CR1 ; SET {{bo}} CR0 ;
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

{#- seed -> act dispatch: 1 + act_out words (c6 = c4 + c2, set by the first) #}
{%- macro acts(S) %}
    ADD {{c6}} {{c4}} {{c2}} ;
    BEQ {{ACT}} CR0 r1_{{S}}0 ;;
    BEQ {{ACT}} CR1 r1_{{S}}1 ;;
    BEQ {{ACT}} {{c2}} r1_{{S}}2 ;;
    BLT.S {{ACT}} {{c4}} r1_{{S}}3 ;;
    BEQ {{ACT}} {{c4}} r1_{{S}}4 ;;
    BLT.S {{ACT}} {{c6}} r1_{{S}}5 ;;
    BEQ {{ACT}} {{c6}} r1_{{S}}6 ;;
    B r1_{{S}}7 ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SUB {{yp}} {{zero}} CR1 ;;
    SUB {{xb}} {{zero}} {{CT_IN}} ; SET {{c2}} CR0 ; SET {{pg}} CR0 ;
    BEQ {{GATED}} CR0 dispatch ;;
{#- gated pass: ax[k] = gate(g[k]) * u[k], g / u rows 2k / 2k + 1 of gu;
    the silu copy runs inline, the others (GeGLU etc.) are entered from gsel #}
{%- macro gate_pass(name, fn, first) %}
gate_{{name}}:
    SUB {{pa}} {{zero}} CR1 ; SET {{srow}} {{PLAST}} ;
{%- if first %}
    LD.MULT R0 {{pg}} {{GU}} ;
    BNE {{GATED}} CR1 gsel ;;
{%- else %}
    LD.MULT R0 {{pg}} {{GU}} ;;
{%- endif %}
    INC {{srow}} 1 ; SET {{pu}} CR1 ;
    LD.MULT R1 {{pu}} {{GU}} ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{X}} {{srow}} ;;
    LD.MULT.CYCLIC {{srow}} {{X}} {{zero}} ;;
gloop_{{name}}:
    INC {{pa}} 1 ; INC {{pg}} 2 ;
    LD.MULT R0 {{pg}} {{GU}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{X}} {{pa}} ;;
    ADD {{pu}} {{pg}} CR1 ;
    LD.MULT R1 {{pu}} {{GU}} ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{X}} {{srow}} ;;
    LD.MULT.CYCLIC {{srow}} {{X}} {{zero}} ;
    BLT.S {{pa}} {{PLAST}} gloop_{{name}} ;;
{%- if not first %}
    B dispatch ;;
{%- endif %}
{%- endmacro %}
{{ gate_pass("silu", "silu", true) }}
dispatch:
    INC {{c2}} 2 ; SET {{c4}} CR0 ; SUB {{yp}} {{yp}} {{GAP}} ;
    BLT.S {{YLAST}} CR0 cm_init ;;
    INC {{c4}} 4 ;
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
{%- for fn in ["identity", "silu", "gelu_tanh", "relu", "gelu", "relu6", "elu", "tanh"] %}
{{ tm(S, fn, S ~ loop.index0) }}
{%- endfor %}
{%- endfor %}

{#- channel-major output (K^T / V^T, keys in lanes) into a key window:
    per cache tile kt the window touches, output o, input tile it: W[o, it]
    in R1, the window's tokens' a rows streamed through R_CYCLIC slot 0,
    AGG.SUM into lane (key_offset + t) % 128. kmask row kt (LD.MASK, once a
    tile): slot 0 every lane (the MACs), 1 the lanes outside the window, 2
    the window. Seeds (C1): n zero; b the bias row of o (one word, C0)
    through slot 2, outside lanes 0; w (cache_write) the cache's own row
    (one word, C0) through slot 1: the window is overwritten, the rest of
    the row is stored back unchanged. LR roles: tc = a row (t0, it + 1),
    xb = window tile's first a row, c126 = 125, rr = cache row, yend = last
    o's row, xie = xb + ct_in, nb = lane bound, kt, ktl = last window tile,
    l0m1 = first lane - 1, bq = bias row. #}
{%- set rr = "LR6" %}
{%- set yend = bo %}
{%- set xie = rp %}
{%- set nb = c2 %}
{%- set kt = pg %}
{%- set ktl = pu %}
{%- set l0m1 = pa %}
{%- set bq = srow %}
{%- macro cm(S) %}
{%- set yk = kt if batch == 1 else (bq if S == "w" else rr) %}   {#- the tile's first yc row: kt + b out T -#}
cm_tile_{{S}}:
    SET {{nb}} {{c126}} ; SUB {{yp}} {{yk}} {{CM_T}} ; SUB {{yend}} {{yk}} {{CR12}} ;
    LD.MASK {{kt}} {{KMASK}} ;
    BNE {{kt}} {{ktl}} cm_h2_{{S}} ;;
    SET {{nb}} {{NBL}} ;;
cm_h2_{{S}}:
    SUB {{l0m1}} {{zero}} CR1 ; SUB {{wp}} {{zero}} CR1 ; ADD {{xie}} {{xb}} {{CT_IN}} ;
    BNE {{kt}} {{KT0}} cm_h3_{{S}} ;;
    SET {{nb}} {{NB0}} ; SET {{l0m1}} {{S_M1}} ;;
cm_h3_{{S}}:
{%- if S == "n" %}
    DEC {{yend}} 1 ;
    LD.MULT.CYCLIC {{xb}} {{X}} {{zero}} ;;
{%- elif S == "b" %}
    DEC {{yend}} 1 ; SET {{bq}} CR0 ;
    LD.MULT R0 {{bq}} {{B}} ;;
{%- else %}
    DEC {{yend}} 1 ; ADD {{rr}} {{yp}} {{CM_T}} ;
    LD.MULT R0 {{rr}} {{Y}} ;;
{%- endif %}
{{ cm_seed(S, "") }}
cm_w_{{S}}:
    SET {{lane}} {{l0m1}} ; INC {{wp}} 1 ;
    LD.MULT R1 {{wp}} {{cr.w}} ;
    BLT.S {{nb}} {{l0m1}} cm_ml_{{S}} ;;
cm_loop_{{S}}:
    ADD {{xp}} {{xp}} {{CT_IN}} ; INC {{lane}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    BLT.S {{lane}} {{nb}} cm_loop_{{S}} ;;
cm_ml_{{S}}:
    SET {{xp}} {{tc}} ; INC {{tc}} 1 ; INC {{lane}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    ACTIVATE.EXACT identity {{DS}} {{Y}} {{yp}} ;
    BLT.S {{tc}} {{xie}} cm_w_{{S}} ;;
{%- if S == "b" %}
    INC {{bq}} 1 ;
    LD.MULT R0 {{bq}} {{B}} ;;
{%- elif S == "w" %}
    ADD {{rr}} {{yp}} {{CM_T}} ;
    LD.MULT R0 {{rr}} {{Y}} ;;
{%- endif %}
{{ cm_seed(S, "BLT.S " ~ yp ~ " " ~ yend ~ " cm_w_" ~ S) }}
{%- if batch > 1 %}
    ADD {{xb}} {{xb}} {{TSTRIDE}} ; INC {{kt}} 1 ; INC {{yk}} 1 ;
    BLT.S {{kt}} {{ktl}} cm_tile_{{S}} ;;
{#- the next batch: yc rows from one past the last (yp = that + T - 1), a rows
    back over the ones the last key tile lacks; done past the last a row #}
    SUB {{yk}} {{yp}} {{ktl}} ; SUB {{xb}} {{xb}} {{TB1}} ; SET {{kt}} CR0 ;;
    BLE.S {{xb}} {{PLAST}} cm_tile_{{S}} ;;
    B done ;;
{%- else %}
    BEQ {{kt}} {{KT0}} cm_tf_{{S}} ;;
    ADD {{xb}} {{xb}} {{TSTRIDE}} ; INC {{kt}} 1 ;
    BLT.S {{kt}} {{ktl}} cm_tile_{{S}} ;;
    B done ;;
cm_tf_{{S}}:
    SET {{xb}} {{TB1}} ; INC {{kt}} 1 ;
    BLT.S {{kt}} {{ktl}} cm_tile_{{S}} ;;
    B done ;;
{%- endif %}
{%- endmacro %}

{#- C1: the next output's head: a row (t0, 0), R_ACC = its seed #}
{%- macro cm_seed(S, cond) %}
{%- set end = ";;" if not cond else ";
    " ~ cond ~ " ;;" %}
    SET {{xp}} {{xb}} ; ADD {{tc}} {{xb}} CR1 ; ADD {{yp}} {{yp}} {{CM_T}} ;
    LD.MULT.CYCLIC {{xp}} {{X}} {{zero}} ;
{%- if S == "n" %}
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST {{end}}
{%- elif S == "b" %}
    MULT.VE {{zero}} CR1 2 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST {{end}}
{%- else %}
    MULT.VE {{zero}} CR1 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST {{end}}
{%- endif %}
{%- endmacro %}

{#- cmr: cm_out at one token by the token-major row. Per output tile: the
    VE tile (the "n" token-major loop, no seed) into R_ACC, TE stores it to
    the staging row (kmask row T), then per output o two words: A the seed
    (n zero, b the bias row through slot 2, w the cache row through slot 1)
    and B y[o] (MULT.EE of R1 lane lo, the staged tile) into the window
    lane (slot 2) + the store of yc row o T + kt; B loads the next seed row.
    te: the tile's last output row (clamped to yend in the last tile). #}
{%- set te = rp %}
{%- set lo = c2 %}
{%- set sp = pu %}
{%- set rr2 = pa %}
{%- macro cmr(S) %}
cmr_ts_{{S}}:
    SET {{lane}} CR0 ; SET {{tc}} CR1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{CTLR}} CR0 cmr_last_{{S}} ;;
cmr_full_{{S}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} cmr_full_{{S}} ;;
    ADD {{xp}} {{xb}} {{tc}} ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{X}} ;
    BLT.S {{tc}} {{CTLR}} cmr_full_{{S}} ;;
cmr_last_{{S}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ; ADD {{te}} {{yp}} {{C128T}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{LBLR}} cmr_last_{{S}} ;;
    SUB {{lo}} {{c128}} CR1 ; ADD {{rr2}} {{yp}} {{CM_T}} ;
{%- if S == "b" %}
    LD.MULT R0 {{bq}} {{B}} ;
{%- elif S == "w" %}
    LD.MULT R0 {{rr2}} {{Y}} ;
{%- endif %}
    ACTIVATE.EXACT identity {{DS}} {{KMASK}} {{sp}} ;
    BLT.S {{te}} {{yend}} cmr_a_{{S}} ;;
    SET {{te}} {{yend}} ;;
cmr_a_{{S}}:
    ADD {{yp}} {{yp}} {{CM_T}} ; INC {{lo}} 1 ;
    LD.MULT R1 {{sp}} {{KMASK}} ;
{%- if S == "n" %}
    MULT.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
{%- elif S == "b" %}
    MULT.VE {{zero}} CR1 2 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
{%- else %}
    MULT.VE {{zero}} CR1 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
{%- endif %}
{%- if S == "b" %}
    INC {{bq}} 1 ;
    LD.MULT R0 {{bq}} {{B}} ;
{%- elif S == "w" %}
    ADD {{rr2}} {{yp}} {{CM_T}} ;
    LD.MULT R0 {{rr2}} {{Y}} ;
{%- endif %}
    MULT.EE {{lo}} CR1 2 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{Y}} {{yp}} ;
    BLT.S {{yp}} {{te}} cmr_a_{{S}} ;;
    LD.MULT R0 {{xb}} {{X}} ;
    BLT.S {{yp}} {{yend}} cmr_ts_{{S}} ;;
    B done ;;
{%- endmacro %}

cm_init:
    SET {{kt}} {{KT0}} ; SET {{xb}} CR0 ; SET {{ktl}} {{NKW}} ;;
    ADD {{ktl}} {{ktl}} {{KT0}} ; DEC {{c126}} 1 ;;
    DEC {{ktl}} 1 ;{% if batch > 1 %} SET {{rr}} CR0 ; SET {{bq}} CR0 ;{% endif %}
    BEQ {{SEL}} CR0 cm_tile_n ;;
    BEQ {{SEL}} CR1 cm_tile_b ;;
    BEQ {{SEL}} {{c2}} cm_tile_w ;;
{#- cmr (one token, SEL 3 / 4 / 5): kmask row kt, the staging row T, yc
    row kt - T, yend the last output's row, weight row 0, a row 0 #}
    SET {{wp}} CR0 ; INC {{c126}} 1 ; SET {{yp}} {{KT0}} ;
    LD.MASK {{kt}} {{KMASK}} ;;
    SUB {{yend}} {{kt}} {{CR12}} ; SET {{sp}} {{CM_T}} ; INC {{c2}} 2 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;;
    DEC {{yend}} 1 ; SUB {{yp}} {{yp}} {{CM_T}} ; SET {{bq}} CR0 ;
    LD.MULT R0 {{xb}} {{X}} ;
    BLT.S {{SEL}} {{c2}} cmr_ts_n ;;
    BEQ {{SEL}} {{c2}} cmr_ts_b ;;
{{ cmr("w") }}
{{ cmr("n") }}
{{ cmr("b") }}
{{ cm("n") }}
{{ cm("b") }}
{{ cm("w") }}
{#- gate selection (gated, gate_act > 0): CR14.H = 1 + gate_act #}
gsel:
    SET {{bo}} CR1 ; SET {{rp}} CR1 ;;
    INC {{bo}} 1 ; INC {{rp}} 2 ;;
    BEQ {{GATED}} {{bo}} gate_gelu_tanh ;;
    BEQ {{GATED}} {{rp}} gate_gelu ;;
    B gate_relu ;;
{{ gate_pass("gelu_tanh", "gelu_tanh", false) }}
{{ gate_pass("gelu", "gelu", false) }}
{{ gate_pass("relu", "relu", false) }}
done:
    HALT ;;
