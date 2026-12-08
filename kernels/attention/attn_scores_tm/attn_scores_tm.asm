{#- ==========================================================================
    attn_scores_tm.asm -- token-major attention scores, keys in the lanes: S[h, i, keys] = SUM_c Q[i, 64 h + c] * K^T[(g, c), keys] + M[i, keys], g = h // group, FP32.

    SmolVLA / SigLIP attention with head_dim 64, MHA or GQA (group = heads /
    kv_heads), one binary for every shape, masked or not (run-time branch):
    every count is a CR. The scale is NOT applied here: attn_softmax_tm folds
    scale * log2(e) into its exp.

    Layout (rows of 128 lanes; T = ceil(lk / 128) key tiles, np = ceil(lq / 2)):
    - q ["lq", "128 * tq"] TOKEN-major, as the q projection emits it (tq >=
      ceil(heads / 2) row tiles a token: a fused [q|k|v] row works, q first):
      row i * tq + j holds heads 2 j (lanes 0..63) and 2 j + 1 (64..127).
    - k ["kv_heads * 64", "lk"] CHANNEL-major K^T (keys in the lanes): row
      (64 g + c) * T + kt = channel c of KV head g for keys 128 kt .. +127,
      zero past lk: exactly gemm_tm's cm_out output (k_proj), after the
      channel-major `rope` kernel (elementwise family).
    - m ["lq", "lk"] query-major additive mask (0 / -1e30, finite): row
      i * T + kt; shared by every head. Read only when `masked`.
    - s ["heads * np * T * 2", 128] PAIR-interleaved: row ((h * np + p) * T +
      kt) * 2 + m holds key tile kt of query i = 2 p + m of head h. With odd
      lq the phantom query lq gets zero rows (finite: softmax and P.V run on
      query pairs). This is what attn_softmax_tm and attn_v_tm read.

    Program. MULT.RC.VE streams one K^T row a MAC through R_CYCLIC (slots 0 /
    128 alternate, one load a word, one word ahead); the scalar is element ix
    of R0 = the token's Q row (ix = 64 (h % 2) + c). R_ACC accumulates one
    output row (h, i, kt) over the 64 channels (K^T rows T apart); the last
    MAC word stores it.
    Masked, a seed word adds the mask row (R_CYCLIC slot 256, loaded once
    per (i, kt) by the second head's seed word) with .FIRST. Loop nest: head
    pair j (one Q row a token for both heads) > token i > kt > head > c: one
    Q load (a bubble word: every MAC word's LOAD slot carries K^T) serves 2 T
    output rows. Each output row is its own code copy (first / second head,
    middle / last tile), so every pointer step is a fixed register: no
    per-row bubbles. With odd heads the last pair has one head (single
    mode, the same rows without the second head).

    Cycles (pinned by test_attn_scores_tm.py): per token and head pair
    1 + 2 T (64 + masked) words; single mode 1 + T (64 + masked); plus per
    head pair a constant set-up and, with odd lq, 2 T phantom words. Per
    useful key tile that is 64 MACs in 64 words: the MULT floor (and the
    LOAD floor: one K^T row a MAC). Lane use = lk / (128 T): 94% at 241,
    76% at 291, 100% at 1024, independent of lq.

    Key-tile ranges (kv_tiles, the host's per-query-block table): K^T and the
    mask may be laid out for Ts = kv_tiles >= T tiles (the whole sequence)
    while a call computes only its first T (lk keys): one call per query
    block of a structured mask (block-causal, causal), keys past the block's
    last allowed tile never touched. K^T channels are Ts rows apart; Ts - T
    is added to the K step to the next token and to the mask pointer at a
    token's last tile. Ts = T is the dense layout (same words, same cycles).

    ABI: q CR2, k CR3, m CR4 (or no_mask), s CR5, CR6 = (2 np | T - 1), CR7 =
    (60 | 124: c-loop bounds), CR8 = (tq | lq), hstride = 2 np T CR9, CR10 =
    (64 Ts | Ts), CR11 = (2 T | group), qrew = lq tq - 1 CR12, CR13 = (heads
    // 2 | ceil(heads / 2)), CR14 = (masked: 1 + Ts - T, the mask step at a
    token's last tile, else 0 | Ts - T), CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set MASK = cr.m if masked else cr.no_mask %}
{%- set LQ2 = cr.tt ~ ".L" %}
{%- set TM1 = cr.tt ~ ".H" %}
{%- set B0 = cr.cb ~ ".L" %}
{%- set B1 = cr.cb ~ ".H" %}
{%- set TQ = cr.tql ~ ".L" %}
{%- set LQ = cr.tql ~ ".H" %}
{%- set M2T = cr.mg ~ ".L" %}
{%- set GRP = cr.mg ~ ".H" %}
{%- set K64 = cr.k64t ~ ".L" %}
{%- set TS = cr.k64t ~ ".H" %}
{%- set NPR = cr.jn ~ ".L" %}
{%- set NJ = cr.jn ~ ".H" %}
{%- set MSKD = "CR14.L" %}
{%- set DTS = "CR14.H" %}
{%- set ZERO = "LR0" %}
{%- set KS = "LR1" %}
{%- set MS = "LR2" %}
{%- set ix = "LR3" %}
{%- set kp = "LR4" %}
{%- set o0 = "LR5" %}
{%- set o1 = "LR6" %}
{%- set mp = "LR7" %}
{%- set qp = "LR8" %}
{%- set kt = "LR9" %}
{%- set ti = "LR10" %}
{%- set sa = "LR11" %}
{%- set sb = "LR12" %}
{%- set sc = "LR13" %}
{%- set ost = "LR14" %}
{%- set pos = "LR15" %}

{#- One output row: [seed] W0 W1 loop(Wa Wb) Wc Wd. mod = INC.MODP2 width of
    ix (7: two heads share R0, 6: one head); bnd = c-loop bound; step = the K
    step of the last word (to the next row's channel 0); oh = store pointer;
    ldm = the seed word loads the next mask row; x0 / x1 / xc = extra LR ops
    of W0 / W1 / Wc; cond = the last word's branch. -#}
{%- macro row(name, msk, mod, bnd, step, oh, ldm, x0, x1, xc, cond, mstep="CR1") %}
{{ name }}:
{%- if msk %}
    MULT.RC.VE {{ MS }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
{%- if ldm %}
    ADD {{ mp }} {{ mp }} {{ mstep }} ; LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ MS }} ;
{%- endif %};
{%- endif %}
    INC.MODP2 {{ ix }} CR1 {{ mod }} ; ADD {{ kp }} {{ kp }} {{ TS }} ; {{ x0 }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ KS }} ;
    MULT.RC.VE {{ ZERO }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; {{ "ACC.ADD" if msk else "ACC.ADD.FIRST" }} ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ; {{ x1 }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
{{ name }}_c:
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ KS }} ;
    MULT.RC.VE {{ ZERO }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ ix }} {{ bnd }} {{ name }}_c ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ; {{ xc }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ KS }} ;
    MULT.RC.VE {{ ZERO }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ step }} ; INC {{ oh }} 2 ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ oh }} {{ ("; " ~ cond) if cond else "" }} ;;
{%- endmacro %}

{#- The token loops of one head pair (pair mode) and of the lone last head
    (single mode), masked or not. -#}
{%- macro token_loops(t, msk) %}
{{ t }}_pair:
    ADD {{ o0 }} {{ o0 }} {{ ost }} ; ADD {{ o1 }} {{ o1 }} {{ ost }} ; SUB {{ ost }} {{ ZERO }} {{ ost }} ;
    LD.MULT R0 {{ qp }} {{ cr.q }} ;
    BZ {{ TM1 }} {{ t }}_h0l ;;
{{ row(t ~ "_h0n", msk, 7, B0, sa, o0, false, "INC " ~ kt ~ " 1 ;", "", "", "") }}
{{ row(t ~ "_h1n", msk, 7, B1, sb, o1, true, "", "", "", "BLT.S " ~ kt ~ " " ~ TM1 ~ " " ~ t ~ "_h0n") }}
{{ row(t ~ "_h0l", msk, 7, B0, sa, o0, false, "INC " ~ ti ~ " 1 ;", "SUB " ~ ost ~ " " ~ ost ~ " " ~ M2T ~ " ;", "", "") }}
{{ row(t ~ "_h1l", msk, 7, B1, sc, o1, true, "ADD " ~ qp ~ " " ~ qp ~ " " ~ TQ ~ " ;", "SET " ~ kt ~ " CR0 ;", "", "BLT.S " ~ ti ~ " " ~ LQ ~ " " ~ t ~ "_pair", MSKD) }}
    B pair_end ;;
{{ t }}_single:
    ADD {{ o0 }} {{ o0 }} {{ ost }} ; SUB {{ ost }} {{ ZERO }} {{ ost }} ; SET {{ kt }} CR0 ;
    LD.MULT R0 {{ qp }} {{ cr.q }} ;
    BZ {{ TM1 }} {{ t }}_s_l ;;
{{ row(t ~ "_s_n", msk, 6, B0, sb, o0, true, "INC " ~ kt ~ " 1 ;", "", "", "BLT.S " ~ kt ~ " " ~ TM1 ~ " " ~ t ~ "_s_n") }}
{{ row(t ~ "_s_l", msk, 6, B0, sc, o0, true, "INC " ~ ti ~ " 1 ;", "SUB " ~ ost ~ " " ~ ost ~ " " ~ M2T ~ " ;", "ADD " ~ qp ~ " " ~ qp ~ " " ~ TQ ~ " ;", "BLT.S " ~ ti ~ " " ~ LQ ~ " " ~ t ~ "_single", MSKD) }}
    B single_end ;;
{%- endmacro %}

# -- prologue: head pair j = 0 (qp = j), g0 = 0, pos = h0 mod group = 0.
    SET {{ ZERO }} CR0 ; SET {{ KS }} CR0 ; SET {{ MS }} CR0 ;;
    INC {{ KS }} 128 ; INC {{ MS }} 128 ; SET {{ qp }} CR0 ;;
    INC {{ MS }} 128 ; SET {{ kp }} CR0 ; SET {{ pos }} CR0 ;;
    SUB {{ o0 }} {{ ZERO }} CR1 ;;
    ADD {{ o1 }} {{ o0 }} {{ cr.hstride }} ;;

# -- per head pair: the K steps from delta = [h1 starts a new KV group] (to the
# next token: + Ts - T), counters, first loads.
j_start:
    SET {{ sa }} {{ TS }} ; ADD {{ sc }} {{ pos }} CR1 ; SUB {{ ix }} {{ ZERO }} CR1 ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;;
    SUB {{ sa }} {{ sa }} {{ K64 }} ; SET {{ mp }} CR0 ; SET {{ ost }} CR0 ;;
    ADD {{ sb }} {{ sa }} CR1 ;
    BNE {{ sc }} {{ GRP }} no_delta ;;
    ADD {{ sa }} {{ sa }} {{ K64 }} ; SUB {{ sb }} {{ sb }} {{ K64 }} ;;
no_delta:
    SUB {{ sc }} {{ sb }} {{ TS }} ; SET {{ ti }} CR0 ;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ MS }} ;;
    SUB {{ ost }} {{ ost }} CR1 ; SET {{ kt }} CR0 ; ADD {{ sc }} {{ sc }} {{ DTS }} ;
    BLT.S {{ qp }} {{ NPR }} j_pair ;;
# single mode: K steps 1 - 63 Ts to the next tile, 1 - 64 Ts + Ts - T to the next token
    SUB {{ sc }} {{ ZERO }} {{ K64 }} ;;
    ADD {{ sb }} {{ sc }} {{ TS }} ; INC {{ sc }} 1 ;;
    INC {{ sb }} 1 ; ADD {{ sc }} {{ sc }} {{ DTS }} ;
    BZ {{ MSKD }} u_single ;;
    B m_single ;;
j_pair:
    BZ {{ MSKD }} u_pair ;;
    B m_pair ;;

{{ token_loops("m", true) }}
{{ token_loops("u", false) }}

# -- after a head pair: phantom rows (odd lq), the next pair's pointers.
pair_end:
    SET {{ kt }} CR0 ;
    BEQ {{ LQ }} {{ LQ2 }} pair_next ;;
    ADD {{ o0 }} {{ o0 }} {{ ost }} ; ADD {{ o1 }} {{ o1 }} {{ ost }} ;;
pair_ph:
    INC {{ o0 }} 2 ; INC {{ kt }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ o0 }} ;;
    INC {{ o1 }} 2 ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ o1 }} ;
    BLE.S {{ kt }} {{ TM1 }} pair_ph ;;
pair_next:
    ADD {{ o0 }} {{ o1 }} CR0 ; SUB {{ qp }} {{ qp }} {{ cr.qrew }} ; INC {{ pos }} 2 ;;
    ADD {{ o1 }} {{ o0 }} {{ cr.hstride }} ;;
g_step:
    BLT.S {{ pos }} {{ GRP }} g_done ;;
    SUB {{ pos }} {{ pos }} {{ GRP }} ; ADD {{ kp }} {{ kp }} {{ K64 }} ;
    B g_step ;;
g_done:
    BLT.S {{ qp }} {{ NJ }} j_start ;;
    HALT ;;

single_end:
    SET {{ kt }} CR0 ;
    BEQ {{ LQ }} {{ LQ2 }} done ;;
    ADD {{ o0 }} {{ o0 }} {{ ost }} ;;
single_ph:
    INC {{ o0 }} 2 ; INC {{ kt }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ o0 }} ;
    BLT.S {{ kt }} {{ TM1 }} single_ph ;;
done:
    HALT ;;
