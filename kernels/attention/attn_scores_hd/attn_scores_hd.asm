{#- ==========================================================================
    attn_scores_hd.asm -- token-major attention scores for an even head_dim D of 6 to 128, or 256, keys in the lanes: S[h, i, keys] = SUM_c Q[i, D h + c] * K^T[(D g + c), keys] + M[i, keys], g = h // group, optional tanh softcap, FP32.

    The general-head_dim twin of attn_scores_tm (which stays the D = 64
    head-pair kernel of SmolVLA). One binary for every shape, MHA / GQA /
    MQA, masked or not, softcap or not: every count is a CR, the variants
    are run-time branches. The scale is applied by attn_softmax_tm.

    Layout (rows of 128 lanes; T = ceil(lk / 128), np = ceil(lq / 2)):
    - q ["lq", "128 * tq"] TOKEN-major, heads contiguous at stride D (what
      gemm_tm emits; tq >= ceil(heads D / 128) row tiles a token, a fused
      [q|k|v] row works): a head may straddle two row tiles.
    - k ["kv_heads * D", "lk"] CHANNEL-major K^T: row (D g + c) T + kt.
    - m ["lq", "lk"] query-major additive mask (0 / -1e30): row i T + kt.
    - s ["heads * np * T * 2", 128] attn_scores_tm's pair-interleaved rows:
      ((h np + p) T + kt) 2 + m for query 2 p + m; phantom query of an odd
      lq = 0. attn_softmax_tm reads it unchanged.
    - softcap (Gemma-2: w = cap tanh(scale q k / cap)): softcap_inv = scale
      / cap (0.0 = off). Then s = tanh(q k scale / cap) [+ m scale / cap];
      attn_softmax_tm's exp2_scale = cap log2(e), so the softmax sees
      cap tanh(scale q k / cap) + m scale (mask added after the cap, as
      Gemma-2 does; m scale is still -1e30-sized).

    Program. Loop nest head > token > kt > c. Per (head, token) the two Q
    row tiles holding the head (j0 = D h // 128 and j0 + 1) go to R0 / R1 (2
    bubble words: every MAC word's LOAD slot streams K^T); the scalar is
    element off + c of R0|R1, off = D h - 128 j0. One output row = D MAC
    words (K^T rows T apart through R_CYCLIC slots 0 / 128, c loop unrolled
    by 2) [+ 1 mask seed word], the last word stores. Softcap: a pre-pass
    writes qs = q softcap_inv (one word a Q row) and the rows store tanh; with a
    mask, a post-pass adds m softcap_inv (2 words a score row).

    Cycles (pinned by test_attn_scores_hd.py) ~ heads lq (2 + T (D +
    masked)) + lq tq (softcap) + per head ~12. Floor: D MACs per (unit,
    tile); lane use lk / (128 T).

    Key-tile ranges (kv_tiles, the host's per-query-block table): K^T and the
    mask may be laid out for Ts = kv_tiles >= T tiles (the whole sequence)
    while a call computes only its first T (lk keys): one call per query
    block of a structured mask (block-causal, causal), q / m / s / the
    softmax / P V of the block, keys past the block's last allowed tile never
    touched. Ts - T is added to the token step of K (sun) and to the mask
    pointer at each token's last tile; Ts = T is the dense layout (same
    words, same cycles).

    Batches (batch > 1, its own program: batch 1 pays nothing). q's batches
    are stacked token rows, as gemm_tm writes [B, L, C]: row (b lq + i) tq +
    j. K^T, the scores and all after them number the heads through the
    batches (head b heads + h, KV head b kv_heads + g), the mask is every
    batch's. After a batch's last head the Q tile and offset start again,
    past the batch's lq tq rows. Kept in the same registers by asking the
    dense layouts (Ts = T, tq = ceil(heads D / 128)): CR13.H holds heads,
    CR9.L the K step to the next tile, whose LR counts a batch's heads.
    The softcap's pre-pass runs per batch. Cycles: a batch 3 (4 when heads
    D fills its last tile), a KV group 1 more.

    ABI: q CR2, k CR3, m CR4 (or no_mask), s CR5, qs CR6, CR7 = (T - 1 | lq),
    CR8 = (D - 1 | tq - 1), CR9 = (D Ts | Ts), CR10 = (2 T | group), qrew = lq
    tq CR11, slast = 2 heads np T - 1 CR12, CR13 = (masked: 1 + Ts - T, the
    mask step at a token's last tile, else 0 | Ts - T),
    softcap_inv CR14, CR15 = (ds(128) | 2 np).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.L" %}
{%- set LQ2 = "CR15.H" %}
{%- set MASK = cr.m if masked else cr.no_mask %}
{%- set TM1 = cr.tl ~ ".L" %}
{%- set LQ = cr.tl ~ ".H" %}
{%- set DM1 = cr.dq ~ ".L" %}
{%- set TQM1 = cr.dq ~ ".H" %}
{%- set DT = cr.dt ~ ".L" %}
{%- set TS = cr.dt ~ ".H" %}
{%- set T2 = cr.tg ~ ".L" %}
{%- set GRP = cr.tg ~ ".H" %}
{%- set SCI = cr.softcap_inv %}
{%- set MSKD = "CR13.L" %}
{%- set DTS = "CR13.H" if batch == 1 %}                   {#- undefined with batches: 0, and CR13.H is HEADS -#}
{%- set ZERO = "LR0" %}
{%- set KS = "LR1" %}
{%- set MS = "LR2" %}
{%- set ix = "LR3" %}
{%- set kp = "LR4" %}
{%- set op = "LR5" %}
{%- set mp = "LR6" %}
{%- set qp = "LR7" %}
{%- set kt = "LR8" %}
{%- set ti = "LR9" %}
{%- set ost = "LR10" %}
{%- set off = "LR11" %}
{%- set bnd = "LR12" %}
{%- set skt = "LR13" if batch == 1 else cr.dt ~ ".L" %}   {#- K step to the next tile -#}
{%- set hc = "LR13" %}                                    {#- batch > 1: a batch's heads done -#}
{%- set HEADS = "CR13.H" %}                               {#- batch > 1 -#}
{%- set sun = "LR14" %}
{%- set pos = "LR15" %}

{#- One output row (D MACs). msk: mask seed word; fn: store activation;
    step: K step of the last word; x0 / x1 / xc: extra LR ops; cond. -#}
{%- macro row(name, msk, fn, step, x0, x1, xc, cond, mstep="CR1") %}
{{ name }}:
{%- if msk %}
    ADD {{ mp }} {{ mp }} {{ mstep }} ;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ MS }} ;
    MULT.RC.VE {{ MS }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
{%- endif %}
    SUB {{ ix }} {{ ix }} {{ DM1 }} ; ADD {{ kp }} {{ kp }} {{ TS }} ; {{ x0 }}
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
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ step }} ; INC {{ op }} 2 ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT {{ fn }} {{ DS }} {{ cr.s }} {{ op }} {{ ("; " ~ cond) if cond else "" }} ;;
{%- endmacro %}

{#- The token loop of one head: 2 Q loads, T - 1 middle rows, the last row. -#}
{%- macro tokens(t, msk, qt, fn) %}
{{ t }}_tok:
    ADD {{ op }} {{ op }} {{ ost }} ; SUB {{ ost }} {{ ZERO }} {{ ost }} ; ADD {{ qp }} {{ qp }} {{ TQM1 }} ;
    LD.MULT R0 {{ qp }} {{ qt }} ;;
    ADD {{ ix }} {{ off }} {{ DM1 }} ; ADD {{ qp }} {{ qp }} CR1 ;
    LD.MULT R1 {{ qp }} {{ qt }} ;
    BZ {{ TM1 }} {{ t }}_l ;;
{{ row(t ~ "_n", msk, fn, skt, "INC " ~ kt ~ " 1 ;", "", "", "BLT.S " ~ kt ~ " " ~ TM1 ~ " " ~ t ~ "_n") }}
{{ row(t ~ "_l", msk, fn, sun, "INC " ~ ti ~ " 1 ;", "SET " ~ kt ~ " CR0 ;", "SUB " ~ ost ~ " " ~ ost ~ " " ~ T2 ~ " ;", "BLT.S " ~ ti ~ " " ~ LQ ~ " " ~ t ~ "_tok", MSKD) }}
    B head_end ;;
{%- endmacro %}

{%- if batch == 1 %}
# -- prologue: constants, K steps (to the next tile 1 - (D - 1) Ts, to the next token 1 - (D - 1) Ts - T + 1).
    SET {{ ZERO }} CR0 ; SET {{ KS }} CR0 ; SET {{ MS }} CR0 ;;
    INC {{ KS }} 128 ; INC {{ MS }} 128 ; SUB {{ sun }} {{ ZERO }} {{ DT }} ;;
    INC {{ MS }} 128 ; INC {{ sun }} 1 ; SET {{ kp }} CR0 ;;
    ADD {{ skt }} {{ sun }} {{ TS }} ; SET {{ pos }} CR0 ; SET {{ off }} CR0 ;;
    SUB {{ op }} {{ ZERO }} CR1 ; SUB {{ qp }} {{ ZERO }} {{ TQM1 }} ; ADD {{ sun }} {{ sun }} {{ DTS }} ;
    BZ {{ SCI }} head_start ;;
# softcap pre-pass: qs = q * softcap_inv, one word a Q row (ti = row, mp = store row).
    SET {{ ti }} CR0 ; SUB {{ mp }} {{ ZERO }} CR1 ; SET {{ kt }} {{ cr.qrew }} ;
    LD.MULT.CYCLIC {{ ti }} {{ cr.q }} {{ ZERO }} ;;
    DEC {{ kt }} 1 ;;
{%- else %}
# -- prologue: constants, the K step to the next token (1 - D T: the one to the next tile - T).
    SET {{ ZERO }} CR0 ; SET {{ KS }} CR0 ; SET {{ MS }} CR0 ;;
    INC {{ KS }} 128 ; INC {{ MS }} 128 ; SET {{ sun }} {{ skt }} ;;
    INC {{ MS }} 128 ; SUB {{ sun }} {{ sun }} {{ TS }} ; SET {{ kp }} CR0 ;;
    SET {{ hc }} CR0 ; SET {{ pos }} CR0 ; SET {{ off }} CR0 ;;
    SUB {{ op }} {{ ZERO }} CR1 ; SUB {{ qp }} {{ ZERO }} {{ TQM1 }} ;;
# a batch: with a softcap its pre-pass, qs = q * softcap_inv over its lq tq rows from qp + tq - 1.
batch_start:
    ADD {{ ti }} {{ qp }} {{ TQM1 }} ;
    BZ {{ SCI }} head_start ;;
    SUB {{ mp }} {{ ti }} CR1 ; ADD {{ kt }} {{ ti }} {{ cr.qrew }} ;
    LD.MULT.CYCLIC {{ ti }} {{ cr.q }} {{ ZERO }} ;;
    DEC {{ kt }} 1 ;;
{%- endif %}
qs_row:
    ADD {{ ti }} {{ ti }} CR1 ; ADD {{ mp }} {{ mp }} CR1 ;
    LD.MULT.CYCLIC {{ ti }} {{ cr.q }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ SCI }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.qs }} {{ mp }} ;
    BLT.S {{ ti }} {{ kt }} qs_row ;;

# -- per head: first K row, first mask row, the c-loop bound off + D - 4.
head_start:
    ADD {{ bnd }} {{ off }} {{ DM1 }} ; SET {{ mp }} CR0 ; SET {{ ti }} CR0 ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;;
    DEC {{ bnd }} 3 ; SET {{ ost }} CR0 ;
    LD.MULT.CYCLIC {{ ti }} {{ MASK }} {{ MS }} ;;
    SUB {{ ost }} {{ ost }} CR1 ; SET {{ kt }} CR0 ;
    BNZ {{ SCI }} c_tok ;;
    BZ {{ MSKD }} u_tok ;;
{{ tokens("m", true, cr.q, "identity") }}
{{ tokens("u", false, cr.q, "identity") }}
{{ tokens("c", false, cr.qs, "tanh") }}

# -- after a head: phantom rows (odd lq), the next head's K base, Q tile, offset.
head_end:
    SET {{ kt }} CR0 ;
    BEQ {{ LQ }} {{ LQ2 }} next_head ;;
    ADD {{ op }} {{ op }} {{ ost }} ;;
phantom:
    INC {{ op }} 2 ; INC {{ kt }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ op }} ;
    BLT.S {{ kt }} {{ TM1 }} phantom ;;
next_head:
    SUB {{ qp }} {{ qp }} {{ cr.qrew }} ; ADD {{ off }} {{ off }} {{ DM1 }} ; INC {{ pos }} 1 ;;
{%- if batch == 1 %}
    INC {{ off }} 1 ;
    BLT.S {{ pos }} {{ GRP }} tile_step ;;
    ADD {{ kp }} {{ kp }} {{ DT }} ; SET {{ pos }} CR0 ;;
{%- else %}
    INC {{ off }} 1 ; INC {{ hc }} 1 ;
    BLT.S {{ pos }} {{ GRP }} tile_step ;;
    SUB {{ kp }} {{ kp }} {{ sun }} ; SET {{ pos }} CR0 ;;
    INC {{ kp }} 1 ;;
{%- endif %}
tile_step:
    BLT.S {{ off }} {{ KS }} heads_left ;;
    SUB {{ off }} {{ off }} {{ KS }} ; INC {{ qp }} 1 ;
    B tile_step ;;
heads_left:
{%- if batch == 1 %}
    BLT.S {{ op }} {{ cr.slast }} head_start ;;
{%- else %}
    BLT.S {{ hc }} {{ HEADS }} head_start ;;
# the next batch's first Q row: past this one's, back over the tile steps
# (tq - 1 of them, tq when the last head ends its tile: off = 0).
    SUB {{ qp }} {{ qp }} {{ TQM1 }} ; SET {{ hc }} CR0 ;
    BNZ {{ off }} batch_next ;;
    DEC {{ qp }} 1 ;;
batch_next:
    ADD {{ qp }} {{ qp }} {{ cr.qrew }} ; SET {{ off }} CR0 ;
    BLT.S {{ op }} {{ cr.slast }} batch_start ;;
{%- endif %}

# -- softcap with a mask: s += m * softcap_inv, 2 words a score row. Rows (h, p, kt, m)
# read mask rows (2 p + m) Ts + kt: two pointers Ts apart (ti for m = 0, mp for 1).
    BZ {{ SCI }} done ;;
    BZ {{ MSKD }} done ;;
    SET {{ op }} CR0 ; SET {{ ti }} CR0 ; SET {{ mp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ op }} {{ cr.s }} {{ ZERO }} ;;
    SUB {{ ix }} {{ ZERO }} CR1 ; SET {{ kt }} CR0 ; SET {{ qp }} CR0 ;;
fix_pair:
    LD.MULT.CYCLIC {{ ti }} {{ MASK }} {{ MS }} ;
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ op }} {{ op }} CR1 ;
    LD.MULT.CYCLIC {{ op }} {{ cr.s }} {{ ZERO }} ;
    MULT.RC.VE {{ MS }} {{ SCI }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ ix }} ;;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ MS }} ;
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ op }} {{ op }} CR1 ; INC {{ kt }} 1 ;
    LD.MULT.CYCLIC {{ op }} {{ cr.s }} {{ ZERO }} ;
    MULT.RC.VE {{ MS }} {{ SCI }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ ix }} ;;
    INC {{ ti }} 1 ; INC {{ mp }} 1 ;
    BLE.S {{ kt }} {{ TM1 }} fix_pair ;;
    ADD {{ ti }} {{ ti }} {{ TS }} ; ADD {{ mp }} {{ mp }} {{ TS }} ; SET {{ kt }} CR0 ;;
    INC {{ qp }} 2{% if batch == 1 %} ; ADD {{ ti }} {{ ti }} {{ DTS }} ; ADD {{ mp }} {{ mp }} {{ DTS }}{% endif %} ;;
    BLT.S {{ qp }} {{ LQ2 }} fix_pair ;;
    SET {{ qp }} CR0 ; SET {{ ti }} CR0 ; SET {{ mp }} {{ TS }} ;
    BLT.S {{ ix }} {{ cr.slast }} fix_pair ;;
done:
    HALT ;;
