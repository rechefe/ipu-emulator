{#- ==========================================================================
    attn_scores_dot.asm -- single-head scores for a wide head (D = 512), token-major Q / K, keys in the lanes, FP32: S[i, s] = SUM_c Q[i, c] K[s, c].

    Cosmos CV8x8x8's mid-block spatial attention is ONE head of 512. Keys in
    the lanes (attn_scores_hd) hold at most 256 query scalars in R0 | R1, so
    today's path splits the head into 4 x 128 and adds the 4 partial score
    matrices (a pass a score row). Here the channels are in the lanes (the
    dot orientation, attn_scores_win): the query's 4 row tiles sit in
    R_CYCLIC slots 0 / 128 / 256 / 384 for all its keys; per key 4 MULT.RC.VV
    of slot j by the key's tile j (R0 / R1 alternating, each loaded the word
    before its use), AGG.SUM into the key's lane (AGG.SUM.FIRST for tile 0):
    the head-dim sum costs nothing.

    Layout (rows of 128 lanes; T = ceil(lk / 128), np = ceil(lq / 2)):
    - q ["lq", 512], k ["lk", 512] token-major, row token 4 + j (gemm_tm).
    - s ["np T 2", 128] attn_softmax_tm's pair-interleaved rows (heads 1):
      query 2 p + m, tile kt at (p T + kt) 2 + m; lanes past lk 0; the
      phantom query of an odd lq a zero row.

    Program. Per query: 4 Q words (LD.MULT.CYCLIC, bubbles; the third
    zeroes R_ACC from the finite slot 0), then per key
    tile 4 words a key (the 4th stores the row: the last key's store is the
    final one, and loads the next key's tile 0), then a word zeroing R_ACC
    (lanes past a partial tile stay 0) and stepping the tile; 1 more word
    entering the last tile and leaving it (its key count), 1 a query (next
    query's K row 0, the pair-row step 1 / 2 T - 1).

    Cycles (pinned by test_attn_scores_dot.py) = 4 + lq (5 + 4 lk + T + min(T, 2)) + 1
    + [lq odd] (1 + T) + 1. Floor: 4 MAC words a (query, key); lane use 100%.

    ABI: q CR2, k CR3, s CR4, CR5 = (T - 1 | T + 1), CR6 = (the first tile's
    last lane | the last tile's), CR7 = (2 T | lq), odd = lq % 2 CR8,
    CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set TM1 = cr.tl ~ ".L" %}
{%- set TP1 = cr.tl ~ ".H" %}
{%- set J0 = cr.jb ~ ".L" %}
{%- set NKL = cr.jb ~ ".H" %}
{%- set T2 = cr.tq ~ ".L" %}
{%- set LQ = cr.tq ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set j = "LR1" %}
{%- set kp = "LR2" %}
{%- set qp = "LR3" %}
{%- set sp = "LR4" %}
{%- set S1 = "LR5" %}
{%- set S2 = "LR6" %}
{%- set S3 = "LR7" %}
{%- set kt = "LR8" %}
{%- set jb = "LR9" %}
{%- set qi = "LR10" %}
{%- set qb = "LR11" %}
{%- set ost = "LR12" %}
    SET {{ ZERO }} CR0 ; SET {{ S1 }} CR0 ; SET {{ qi }} CR0 ;;
    INC {{ S1 }} 128 ; SET {{ qb }} CR0 ; SUB {{ ost }} {{ ZERO }} {{ T2 }} ;;
    ADD {{ S2 }} {{ S1 }} {{ S1 }} ; SUB {{ qp }} {{ ZERO }} CR1 ; SET {{ kp }} CR0 ;;
    ADD {{ S3 }} {{ S2 }} {{ S1 }} ; SUB {{ j }} {{ ZERO }} CR1 ; INC {{ ost }} 1 ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;;
# -- per query: its 4 tiles into R_CYCLIC (K row 0 already in R0).
query:
    INC {{ qp }} 1 ; INC {{ qi }} 1 ; SET {{ sp }} {{ qb }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ ZERO }} ;;
    INC {{ qp }} 1 ; SET {{ kt }} CR1 ; SET {{ jb }} {{ J0 }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ S1 }} ;;
    INC {{ qp }} 1 ; ADD {{ ost }} {{ ost }} {{ T2 }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ S2 }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC {{ qp }} 1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ S3 }} ;;
# -- per key: 4 tiles AGG'd into lane j; the 4th word stores and loads the next key's tile 0.
key:
    INC {{ j }} 1 ; INC {{ kp }} 1 ;
    LD.MULT R1 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ j }} {{ DS }} ;;
    INC {{ kp }} 1 ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ S1 }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;;
    INC {{ kp }} 1 ;
    LD.MULT R1 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ S2 }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;;
    INC {{ kp }} 1 ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ S3 }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ sp }} ;
    BLT.S {{ j }} {{ jb }} key ;;
# -- after a tile: zero R_ACC, next row; the last tile's lane bound.
    SUB {{ j }} {{ ZERO }} CR1 ; INC {{ sp }} 2 ; INC {{ kt }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BLT.S {{ kt }} {{ TM1 }} key ;;
    SET {{ jb }} {{ NKL }} ;
    BLT.S {{ kt }} {{ TP1 }} key ;;
# -- after a query: K row 0 into R0, the next pair-row base (+ 1, + 2 T - 1).
    ADD {{ qb }} {{ qb }} {{ ost }} ; SUB {{ ost }} {{ ZERO }} {{ ost }} ; SET {{ kp }} CR0 ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    BLT.S {{ qi }} {{ LQ }} query ;;
# -- the phantom query of an odd lq: T zero rows.
    SUB {{ sp }} {{ qb }} CR1 ; SET {{ kt }} CR0 ;
    BZ {{ cr.odd }} done ;;
    DEC {{ sp }} 1 ;;
phantom:
    INC {{ sp }} 2 ; INC {{ kt }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ sp }} ;
    BLT.S {{ kt }} {{ TM1 }} phantom ;;
done:
    HALT ;;
