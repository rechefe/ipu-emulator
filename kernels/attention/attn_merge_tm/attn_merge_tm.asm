{#- ==========================================================================
    attn_merge_tm.asm -- the online-softmax merge of key-chunked attention: o[i] = SUM_c w_c[i] o_c[i], w_c = l_c 2^(c (m_c - M)) / SUM_j l_j 2^(c (m_j - M)), FP32.

    Attention over any lk as C key chunks: each chunk runs attn_scores ->
    attn_softmax_tm -> attn_v (hd / tm) on its own keys, so o_c is the chunk's
    normalised output, m_c (softmax's maxv: the raw row max of s) and
    rv_c = 1 / l_c its statistics. The full softmax is then exactly
    o = SUM_c w_c o_c: with M = max_c m_c, l_c' = l_c 2^(c (m_c - M)) is the
    chunk's share of the full sum. c = exp2_scale (> 0) as in the softmax.

    Per group of 128 queries of one head (one stats row h * nbh + g, a query a
    lane), lane-parallel, into the w scratch (rows 0 cM, 1 L, 2 1 / SUM,
    3 .. 3 + C - 1 the weights, 3 + C a zero row):
      max     cM = max_c c m_c                       (ACC.MAX, 2 words a chunk)
      chunk   a_c = 2^(c m_c - cM), L = 1 / rv_c, u_c = a_c L       (6 words)
      sum     1 / SUM_c u_c                                         (2 words)
      scale   w_c = u_c / SUM                                       (2 words)
    then the rows, two chunks a round (R0 = w_c0, R1 = w_c0+1, the weight of
    query i is lane i % 128, MULT.RC.VE's LR source): the first round
    o = w_0 o_0 + w_1 o_1 (2 words a row), each later one
    o = o + w_c0 o_c0 + w_c0+1 o_c0+1 (3 words a row: o read back). An odd C
    pairs its last chunk with the zero row (its own rows again, weight 0).
    Rows: o_c row (c lq + i) R + RH h + j, o row i R + RH h + j (attn_v_hd's
    token-major O: R = heads RH rows a query, RH = ceil(head_dim / 128);
    heads > 1 needs head_dim % 128 == 0, one head any head_dim). Lanes of a
    stats row past lq hold junk weights (0 / inf / NaN), never used.
    Cycles: test_attn_merge_tm.py's expected_cycles (the per-group words
    above, the rows 2 + 3 (ceil(C / 2) - 1) words each, pass set-up).

    ABI: oc CR2, mc CR3, rc CR4, o CR5, w CR6, exp2_scale CR7, CR8 = (R | RH
    - 1), lq R CR9, heads nbh CR10, CR11 = (C - 1 | C % 2), CR12 = (lq |
    128 R), lastoff = 2 (ceil(C / 2) - 1) lq R CR13, hreset = nbh 128 R - RH
    CR14, CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set CC = cr.exp2_scale %}
{%- set R = cr.rq ~ ".L" %}
{%- set RHM1 = cr.rq ~ ".H" %}
{%- set OR = cr.orows %}
{%- set SR = cr.sr %}
{%- set CM1 = cr.cc ~ ".L" %}
{%- set ODD = cr.cc ~ ".H" %}
{%- set LQ = cr.lqr ~ ".L" %}
{%- set G128 = cr.lqr ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set S128 = "LR1" %}
{%- set S256 = "LR2" %}
{%- set r = "LR3" %}
{%- set gq = "LR4" %}
{%- set rem = "LR5" %}
{%- set coff = "LR6" %}
{%- set wr = "LR7" %}
{%- set jj = "LR8" %}
{%- set a = "LR9" %}
{%- set b = "LR10" %}
{%- set q = "LR11" %}
{%- set qn = "LR12" %}
{%- set l = "LR13" %}
{%- set l128 = "LR14" %}
{%- set last = "LR15" %}
{%- macro mul(slot, src) -%}
MULT.RC.VE {{ slot }} {{ src }} 0 {{ ZERO }} {{ DS }} {{ QF }}
{%- endmacro %}
{%- macro vv(slot) -%}
MULT.RC.VV {{ slot }} R0 0 {{ ZERO }} {{ DS }} {{ QF }}
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ S128 }} CR0 ; SET {{ r }} CR0 ;;
    INC {{ S128 }} 128 ; SET {{ gq }} CR0 ; SET {{ rem }} {{ LQ }} ;;
    ADD {{ S256 }} {{ S128 }} {{ S128 }} ; ADD {{ a }} {{ ZERO }} {{ CM1 }} ;
    LD.MULT R0 {{ ZERO }} {{ cr.mc }} ;;
    INC {{ a }} 4 ;;
    MULT.EE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.w }} {{ a }} ;;

group:
{#- the weights of stats row r: cM = max c m_c into w row 0 #}
    ADD {{ a }} {{ r }} CR0 ; SET {{ l }} CR1 ; SET {{ q }} CR1 ;
    LD.MULT.CYCLIC {{ a }} {{ cr.mc }} {{ ZERO }} ;;
    ADD {{ a }} {{ a }} {{ SR }} ; ADD {{ qn }} {{ q }} CR1 ;
    {{ mul(ZERO, CC) }} ; ACC.MAX.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.w }} {{ ZERO }} ;;
mx:
    LD.MULT.CYCLIC {{ a }} {{ cr.mc }} {{ ZERO }} ;;
    ADD {{ a }} {{ a }} {{ SR }} ; INC {{ l }} 1 ;
    {{ mul(ZERO, CC) }} ; ACC.MAX ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.w }} {{ ZERO }} ; BLT.S {{ l }} {{ CM1 }} mx ;;
{#- per chunk: a_c = 2^(c m_c - cM) (row b), L = 1 / rv_c (row 1), u_c = a_c L (row b) #}
    ADD {{ a }} {{ r }} CR0 ; ADD {{ b }} {{ qn }} CR0 ; SET {{ l }} CR0 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.w }} {{ S256 }} ;;
ex:
    INC {{ b }} 1 ; LD.MULT.CYCLIC {{ a }} {{ cr.mc }} {{ ZERO }} ;;
    LD.MULT.CYCLIC {{ a }} {{ cr.rc }} {{ S128 }} ; {{ mul(ZERO, CC) }} ; ACC.ADD.FIRST ;;
    ADD {{ a }} {{ a }} {{ SR }} ; {{ mul(S256, "CR1") }} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{ DS }} {{ cr.w }} {{ b }} ;;
    LD.MULT R0 {{ b }} {{ cr.w }} ; {{ mul(S128, "CR1") }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT reciprocal {{ DS }} {{ cr.w }} {{ q }} ;;
    LD.MULT.CYCLIC {{ q }} {{ cr.w }} {{ ZERO }} ;;
    INC {{ l }} 1 ; {{ vv(ZERO) }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.w }} {{ b }} ; BLT.S {{ l }} {{ CM1 }} ex ;;
{#- 1 / SUM_c u_c into row 2 (R_ACC zeroed from cM: finite), the last chunk
    peeled: a partial sum may be subnormal, its reciprocal past fp32 #}
    ADD {{ b }} {{ qn }} CR0 ; SET {{ l }} CR1 ; {{ mul(S256, "CR0") }} ; ACC.ADD.FIRST ;;
sm:
    INC {{ b }} 1 ; LD.MULT.CYCLIC {{ b }} {{ cr.w }} {{ ZERO }} ;;
    INC {{ l }} 1 ; {{ mul(ZERO, "CR1") }} ; ACC.ADD ; BLT.S {{ l }} {{ CM1 }} sm ;;
    INC {{ b }} 1 ; LD.MULT.CYCLIC {{ b }} {{ cr.w }} {{ ZERO }} ;;
    {{ mul(ZERO, "CR1") }} ; ACC.ADD ; ACTIVATE.EXACT reciprocal {{ DS }} {{ cr.w }} {{ qn }} ;;
{#- w_c = u_c / SUM in place; last = min(rem, 128) - 1 #}
    ADD {{ b }} {{ qn }} CR0 ; SET {{ l }} CR0 ; SUB {{ last }} {{ rem }} CR1 ;
    LD.MULT R0 {{ qn }} {{ cr.w }} ;;
nm:
    INC {{ b }} 1 ; LD.MULT.CYCLIC {{ b }} {{ cr.w }} {{ ZERO }} ;;
    INC {{ l }} 1 ; {{ vv(ZERO) }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.w }} {{ b }} ; BLT.S {{ l }} {{ CM1 }} nm ;;
    SET {{ coff }} CR0 ; ADD {{ wr }} {{ qn }} CR1 ; BLT.S {{ last }} {{ S128 }} round ;;
    SUB {{ last }} {{ S128 }} CR1 ;;
{#- a round: chunks c0, c0 + 1 (coff = c0 lq R, wr = 3 + c0) #}
round:
    ADD {{ a }} {{ wr }} CR1 ; SET {{ jj }} CR0 ; LD.MULT R0 {{ wr }} {{ cr.w }} ;;
    LD.MULT R1 {{ a }} {{ cr.w }} ;;
pass:
    ADD {{ a }} {{ gq }} {{ jj }} ;;
    SUB {{ q }} {{ a }} {{ R }} ; ADD {{ qn }} {{ a }} CR0 ; ADD {{ a }} {{ a }} {{ coff }} ;;
    ADD {{ b }} {{ a }} {{ OR }} ; SET {{ l }} CR0 ; SUB {{ l128 }} {{ S128 }} CR1 ;
    BNE {{ coff }} {{ cr.lastoff }} pre ;;
    BEQ {{ ODD }} {{ ZERO }} pre ;;
    ADD {{ b }} {{ a }} CR0 ;;
pre:
    LD.MULT.CYCLIC {{ a }} {{ cr.oc }} {{ ZERO }} ; BEQ {{ coff }} {{ ZERO }} r0 ;;
    LD.MULT.CYCLIC {{ qn }} {{ cr.o }} {{ ZERO }} ;;
rk:
    INC {{ l128 }} 1 ; ADD {{ q }} {{ q }} {{ R }} ;
    LD.MULT.CYCLIC {{ a }} {{ cr.oc }} {{ S128 }} ; {{ mul(ZERO, "CR1") }} ; ACC.ADD.FIRST ;;
    ADD {{ a }} {{ a }} {{ R }} ; ADD {{ qn }} {{ q }} {{ R }} ;
    LD.MULT.CYCLIC {{ b }} {{ cr.oc }} {{ S256 }} ; {{ mul(S128, l) }} ; ACC.ADD ;;
    ADD {{ b }} {{ b }} {{ R }} ; INC {{ l }} 1 ;
    LD.MULT.CYCLIC {{ qn }} {{ cr.o }} {{ ZERO }} ; {{ mul(S256, l128) }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ q }} ; BLT.S {{ l }} {{ last }} rk ;;
    B pend ;;
r0:
    INC {{ l128 }} 1 ; ADD {{ q }} {{ q }} {{ R }} ; ADD {{ a }} {{ a }} {{ R }} ;
    LD.MULT.CYCLIC {{ b }} {{ cr.oc }} {{ S128 }} ; {{ mul(ZERO, l) }} ; ACC.ADD.FIRST ;;
    ADD {{ b }} {{ b }} {{ R }} ; INC {{ l }} 1 ;
    LD.MULT.CYCLIC {{ a }} {{ cr.oc }} {{ ZERO }} ; {{ mul(S128, l128) }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ q }} ; BLT.S {{ l }} {{ last }} r0 ;;
pend:
    INC {{ jj }} 1 ; BLT.S {{ jj }} {{ RHM1 }} pass ;;
    ADD {{ coff }} {{ coff }} {{ OR }} ; INC {{ wr }} 2 ; BGE.S {{ coff }} {{ cr.lastoff }} gend ;;
    ADD {{ coff }} {{ coff }} {{ OR }} ; B round ;;
gend:
    ADD {{ gq }} {{ gq }} {{ G128 }} ; INC {{ r }} 1 ; SUB {{ rem }} {{ rem }} {{ S128 }} ;;
    BLT.S {{ ZERO }} {{ rem }} group ;;
    SUB {{ gq }} {{ gq }} {{ cr.hreset }} ; SET {{ rem }} {{ LQ }} ;;
    BLT.S {{ r }} {{ SR }} group ;;
    HALT ;;
