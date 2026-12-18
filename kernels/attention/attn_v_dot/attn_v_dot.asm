{#- ==========================================================================
    attn_v_dot.asm -- single-head attention output for a wide head (D = 128 ct, ct = 2..4), token-major V / O: O[i, c] = rv[i] * SUM_s e[i, s] V[s, c], FP32.

    The partner of attn_scores_dot after attn_softmax_tm (heads 1). Today's
    path splits a 512 head into 4 heads of 128 over V^T (attn_v_hd), which
    needs e once a head; here one head reads e once a 128-channel O tile.

    Layout (rows of 128 lanes; T = ceil(lk / 128), np = ceil(lq / 2)):
    - e ["np T 2", 128] attn_softmax_tm's numerators (query 2 p + m, tile kt
      at (p T + kt) 2 + m); rv ["nbh", 128] lane i % 128 of row i // 128.
    - v ["lk", "D"], o ["lq", "D"] token-major: row token ct + j.
    - st (scratch) ["lq ct", 128]: the unscaled sums, o's rows.

    Pass 1, per (query i, O tile j): V row (0, j) into R_CYCLIC slot 0, the
    e row of tile 0 into R0 and R_ACC zeroed; then one word a key: MULT.RC.VE
    slot 0 (key s's V tile, loaded the word before: MULT reads R_CYCLIC at
    cycle start, so every word loads key s + 1 into the slot it reads) by
    R0[s % 128], ACC.ADD; a word a tile loads the next e row; the last tile's
    exit word stores st. Pass 2, one word an O row: st row r * rv[i] (R0 =
    rv row i // 128, a word a 128 queries), loading row r + 1.

    Cycles (pinned by test_attn_v_dot.py) = 3 + lq (ct (3 + lk + T + min(T,
    2)) + 1) + 3 + lq (ct + 1) + nbh + min(nbh, 2) + 1. Floor: lk MAC words a
    (query, tile); lane use 100%.

    ABI: e CR2, v CR3, o CR4, st CR5, rv CR6, CR7 = (T - 1 | T + 1), CR8 =
    (the first tile's last key - 1 | the last tile's), CR9 = (ct | 2 T),
    CR10 = (lq ct - 1 | ct - 1), CR11 = (nbh - 2 | nbh), CR12 = (the first
    rv block's last query | the last block's), CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set TM1 = cr.tl ~ ".L" %}
{%- set TP1 = cr.tl ~ ".H" %}
{%- set J0 = cr.jb ~ ".L" %}
{%- set NKL = cr.jb ~ ".H" %}
{%- set CT = cr.ctt ~ ".L" %}
{%- set T2 = cr.ctt ~ ".H" %}
{%- set SPL = cr.spl ~ ".L" %}
{%- set CTM1 = cr.spl ~ ".H" %}
{%- set NBM2 = cr.nb ~ ".L" %}
{%- set NBR = cr.nb ~ ".H" %}
{%- set QB0 = cr.qb ~ ".L" %}
{%- set QBL = cr.qb ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set ln = "LR1" %}
{%- set vp = "LR2" %}
{%- set ep = "LR3" %}
{%- set sp = "LR4" %}
{%- set kt = "LR5" %}
{%- set jb = "LR6" %}
{%- set jj = "LR7" %}
{%- set eb = "LR8" %}
{%- set ost = "LR9" %}
{%- set t2 = "LR10" %}
{%- set r = "LR11" %}
{%- set lr = "LR12" %}
{%- set li = "LR13" %}
{%- set rvp = "LR14" %}
{%- set qb1 = "LR15" %}
    SET {{ ZERO }} CR0 ; SET {{ jj }} CR0 ; SET {{ eb }} CR0 ;;
    SUB {{ ln }} {{ ZERO }} CR1 ; SUB {{ sp }} {{ ZERO }} CR1 ; SET {{ t2 }} {{ T2 }} ;;
    SET {{ ost }} CR1 ;;
# -- per (query, O tile): V row (0, j), the e row of tile 0, R_ACC zeroed.
ij:
    INC {{ sp }} 1 ; SET {{ vp }} {{ jj }} ; SET {{ jb }} {{ J0 }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;;
    INC {{ jj }} 1 ; SET {{ ep }} {{ eb }} ; SET {{ kt }} CR1 ;
    LD.MULT R0 {{ ep }} {{ cr.e }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
key:
    INC {{ ln }} 1 ; ADD {{ vp }} {{ vp }} {{ CT }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ ln }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ ln }} {{ jb }} key ;;
    SUB {{ ln }} {{ ZERO }} CR1 ; INC {{ ep }} 2 ; INC {{ kt }} 1 ;
    LD.MULT R0 {{ ep }} {{ cr.e }} ;
    BLT.S {{ kt }} {{ TM1 }} key ;;
    SET {{ jb }} {{ NKL }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ sp }} ;
    BLT.S {{ kt }} {{ TP1 }} key ;;
    BLT.S {{ jj }} {{ CT }} ij ;;
    SET {{ jj }} CR0 ; ADD {{ eb }} {{ eb }} {{ ost }} ; SUB {{ ost }} {{ t2 }} {{ ost }} ;
    BLT.S {{ sp }} {{ SPL }} ij ;;
# -- pass 2: o row r = st row r * rv[i], R0 = rv row i // 128.
    SUB {{ r }} {{ ZERO }} CR1 ; SET {{ lr }} CR0 ; SET {{ rvp }} CR0 ;;
    SET {{ li }} CR0 ; SET {{ jj }} CR0 ; SET {{ qb1 }} {{ QB0 }} ;
    LD.MULT R0 {{ rvp }} {{ cr.rv }} ;;
    LD.MULT.CYCLIC {{ lr }} {{ cr.st }} {{ ZERO }} ;;
row:
    INC {{ lr }} 1 ; INC {{ r }} 1 ; INC {{ jj }} 1 ;
    LD.MULT.CYCLIC {{ lr }} {{ cr.st }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ li }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ r }} ;
    BLT.S {{ jj }} {{ CTM1 }} row ;;
    INC {{ li }} 1 ; SET {{ jj }} CR0 ;
    BLT.S {{ li }} {{ qb1 }} row ;;
    INC {{ rvp }} 1 ; SET {{ li }} CR0 ;
    LD.MULT R0 {{ rvp }} {{ cr.rv }} ;
    BLT.S {{ rvp }} {{ NBM2 }} row ;;
    SET {{ qb1 }} {{ QBL }} ;
    BLT.S {{ rvp }} {{ NBR }} row ;;
    HALT ;;
