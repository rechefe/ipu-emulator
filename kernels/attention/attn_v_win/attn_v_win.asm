{#- ==========================================================================
    attn_v_win.asm -- windowed self-attention output, token-major, FP32: O[w nq + i, D h + c] = rv[h, q] SUM_j e[h, q, j] V[w n + j, D h + c].

    attn_v_hd reads V^T (a cm_out gemm a window) and spends head_dim words a
    query on 128-lane e rows that hold n keys. Here V stays token-major (the
    qkv gemm's rows, window-major): per (query, key) one MULT.RC.VE of the
    key's V tile (R_CYCLIC slot 0) by the probability p[h, q, j] (R0 lane
    j), masked to the head's lanes of the tile (R_MASK slot 0), so a query
    costs n words a (tile, head in the tile) and O rows are written whole.

    Pass 1 (rv): p = e rv into the scratch p (e's rows), one word a row,
    per 128 rows of a head 5 more (the rv row, the bound, the first e row,
    the batch step).
    Pass 2, per O tile t (heads ha, and hb when a second head starts in
    the tile and exists): per query the p row(s) (R0 = p[ha, q], R1 = p[hb,
    q]) with an accumulator clear (mask slot 7 is 0), then n words (one
    head: MAC + the next key's V row) or 2 n (two heads: MAC ha, MAC hb +
    the next V row), the last storing O row q ct + t and loading the next
    query's first V row (the next window's after the window's last query,
    found by the O row qp = kl: one more word a window; kl steps nq ct, kn
    n ct). nq = n, or n / 4 with q_stride 2 (Hiera's pooled-query blocks:
    e / p / O have nq rows a window, V n).

    Layout (rows of 128 lanes, ct = ceil(heads D / 128)): e / p ["heads 2
    np", 128] row h 2 np + q, lane j; rv ["heads nbh", 128]; v ["lk", "128
    ct"], o ["lq", "128 ct"] (lk = windows n, lq = windows nq) row q ct + t, heads at stride D (o lanes past heads D: 0). hm
    (scratch, gen.py:tile_masks) row t: tile t's R_MASK image.

    Cycles (pinned by test_attn_v_win.py) = 6 + heads (2 + lq + 5 nbq) +
    SUM over tiles (lq (n + 1) one head | lq (2 n + 2) two heads, + windows
    + 6, + 1 for one head when the tile's last head starts in it, + 2 a head
    the tile step passes). Floor: n MAC words a (query, head part); lane use
    D / 128.

    ABI: e CR2, rv CR3, v CR4, o CR5, p CR6, hm CR7, CR8 = (ct | n ct), CR9 =
    (n - 2 | n - 3), CR10 = ((nq - 1) ct | nq ct), qlast = (lq - 1) ct CR11, CR12 =
    (2 np | heads), CR13 = (D | heads - 1), CR14 = (nbq - 1 | last batch rows
    - 2), CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set CT = "CR8.L" %}
{%- set NCT = "CR8.H" %}
{%- set QW1 = "CR10.L" %}
{%- set QNCT = "CR10.H" %}
{%- set NM2 = "CR9.L" %}
{%- set NM3 = "CR9.H" %}
{%- set LQ2 = "CR12.L" %}
{%- set HEADS = "CR12.H" %}
{%- set D = "CR13.L" %}
{%- set HM1 = "CR13.H" %}
{%- set NBQ1 = "CR14.L" %}
{%- set LB2 = "CR14.H" %}
{%- set ZERO = "LR0" %}
{%- set jA = "LR1" %}
{%- set jB = "LR2" %}
{%- set vp = "LR3" %}
{%- set qp = "LR4" %}
{%- set kn = "LR5" %}
{%- set kl = "LR6" %}
{%- set ql = "LR7" %}
{%- set op = "LR8" %}
{%- set pa = "LR9" %}
{%- set pb = "LR10" %}
{%- set C128 = "LR11" %}
{%- set tt = "LR12" %}
{%- set ha = "LR13" %}
{%- set nxt = "LR14" %}
{%- set pa0 = "LR15" %}
    SET {{ ZERO }} CR0 ; SET {{ C128 }} CR0 ; SET {{ tt }} CR0 ;
    LD.MASK {{ ZERO }} {{ cr.hm }} ;;
    INC {{ C128 }} 128 ; INC {{ tt }} 126 ; SET {{ ha }} CR0 ;;
    SET {{ pa0 }} CR0 ; SET {{ kn }} CR0 ;;
# -- pass 1: p = e rv, per head (row base pa0, rv row kn) per batch of 128 rows (jB).
p1_head:
    SUB {{ vp }} {{ pa0 }} CR1 ; SET {{ qp }} {{ pa0 }} ; SET {{ jB }} CR0 ;;
p1_batch:
    SUB {{ jA }} {{ ZERO }} CR1 ; SET {{ kl }} {{ LB2 }} ;
    LD.MULT R0 {{ kn }} {{ cr.rv }} ;
    BGE.S {{ jB }} {{ NBQ1 }} p1_go ;;
    SET {{ kl }} {{ tt }} ;;
p1_go:
    LD.MULT.CYCLIC {{ qp }} {{ cr.e }} {{ ZERO }} ;;
p1_row:
    INC {{ jA }} 1 ; INC {{ vp }} 1 ; INC {{ qp }} 1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.e }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ jA }} 2 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.p }} {{ vp }} ;
    BLT.S {{ jA }} {{ kl }} p1_row ;;
    INC {{ jB }} 1 ; INC {{ kn }} 1 ;;
    BLE.S {{ jB }} {{ NBQ1 }} p1_batch ;;
    ADD {{ pa0 }} {{ pa0 }} {{ LQ2 }} ; INC {{ ha }} 1 ;;
    BLT.S {{ ha }} {{ HEADS }} p1_head ;;
# -- pass 2, per O tile tt: head ha (p rows from pa0), the next head's start nxt (tile-relative).
    SET {{ tt }} CR0 ; SET {{ ha }} CR0 ; SET {{ pa0 }} CR0 ;;
    ADD {{ nxt }} {{ ZERO }} {{ D }} ;;
p2_tile:
    SET {{ qp }} {{ tt }} ; SET {{ kn }} {{ tt }} ; ADD {{ kl }} {{ tt }} {{ QW1 }} ;
    LD.MASK {{ tt }} {{ cr.hm }} ;;
    ADD {{ ql }} {{ tt }} {{ cr.qlast }} ; SET {{ pa }} {{ pa0 }} ;
    LD.MULT.CYCLIC {{ kn }} {{ cr.v }} {{ ZERO }} ;
    BLE.S {{ C128 }} {{ nxt }} one ;;
    BGE.S {{ ha }} {{ HM1 }} one ;;
# -- two heads in the tile: per query 2 + 2 n words.
two:
    SET {{ vp }} {{ kn }} ; SUB {{ jA }} {{ ZERO }} CR1 ; ADD {{ pb }} {{ pa }} {{ LQ2 }} ;
    LD.MULT R0 {{ pa }} {{ cr.p }} ;
    MULT.RC.VE {{ ZERO }} CR0 7 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    LD.MULT R1 {{ pb }} {{ cr.p }} ;
    BNE {{ qp }} {{ kl }} t_in ;;
    ADD {{ kn }} {{ kn }} {{ NCT }} ; ADD {{ kl }} {{ kl }} {{ QNCT }} ;;
t_in:
    INC {{ jA }} 1 ; ADD {{ vp }} {{ vp }} {{ CT }} ; SET {{ op }} {{ qp }} ;
    MULT.RC.VE {{ ZERO }} {{ jA }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ jB }} {{ jA }} {{ C128 }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ jB }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ jA }} {{ NM2 }} t_in ;;
    INC {{ jA }} 1 ; INC {{ pa }} 1 ;
    MULT.RC.VE {{ ZERO }} {{ jA }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ jB }} {{ jA }} {{ C128 }} ; ADD {{ qp }} {{ qp }} {{ CT }} ;
    LD.MULT.CYCLIC {{ kn }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ jB }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ op }} ;
    BLT.S {{ qp }} {{ ql }} two ;;
# -- the next tile: nxt - 128, then past every head starting before it.
tile_end:
    INC {{ tt }} 1 ; SUB {{ nxt }} {{ nxt }} {{ C128 }} ;;
adv:
    BLT.S {{ ZERO }} {{ nxt }} adv_done ;;
    ADD {{ nxt }} {{ nxt }} {{ D }} ; INC {{ ha }} 1 ; ADD {{ pa0 }} {{ pa0 }} {{ LQ2 }} ;
    B adv ;;
adv_done:
    BLT.S {{ tt }} {{ CT }} p2_tile ;;
    HALT ;;
# -- one head in the tile: per query 1 + n words.
one:
    SET {{ vp }} {{ kn }} ; SUB {{ jA }} {{ ZERO }} CR1 ;
    LD.MULT R0 {{ pa }} {{ cr.p }} ;
    MULT.RC.VE {{ ZERO }} CR0 7 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BNE {{ qp }} {{ kl }} o_in ;;
    ADD {{ kn }} {{ kn }} {{ NCT }} ; ADD {{ kl }} {{ kl }} {{ QNCT }} ;;
o_in:
    INC {{ jA }} 1 ; ADD {{ vp }} {{ vp }} {{ CT }} ; SET {{ op }} {{ qp }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ jA }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ jA }} {{ NM3 }} o_in ;;
    INC {{ jA }} 1 ; INC {{ pa }} 1 ; ADD {{ qp }} {{ qp }} {{ CT }} ;
    LD.MULT.CYCLIC {{ kn }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ jA }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ op }} ;
    BLT.S {{ qp }} {{ ql }} one ;;
    B tile_end ;;
