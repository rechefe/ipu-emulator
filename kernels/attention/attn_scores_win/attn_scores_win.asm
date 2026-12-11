{#- ==========================================================================
    attn_scores_win.asm -- windowed self-attention scores, token-major, FP32: S[h, w nq + i, j] = SUM_c Q[w nq + i, D h + c] K[w n + j, D h + c].

    Hiera / Swin attend inside windows of n = 16 .. 128 tokens. Keys in the
    lanes (attn_scores_hd) spend head_dim MACs a query on a 128-lane K^T row
    that holds n keys (12% of the lanes at n = 16) and need a K^T per window.
    Here the channels are in the lanes (the dot orientation, conv2d_tm_agg):
    per (head, query, key) one MULT.RC.VV of the query's Q tile (R0) by the
    key's K tile (R_CYCLIC slot 0), masked to the head's lanes (R_MASK slot
    0), AGG.SUM into lane j of R_ACC. A head straddling two row tiles adds
    the second tile (R1, slot 1 at element 128, mask slot 1) as a second
    word: AGG.SUM into the same lane. The windows walk in one call: Q and K
    are token-major rows (window-major order, gather_rows), key j of query
    w nq + i is K row w n + j. nq = n, or n / 4 with q_stride 2 (Hiera's
    pooled-query blocks: Q max-pooled 2x2 inside each window, K / V not).

    Layout (rows of 128 lanes, ct = ceil(heads D / 128) tiles a token):
    - q ["lq", "128 ct"] (lq = windows nq), k ["lk", "128 ct"] (lk =
      windows n): row q ct + t, heads at stride D.
    - s ["heads 2 np", 128]: row h 2 np + q, lane j < n (lanes past n stay 0:
      AGG writes lanes < n only, R_ACC starts 0); the phantom query of an odd
      lq is a zero row. That is attn_softmax_tm's s at (heads, lq, lk = n).
    - hm (scratch, gen.py:head_masks): row h, the R_MASK image of head h.

    Program. Per head (offset off = D h mod 128 in tile t0 = D h // 128,
    straddling when off > 128 - D): per query a Q word (LD.MULT R0; the
    straddling form a second, R1) then n MAC words (2 n straddling), each
    loading the next key's K row(s) into the slot(s) it has just read; the
    last stores the row and loads the next query's first K row(s) (the same
    window's, or the next window's after the window's last query, found by
    the Q row qp = kl: one more word a window; kl steps nq ct, kn n ct).

    Cycles (pinned by test_attn_scores_win.py) = 4 + SUM over heads of
    (5 + lq (n + 1) + windows + [lq odd] + [off + D >= 128]) for a head inside
    a tile, (7 + lq (2 n + 2) + windows + [lq odd] + [off + D >= 128]) for a
    straddling one. Floor: n MAC words a (head, query); lane use D / 128.

    ABI: q CR2, k CR3, s CR4, hm CR5, CR6 = (ct | n ct), CR7 = (n - 2 | n -
    3), CR12 = ((nq - 1) ct | nq ct), CR8 = (128 - D | heads), CR9 = (D | lq % 2), qlast = (lq - 1) ct
    CR10, lq2 = 2 np CR11, CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set CT = "CR6.L" %}
{%- set NCT = "CR6.H" %}
{%- set QW1 = "CR12.L" %}
{%- set QNCT = "CR12.H" %}
{%- set NM2 = "CR7.L" %}
{%- set NM3 = "CR7.H" %}
{%- set THR = "CR8.L" %}
{%- set HEADS = "CR8.H" %}
{%- set D = "CR9.L" %}
{%- set ODD = "CR9.H" %}
{%- set ZERO = "LR0" %}
{%- set j = "LR1" %}
{%- set kp = "LR2" %}
{%- set qp = "LR3" %}
{%- set kn = "LR4" %}
{%- set kl = "LR5" %}
{%- set sp = "LR6" %}
{%- set hh = "LR7" %}
{%- set off = "LR8" %}
{%- set t0 = "LR9" %}
{%- set ql = "LR10" %}
{%- set q1 = "LR11" %}
{%- set C128 = "LR12" %}
{%- set kq = "LR13" %}
{%- set sb = "LR14" %}
    SET {{ ZERO }} CR0 ; SET {{ C128 }} CR0 ; SET {{ hh }} CR0 ;
    LD.MASK {{ ZERO }} {{ cr.hm }} ;;
    INC {{ C128 }} 128 ; SET {{ off }} CR0 ; SET {{ t0 }} CR0 ;
    MULT.RC.VE {{ ZERO }} CR0 7 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SUB {{ sb }} {{ ZERO }} CR1 ;;
# -- per head: the mask image, the first K row(s), the window and head bounds.
head_start:
    SET {{ qp }} {{ t0 }} ; SET {{ kn }} {{ t0 }} ; ADD {{ kl }} {{ t0 }} {{ QW1 }} ;
    LD.MASK {{ hh }} {{ cr.hm }} ;;
    ADD {{ ql }} {{ t0 }} {{ cr.qlast }} ; SET {{ sp }} {{ sb }} ;
    LD.MULT.CYCLIC {{ kn }} {{ cr.k }} {{ ZERO }} ;
    BLT.S {{ THR }} {{ off }} s_pre ;;
# -- a head inside one tile: per query 1 + n words.
n_blk:
    SET {{ kp }} {{ kn }} ; SUB {{ j }} {{ ZERO }} CR1 ;
    LD.MULT R0 {{ qp }} {{ cr.q }} ;
    BNE {{ qp }} {{ kl }} n_in ;;
    ADD {{ kn }} {{ kn }} {{ NCT }} ; ADD {{ kl }} {{ kl }} {{ QNCT }} ;;
n_in:
    INC {{ j }} 1 ; ADD {{ kp }} {{ kp }} {{ CT }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ j }} {{ DS }} ;
    BLT.S {{ j }} {{ NM3 }} n_in ;;
    INC {{ j }} 1 ; ADD {{ qp }} {{ qp }} {{ CT }} ; INC {{ sp }} 1 ;
    LD.MULT.CYCLIC {{ kn }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ j }} {{ DS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ sp }} ;
    BLT.S {{ qp }} {{ ql }} n_blk ;;
# -- after a head: the phantom row of an odd lq, the next head's offset / tile.
head_end:
    ADD {{ sb }} {{ sb }} {{ cr.lq2 }} ; INC {{ hh }} 1 ; ADD {{ off }} {{ off }} {{ D }} ;
    BZ {{ ODD }} next_tile ;;
    INC {{ sp }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 7 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ sp }} ;;
next_tile:
    BLT.S {{ off }} {{ C128 }} next_head ;;
    SUB {{ off }} {{ off }} {{ C128 }} ; INC {{ t0 }} 1 ;;
next_head:
    BLT.S {{ hh }} {{ HEADS }} head_start ;;
    HALT ;;
# -- a head straddling tiles t0 / t0 + 1: per query 2 + 2 n words.
s_pre:
    ADD {{ kq }} {{ kn }} CR1 ;
    LD.MULT.CYCLIC {{ kq }} {{ cr.k }} {{ C128 }} ;;
s_blk:
    SET {{ kp }} {{ kn }} ; SUB {{ j }} {{ ZERO }} CR1 ; ADD {{ q1 }} {{ qp }} CR1 ;
    LD.MULT R0 {{ qp }} {{ cr.q }} ;;
    LD.MULT R1 {{ q1 }} {{ cr.q }} ;
    BNE {{ qp }} {{ kl }} s_in ;;
    ADD {{ kn }} {{ kn }} {{ NCT }} ; ADD {{ kl }} {{ kl }} {{ QNCT }} ;;
s_in:
    INC {{ j }} 1 ; ADD {{ kp }} {{ kp }} {{ CT }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ j }} {{ DS }} ;;
    ADD {{ kq }} {{ kp }} CR1 ;
    LD.MULT.CYCLIC {{ kq }} {{ cr.k }} {{ C128 }} ;
    MULT.RC.VV {{ C128 }} R1 1 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;
    BLT.S {{ j }} {{ NM2 }} s_in ;;
    INC {{ j }} 1 ; ADD {{ kq }} {{ kn }} CR1 ;
    LD.MULT.CYCLIC {{ kn }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ j }} {{ DS }} ;;
    ADD {{ qp }} {{ qp }} {{ CT }} ; INC {{ sp }} 1 ;
    LD.MULT.CYCLIC {{ kq }} {{ cr.k }} {{ C128 }} ;
    MULT.RC.VV {{ C128 }} R1 1 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ sp }} ;
    BLT.S {{ qp }} {{ ql }} s_blk ;;
    B head_end ;;
