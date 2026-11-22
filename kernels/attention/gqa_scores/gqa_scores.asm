{#- ==========================================================================
    gqa_scores.asm -- masked GQA attention scores, key-major: S[h, s, i] = scale * SUM_c Q[h, c, i] * K[h // group, s, c] + M[s, i], FP32.

    SmolVLA / Llama grouped-query attention (15 query heads over 5 KV heads,
    head_dim 64, scale 1/8): query head h reads KV head g = h // group, group =
    heads / kv_heads. One binary for every shape: every count is a CR.

    Layout (all XMEM operands are rows; tiles = ceil(lq / 128) query tiles):
    - q  ["heads * head_dim", "lq"] channel-major, what rope emits: row
      (h * head_dim + c) * tiles + t, queries in the lanes, zero padding.
    - k  ["kv_heads", "lk", "head_dim"] KEY-major: row g * lk + s holds key s's
      head_dim channels in its first lanes. The K projection must emit this
      (token-major) layout, as the MobileViT key-major chain's does.
    - m  ["lk", "lq"] key-major additive mask, host-precomputed: 0 (attend) or
      -1e30 (masked; finite, never -inf, so the arithmetic stays NaN-free and a
      fully masked query softmaxes to uniform, as torch's finfo.min fill does).
      Shared by every head; read only when `masked` (a run-time branch: with
      masked = false the program never touches it).
    - s  ["heads", "lk", "lq"] key-major scores: row (h * lk + s) * tiles + t,
      queries in the lanes = per head exactly softmax_columns' (rows = lk,
      width = lq) input, the softmax over keys a lane-wise reduce down the rows.
    - qs (scratch) = scale * q, written once by pass 1 (heads * head_dim * tiles
      words, about 1/lk of the work); pass 2 then needs no multiply for scale.

    Pass 2 mapping: lanes = queries. R_CYCLIC slot 0 streams one Q row per
    MULT (vector), R0 holds the key row K[g, s, :] (scalar by element index c),
    R_CYCLIC slot 128 holds the mask row M[s, tile]. Loop nest g > s > tile >
    j (the group's heads) > c: K is loaded once per (g, s) and serves
    group * tiles output rows, M once per (s, tile) and serves the group.
    One output row (masked) = head_dim + 1 words, every one a MULT:
      W_M     MULT M * 1.0, ACC.ADD.FIRST        (seed with the mask)  + Q row 0
      c loop  MULT Q_c * K[c], ACC.ADD           c = 0 .. head_dim-2   + Q row c+1
      W_last  MULT Q_last * K[last], ACC.ADD, ACTIVATE -> s row, j loop branch
    Unmasked the seed word goes: head_dim words a row, the first MAC seeding
    with ACC.ADD.FIRST and W_last prefetching the next head's Q row 0.
    Per (s, tile) 2 words (rewind q/out pointers, next M row), per s 1 (next K
    row; unmasked 2), per kv head 3.

    Cycles ~ heads * lk * tiles * (head_dim + 1) + 2 * kv_heads * lk * tiles
    + kv_heads * lk + heads * head_dim * tiles (pass 1), measured in the report.
    Slot floor: MULT = head_dim MACs + 1 mask add per output row (no
    multiply-add of three terms exists, so the mask costs its MULT); LOAD =
    head_dim Q rows per output row (Q cannot stay resident: 64 rows) + K/M
    rows amortised over the group. The row loop is at the MULT floor; the only
    overhead is the per-(s, tile) bookkeeping, 2 / (group * (head_dim + 1)).

    Future work (not done): GQA head packing (the group's query heads side by
    side in the lanes when lq is small, 3 x 50 = 150 -> 2 tiles instead of 3)
    needs a packed Q layout from the producer and a packed softmax.

    ABI: q CR2, k CR3, m CR4 (when masked), s CR5, qs CR6, scale CR7 (MULT
    constant), CR8 = (tiles | head_dim - 3), CR9 = (group - 1 | kv_heads - 1),
    lk CR10, head_rows = lk * tiles CR11, q_rewind = group * head_dim * tiles
    - 1 CR12, o_rewind = group * lk * tiles - 1 CR13, masked CR14, CR15 =
    (ds(128) | qf).
========================================================================== -#}
{%- set DS     = "CR15.L" %}
{%- set MASK   = cr.m if masked else cr.no_mask %}   {#- the same CR4 either way: one binary; only the masked nest reads it #}
{%- set QF     = "CR15.H" %}
{%- set TILES  = cr.tq_cb ~ ".L" %}   {#- query tiles: Q / mask row stride #}
{%- set CBND   = cr.tq_cb ~ ".H" %}   {#- head_dim - 3: c-loop bound #}
{%- set GM1    = cr.gk ~ ".L" %}      {#- group - 1: j-loop bound #}
{%- set KVM1   = cr.gk ~ ".H" %}      {#- kv_heads - 1: g-loop bound #}
{%- set zero   = "LR0" %}   {#- const 0: R_CYCLIC slot 0, mask_shift, element 0 #}
{%- set mslot  = "LR1" %}   {#- 128: the R_CYCLIC slot of the mask row #}
{%- set c      = "LR2" %}   {#- channel index into R0 (= K[g, s, c]) #}
{%- set qp     = "LR3" %}   {#- qs row (pass 2) / q row (pass 1) #}
{%- set op     = "LR4" %}   {#- output row (pre-offset by -head_rows) / qs row (pass 1) #}
{%- set j      = "LR5" %}   {#- head within the group #}
{%- set blk    = "LR6" %}   {#- pass 1: rows per kv group #}
{%- set clast  = "LR8" %}   {#- head_dim - 1 #}
{%- set g      = "LR9" %}   {#- kv head #}
{%- set mp     = "LR10" %}  {#- mask row = s * tiles + tile #}
{%- set kp     = "LR11" %}  {#- K row = g * lk + s #}
{%- set tm1    = "LR12" %}  {#- tiles - 1 #}
{%- set mend   = "LR14" %}  {#- last mask row of this s #}
{%- set kend   = "LR15" %}  {#- last K row of this g; pass 1: last q row of this block #}

# -- pass 1: qs = scale * q, one row a word, in kv_heads blocks of q_rewind + 1 rows.
    SET {{ zero }} CR0 ; SET {{ qp }} CR0 ; SET {{ op }} CR0 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ zero }} ;;
    SUB {{ op }} {{ op }} CR1 ; SET {{ kend }} {{ cr.q_rewind }} ; SET {{ blk }} {{ cr.q_rewind }} ;;
    INC {{ blk }} 1 ; SET {{ g }} CR0 ;;
pre_row:
    ADD {{ qp }} {{ qp }} CR1 ; ADD {{ op }} {{ op }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ cr.scale }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.qs }} {{ op }} ;
    BLT.S {{ qp }} {{ kend }} pre_row ;;
    ADD {{ kend }} {{ kend }} {{ blk }} ; ADD {{ g }} {{ g }} CR1 ;
    BLT.S {{ g }} {{ KVM1 }} pre_row ;;

# -- pass 2 prologue: K row 0 -> R0, counters, then the masked or the plain nest.
    SET {{ kp }} CR0 ; SET {{ mslot }} CR0 ; SET {{ clast }} {{ CBND }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;;
    INC {{ mslot }} 128 ; INC {{ clast }} 2 ; SET {{ tm1 }} {{ TILES }} ;;
    SUB {{ tm1 }} {{ tm1 }} CR1 ; SET {{ kend }} {{ cr.lk }} ; SET {{ op }} CR0 ;;
    SUB {{ kend }} {{ kend }} CR1 ; SUB {{ op }} {{ op }} {{ cr.head_rows }} ; SET {{ mend }} {{ tm1 }} ;;
    SET {{ j }} CR0 ; SET {{ g }} CR0 ; SET {{ mp }} CR0 ;
    BZ {{ cr.masked }} plain_start ;;
    SUB {{ qp }} {{ zero }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ mslot }} ;;

# -- masked nest: head_dim + 1 words a row.
m_row:
    SUB {{ c }} {{ zero }} CR1 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ mslot }} CR1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
m_c:
    ADD {{ c }} {{ c }} CR1 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ c }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ c }} {{ CBND }} m_c ;;
    ADD {{ op }} {{ op }} {{ cr.head_rows }} ; ADD {{ j }} {{ j }} CR1 ;
    MULT.RC.VE {{ zero }} {{ clast }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ op }} ;
    BLT.S {{ j }} {{ GM1 }} m_row ;;
    SUB {{ qp }} {{ qp }} {{ cr.q_rewind }} ; SUB {{ op }} {{ op }} {{ cr.o_rewind }} ; SET {{ j }} CR0 ;;
    ADD {{ mp }} {{ mp }} CR1 ;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ mslot }} ;
    BLT.S {{ mp }} {{ mend }} m_row ;;
    ADD {{ kp }} {{ kp }} CR1 ; ADD {{ mend }} {{ mend }} {{ TILES }} ; SUB {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    BLT.S {{ kp }} {{ kend }} m_row ;;
    ADD {{ qp }} {{ qp }} {{ cr.q_rewind }} ; ADD {{ op }} {{ op }} {{ cr.o_rewind }} ; ADD {{ kend }} {{ kend }} {{ cr.lk }} ;;
    INC {{ qp }} 1 ; INC {{ op }} 1 ; SET {{ mp }} CR0 ;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ mslot }} ;;
    SUB {{ op }} {{ op }} {{ cr.head_rows }} ; SET {{ mend }} {{ tm1 }} ; ADD {{ g }} {{ g }} CR1 ;
    BLT.S {{ g }} {{ KVM1 }} m_row ;;
    HALT ;;

# -- plain nest (masked = false): head_dim words a row; Q row 0 is prefetched
# by the word before p_row (W_last for the next head, else the bookkeeping).
plain_start:
    SET {{ qp }} CR0 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;;
p_row:
    SET {{ c }} CR0 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ zero }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
p_c:
    ADD {{ c }} {{ c }} CR1 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ c }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ c }} {{ CBND }} p_c ;;
    ADD {{ op }} {{ op }} {{ cr.head_rows }} ; ADD {{ j }} {{ j }} CR1 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ clast }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ op }} ;
    BLT.S {{ j }} {{ GM1 }} p_row ;;
    SUB {{ qp }} {{ qp }} {{ cr.q_rewind }} ; SUB {{ op }} {{ op }} {{ cr.o_rewind }} ; SET {{ j }} CR0 ;;
    ADD {{ mp }} {{ mp }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    BLT.S {{ mp }} {{ mend }} p_row ;;
    ADD {{ kp }} {{ kp }} CR1 ; ADD {{ mend }} {{ mend }} {{ TILES }} ; SUB {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    BLE.S {{ kp }} {{ kend }} p_row ;;
    ADD {{ qp }} {{ qp }} {{ cr.q_rewind }} ; ADD {{ op }} {{ op }} {{ cr.o_rewind }} ; ADD {{ kend }} {{ kend }} {{ cr.lk }} ;;
    INC {{ qp }} 1 ; INC {{ op }} 1 ; SET {{ mp }} CR0 ;;
    SUB {{ op }} {{ op }} {{ cr.head_rows }} ; SET {{ mend }} {{ tm1 }} ; ADD {{ g }} {{ g }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    BLT.S {{ g }} {{ KVM1 }} p_row ;;
    HALT ;;
