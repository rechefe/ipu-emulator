{#- ==========================================================================
    gqa_scores.asm -- masked GQA attention scores, key-major, heads packed in the lanes: S[h, s, i] = scale * SUM_c Q[h, c, i] * K[h // group, s, c] + M[s, i], FP32.

    SmolVLA / Llama grouped-query attention (15 query heads over 5 KV heads,
    head_dim 64, scale 1/8): query head h reads KV head g = h // group, group =
    heads / kv_heads. One binary for every shape: every count is a CR.

    Head packing. The heads of one KV group multiply the SAME K scalars, so
    hpr = min(group, 128 // lq) of them share one lane row at lane stride lq
    (pack_heads = 1, the default; hpr = 1 when lq > 64, group = 1 or
    pack_heads = 0). A group is cut into units = ceil(group / hpr) packed rows,
    the last one holding hlast = group - (units - 1) * hpr heads. Lane slot m
    (lanes m * lq .. m * lq + lq - 1) of unit u = g * units + k holds head
    h = g * group + k * hpr + m. Each output row then carries hpr heads for
    the cost of one: SmolVLA's expert (lq 50, group 3): 2 units a group
    instead of 3; lq <= 42: 1. With hpr = 1 a unit is a head and every table,
    word and cycle is the unpacked kernel's.

    Layout (all XMEM operands are rows; width = hpr * lq, tiles = ceil(width
    / 128) = 1 whenever hpr > 1):
    - q  ["heads * head_dim", "lq"] channel-major, what rope emits: row
      (h * head_dim + c) * tiles + t, queries in the lanes, zero padding.
    - k  ["kv_heads", "lk", "head_dim"] KEY-major: row g * lk + s holds key s's
      head_dim channels in its first lanes.
    - m  ["lk", "lq"] key-major additive mask, host-precomputed: 0 (attend) or
      -1e30 (masked; finite, so a fully masked query softmaxes to uniform, as
      torch's finfo.min fill does). Read only when `masked`.
    - s  ["blocks", "lk", "width"], blocks = kv_heads * units: row (u * lk + s)
      * tiles + t, lane slot m = head g * group + k * hpr + m. Per unit exactly
      softmax_columns' (width >= 65) / softmax_columns_packed's (width <= 64)
      (rows = lk, width) input. An empty slot of a last unit (and every lane
      >= width) holds 0 + M[s, i] / 0: finite.
    - qs (scratch) = scale * q packed: row (u * head_dim + c) * tiles + t, then
      (packed and masked) lk packed mask rows from row mbase = blocks *
      head_dim: slot m of row s = M[s, :]. Written by pass 1, about 1/lk of
      the work.

    Pass 1, hpr = 1: qs = scale * q, one row a word. hpr > 1: per unit, per
    channel c, its hk heads' rows (c of head m at row (u0 + m) * head_dim + c)
    stream through R_CYCLIC slot 128 and are shifted to lane m * lq by an
    R_CYCLIC offset read, rc_idx = 128 - m * lq: lanes below m * lq read slot
    0's top lanes, which hold q row 0's zero padding (lq * (m + 1) <= 128), the
    row's own padding fills the rest. One MULT a head row (scale, ACC.ADD
    seeded by .FIRST): hk words a packed row, the last one storing; the loads
    run one word ahead across channels (a unit costs head_dim * hk + 2-3
    words). The packed mask: the same nest over the m rows with a 1.0
    multiplier, hpr words a row.

    Pass 2 (both): lanes = (packed) queries. R_CYCLIC slot 0 streams one qs row
    per MULT, R0 holds K[g, s, :] (scalar by element index c), slot 128 the
    mask row (M[s, tile], or the packed mask row). Loop nest g > s > tile > u
    (the group's units) > c: K is loaded once per (g, s) and serves units *
    tiles output rows, the mask row once per (s, tile).
    One output row (masked) = head_dim + 1 words, every one a MULT:
      W_M     MULT M * 1.0, ACC.ADD.FIRST        (seed with the mask)  + Q row 0
      c loop  MULT Q_c * K[c], ACC.ADD           c = 0 .. head_dim-2   + Q row c+1
      W_last  MULT Q_last * K[last], ACC.ADD, ACTIVATE -> s row, u loop branch
    Unmasked the seed word goes: head_dim words a row.
    Per (s, tile) 2 words (rewind the q / out pointers, next mask row), per s
    1 (next K row; unmasked 2), per kv head 3.

    Cycles (pinned by test_gqa_scores.py, m = masked) = blocks * lk * tiles
    * (head_dim + m) + 2 * kv_heads * lk * tiles + (2 - m) * kv_heads * lk + 4
    * kv_heads + 10 + pass 1: unpacked heads * head_dim * tiles; packed
    heads * head_dim + 3 * blocks + 2 + 2 * kv_heads [hlast = 1] + m * (hpr *
    lk + 2) (the packed mask). Slot floor: MULT = head_dim MACs + 1 mask add per output row (no
    three-term multiply-add, so the mask costs its MULT); LOAD = head_dim Q
    rows per output row (64 rows: Q cannot stay resident) + K / mask rows
    amortised. The row loop is at the MULT floor; packing divides the output
    rows by hpr (heads -> blocks) at the same floor per row, so lane
    utilisation goes from lq / 128 to hk * lq / 128 per row. What stays idle:
    lanes >= width (128 - 100 at lq = 50) and the empty slots of a last unit
    (group 3, hpr 2: one slot in four).

    ABI: q CR2, k CR3, m CR4 (when masked), s CR5, qs CR6, scale CR7 (MULT
    constant), CR8 = (tiles | head_dim - 3), CR9 = (units - 1 | kv_heads - 1),
    CR10 = (rlim of a full unit | rlim of a last unit: 128 - (hk - 3) * lq, 0
    when hk = 1; 0 | 0 unpacked), head_rows = lk * tiles CR11, q_rewind =
    units * head_dim * tiles - 1 CR12, CR13 = (lk | lq when packed, else 0),
    masked CR14, CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS     = "CR15.L" %}
{%- set MASK   = cr.m if masked else cr.no_mask %}   {#- the same CR4 either way: one binary; only the masked nests read it #}
{%- set QF     = "CR15.H" %}
{%- set TILES  = cr.tq_cb ~ ".L" %}   {#- query tiles: Q / mask row stride #}
{%- set CBND   = cr.tq_cb ~ ".H" %}   {#- head_dim - 3: c-loop bound #}
{%- set GM1    = cr.gk ~ ".L" %}      {#- units - 1: u-loop bound #}
{%- set KVM1   = cr.gk ~ ".H" %}      {#- kv_heads - 1: g-loop bound #}
{%- set RLIMP  = cr.lims ~ ".L" %}    {#- pass 1 mid-loop limit, a full unit; 0 = unpacked #}
{%- set RLIML  = cr.lims ~ ".H" %}    {#- pass 1 mid-loop limit, a last unit; 0 = one head #}
{%- set LK     = cr.lk_lq ~ ".L" %}   {#- keys #}
{%- set LQ     = cr.lk_lq ~ ".H" %}   {#- lane slot stride; 0 = unpacked #}
{%- set zero   = "LR0" %}   {#- const 0: R_CYCLIC slot 0, mask_shift, element 0 #}
{%- set mslot  = "LR1" %}   {#- 128: the R_CYCLIC slot of the mask row / pass 1 stream #}
{%- set c      = "LR2" %}   {#- channel index into R0 (= K[g, s, c]); pass 1 packed: head_dim #}
{%- set qp     = "LR3" %}   {#- qs row (pass 2) / q or m row (pass 1) #}
{%- set op     = "LR4" %}   {#- output row (pre-offset by -head_rows) / qs row (pass 1) #}
{%- set j      = "LR5" %}   {#- unit within the group; pass 1 packed: rc_idx #}
{%- set blk    = "LR6" %}   {#- pass 1: rows per kv group / rlim; pass 2: op at (s, tile) start #}
{%- set oun    = "LR7" %}   {#- pass 2: op after the u loop; pass 1 packed: last qs row of the unit #}
{%- set clast  = "LR8" %}   {#- head_dim - 1; pass 1 packed: qoff = unit row - qs row + 1 #}
{%- set g      = "LR9" %}   {#- kv head; pass 1 packed: next unit's first q row #}
{%- set mp     = "LR10" %}  {#- mask row = mbase + s * tiles + tile; pass 1 packed: unit k #}
{%- set kp     = "LR11" %}  {#- K row = g * lk + s; pass 1 packed: kv head #}
{%- set tm1    = "LR12" %}  {#- tiles - 1; pass 1 packed: last qs row - 1 (one-head unit) #}
{%- set mbase  = "LR13" %}  {#- first mask row of the mask's table (0, or the packed mask in qs) #}
{%- set mend   = "LR14" %}  {#- last mask row of this s #}
{%- set kend   = "LR15" %}  {#- last K row of this g; pass 1: last q row of this block #}
{#- pass 1 packed names (the pass 2 registers, reused) #}
{%- set step = c %}{%- set qo = op %}{%- set rcx = j %}{%- set rlim = blk %}{%- set oend = oun %}
{%- set qoff = clast %}{%- set pbn = g %}{%- set uk = mp %}{%- set ug = kp %}{%- set oend1 = tm1 %}
{%- set osv = blk %}

{#- Pass 1 packed: one packed row per channel of a unit, hk words (see the header). -#}
{%- macro pack_rows(name, src, mul, stride) %}
{{ name }}_first:
    ADD {{ qp }} {{ qp }} {{ stride }} ; SET {{ rcx }} {{ mslot }} ; ADD {{ qo }} {{ qo }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ src }} {{ mslot }} ;
    MULT.RC.VE {{ mslot }} {{ mul }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BLT.S {{ mslot }} {{ rlim }} {{ name }}_last ;;
{{ name }}_mid:
    ADD {{ qp }} {{ qp }} {{ stride }} ; SUB {{ rcx }} {{ rcx }} {{ LQ }} ;
    LD.MULT.CYCLIC {{ qp }} {{ src }} {{ mslot }} ;
    MULT.RC.VE {{ rcx }} {{ mul }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ rlim }} {{ rcx }} {{ name }}_mid ;;
{{ name }}_last:
    SUB {{ rcx }} {{ rcx }} {{ LQ }} ; ADD {{ qp }} {{ qo }} {{ qoff }} ; ADD {{ pbn }} {{ qp }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ src }} {{ mslot }} ;
    MULT.RC.VE {{ rcx }} {{ mul }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.qs }} {{ qo }} ;
    BLT.S {{ qo }} {{ oend }} {{ name }}_first ;;
{%- endmacro %}

{#- Pass 2 masked nest, the mask rows read through `mcr` from row mbase. -#}
{%- macro masked_nest(name, mcr) %}
{{ name }}_row:
    SUB {{ c }} {{ zero }} CR1 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ mslot }} CR1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
{{ name }}_c:
    ADD {{ c }} {{ c }} CR1 ; ADD {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ c }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ c }} {{ CBND }} {{ name }}_c ;;
    ADD {{ op }} {{ op }} {{ cr.head_rows }} ; ADD {{ j }} {{ j }} CR1 ;
    MULT.RC.VE {{ zero }} {{ clast }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ op }} ;
    BLT.S {{ j }} {{ GM1 }} {{ name }}_row ;;
    SUB {{ qp }} {{ qp }} {{ cr.q_rewind }} ; ADD {{ op }} {{ osv }} CR1 ; SET {{ oun }} {{ op }} ;;
    ADD {{ mp }} {{ mp }} CR1 ; SET {{ osv }} {{ op }} ; SET {{ j }} CR0 ;
    LD.MULT.CYCLIC {{ mp }} {{ mcr }} {{ mslot }} ;
    BLT.S {{ mp }} {{ mend }} {{ name }}_row ;;
    ADD {{ kp }} {{ kp }} CR1 ; ADD {{ mend }} {{ mend }} {{ TILES }} ; SUB {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    BLT.S {{ kp }} {{ kend }} {{ name }}_row ;;
    ADD {{ qp }} {{ qp }} {{ cr.q_rewind }} ; ADD {{ op }} {{ oun }} CR1 ; ADD {{ kend }} {{ kend }} {{ LK }} ;;
    INC {{ qp }} 1 ; SUB {{ op }} {{ op }} {{ cr.head_rows }} ; SET {{ mp }} {{ mbase }} ;
    LD.MULT.CYCLIC {{ mp }} {{ mcr }} {{ mslot }} ;;
    SET {{ osv }} {{ op }} ; ADD {{ mend }} {{ tm1 }} {{ mbase }} ; ADD {{ g }} {{ g }} CR1 ;
    BLT.S {{ g }} {{ KVM1 }} {{ name }}_row ;;
    HALT ;;
{%- endmacro %}

# -- pass 1: qs = scale * q, one row a word, in kv_heads blocks of q_rewind + 1 rows
# (packed: branch to pk1 with slot 0 = q row 0, the shift source's zero padding).
    SET {{ zero }} CR0 ; SET {{ qp }} CR0 ; SET {{ op }} CR0 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ zero }} ;
    BNZ {{ LQ }} pk1 ;;
    SUB {{ op }} {{ op }} CR1 ; SET {{ kend }} {{ cr.q_rewind }} ; SET {{ blk }} {{ cr.q_rewind }} ;;
    INC {{ blk }} 1 ; SET {{ g }} CR0 ; SET {{ mbase }} CR0 ;;
pre_row:
    ADD {{ qp }} {{ qp }} CR1 ; ADD {{ op }} {{ op }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ cr.scale }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.qs }} {{ op }} ;
    BLT.S {{ qp }} {{ kend }} pre_row ;;
    ADD {{ kend }} {{ kend }} {{ blk }} ; ADD {{ g }} {{ g }} CR1 ;
    BLT.S {{ g }} {{ KVM1 }} pre_row ;;

# -- pass 2 prologue: K row 0 -> R0, counters, then the masked (unpacked or packed) or the plain nest.
pass2:
    SET {{ kp }} CR0 ; SET {{ mslot }} CR0 ; SET {{ clast }} {{ CBND }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;;
    INC {{ mslot }} 128 ; INC {{ clast }} 2 ; SET {{ tm1 }} {{ TILES }} ;;
    SUB {{ tm1 }} {{ tm1 }} CR1 ; SET {{ kend }} {{ LK }} ; SUB {{ op }} {{ zero }} {{ cr.head_rows }} ;;
    SUB {{ kend }} {{ kend }} CR1 ; SUB {{ osv }} {{ zero }} {{ cr.head_rows }} ; ADD {{ mend }} {{ tm1 }} {{ mbase }} ;
    BNZ {{ LQ }} pk_pass2 ;;
    SET {{ j }} CR0 ; SET {{ g }} CR0 ; SET {{ mp }} {{ mbase }} ;
    BZ {{ cr.masked }} plain_start ;;
    SUB {{ qp }} {{ zero }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ mp }} {{ MASK }} {{ mslot }} ;;
{{ masked_nest("m", MASK) }}

# -- plain nest (masked = false): head_dim words a row; Q row 0 is prefetched
# by the word before p_row (W_last for the next unit, else the bookkeeping).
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
    SUB {{ qp }} {{ qp }} {{ cr.q_rewind }} ; ADD {{ op }} {{ osv }} CR1 ; SET {{ oun }} {{ op }} ;;
    ADD {{ mp }} {{ mp }} CR1 ; SET {{ osv }} {{ op }} ; SET {{ j }} CR0 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    BLT.S {{ mp }} {{ mend }} p_row ;;
    ADD {{ kp }} {{ kp }} CR1 ; ADD {{ mend }} {{ mend }} {{ TILES }} ; SUB {{ qp }} {{ qp }} {{ TILES }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    BLE.S {{ kp }} {{ kend }} p_row ;;
    ADD {{ qp }} {{ qp }} {{ cr.q_rewind }} ; ADD {{ op }} {{ oun }} CR1 ; ADD {{ kend }} {{ kend }} {{ LK }} ;;
    INC {{ qp }} 1 ; SUB {{ op }} {{ op }} {{ cr.head_rows }} ; SET {{ mp }} {{ mbase }} ;;
    SET {{ osv }} {{ op }} ; ADD {{ mend }} {{ tm1 }} {{ mbase }} ; ADD {{ g }} {{ g }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.qs }} {{ zero }} ;
    BLT.S {{ g }} {{ KVM1 }} p_row ;;
    HALT ;;

# -- pass 1 packed: per unit (u0 = its first q row, qo the last qs row
# written), per channel one packed row; the unit's hk is hpr, or hlast for a
# group's last unit (rlim = 0: one head, q_one).
pk1:
    SET {{ mslot }} CR0 ; SET {{ qo }} CR0 ; SET {{ step }} {{ CBND }} ;;
    INC {{ mslot }} 128 ; SUB {{ qo }} {{ qo }} CR1 ; INC {{ step }} 3 ;;
    SET {{ uk }} CR0 ; SET {{ ug }} CR0 ; SET {{ pbn }} CR0 ;;
pk_unit:
    SET {{ qp }} {{ pbn }} ; SUB {{ qoff }} {{ pbn }} {{ qo }} ; ADD {{ oend }} {{ qo }} {{ step }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ mslot }} ;
    BLT.S {{ uk }} {{ GM1 }} pk_full ;;
    SET {{ rlim }} {{ RLIML }} ; SUB {{ oend1 }} {{ oend }} CR1 ;
    BNZ {{ RLIML }} q_first ;;
    B q_one ;;
pk_full:
    SET {{ rlim }} {{ RLIMP }} ;;
{{ pack_rows("q", cr.q, cr.scale, step) }}
pk_next:
    ADD {{ uk }} {{ uk }} CR1 ;
    BLT.S {{ uk }} {{ GM1 }} pk_unit ;;
    SET {{ uk }} CR0 ; ADD {{ ug }} {{ ug }} CR1 ;
    BLT.S {{ ug }} {{ KVM1 }} pk_unit ;;
# the packed mask (masked): lk rows of hpr slots each, from qs row mbase.
    ADD {{ mbase }} {{ qo }} CR1 ; SET {{ rlim }} {{ RLIMP }} ;
    BZ {{ cr.masked }} pass2 ;;
    SET {{ qp }} CR0 ; SUB {{ qoff }} {{ zero }} {{ qo }} ; ADD {{ oend }} {{ qo }} {{ cr.head_rows }} ;
    LD.MULT.CYCLIC {{ qp }} {{ MASK }} {{ mslot }} ;;
{{ pack_rows("pm", MASK, "CR1", zero) }}
    B pass2 ;;
q_one:
    ADD {{ qp }} {{ qp }} CR1 ; ADD {{ qo }} {{ qo }} CR1 ; ADD {{ pbn }} {{ qp }} CR1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ mslot }} ;
    MULT.RC.VE {{ mslot }} {{ cr.scale }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.qs }} {{ qo }} ;
    BLT.S {{ qo }} {{ oend1 }} q_one ;;
    B pk_next ;;

# -- pass 2, packed and masked: the mask rows are qs rows mbase + s.
pk_pass2:
    SET {{ j }} CR0 ; SET {{ g }} CR0 ; SET {{ mp }} {{ mbase }} ;
    BZ {{ cr.masked }} plain_start ;;
    SUB {{ qp }} {{ zero }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ mp }} {{ cr.qs }} {{ mslot }} ;;
{{ masked_nest("pm2", cr.qs) }}
