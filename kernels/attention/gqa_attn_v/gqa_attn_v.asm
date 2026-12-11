{#- ==========================================================================
    gqa_attn_v.asm -- GQA attention output: O[h, c, i] = SUM_s P[h, s, i] * V[h // group, c, s], key-major packed P -> channel-major O, FP32.

    SmolVLA / Llama grouped-query attention: query head h reads KV head
    g = h // group, group = heads / kv_heads. One binary for every shape and
    both packings: every count is a CR.

    Head packing (gqa_scores' layout): hpr = min(group, 128 // lq) heads of a
    group share one lane row at lane stride lq (pack_heads = 1, lq <= 64;
    otherwise hpr = 1). A group is units = ceil(group / hpr) packed rows (the
    last holding hlast = group - (units - 1) * hpr heads): lane slot m of unit
    u = g * units + k is head g * group + k * hpr + m. Every head of a unit
    reads the same V, so one MAC serves hpr heads.

    Layout (rows; width = hpr * lq, tiles = ceil(width / 128) = 1 whenever
    hpr > 1, ktiles = ceil(lk / 128)):
    - p  ["blocks", "lk", "width"] KEY-major probabilities, blocks = kv_heads *
      units, as softmax_columns(_packed) emits them per block (gqa_scores'
      layout): row (u * lk + s) * tiles + t. An empty slot (and every lane >=
      width) need only be finite: it is never unpacked.
    - v  ["kv_heads * head_dim", "lk"] CHANNEL-major, as the V projection emits
      channel-major activations (the layout of q): row (g * head_dim + c) *
      ktiles + kt, keys in the lanes. (Not key-major: the scalar operand of a
      MAC must come from R0 by element index, so a V row has to hold many keys
      of ONE channel.)
    - o  ["heads * head_dim", "lq"] channel-major, the layout of q / what the
      o_proj reads: row (h * head_dim + c) * tiles + t, ZERO padding lanes.

    Main loop (lanes = packed queries). Per output row (u, c, t) R_ACC
    accumulates over the keys: R_CYCLIC slot 0 streams P row (u, s, t) (one
    load a MAC), R0 holds V[g, c, 128 kt .. 128 kt + 127] (scalar by element
    index s - 128 kt), reloaded once per key tile. Loop nest g > k > t > c >
    kt > s. One output row = lk + ktiles + 1 words:
      B       zero seed R_ACC = R0 * 0.0 (ACC.ADD.FIRST)        + P row 0
      full    MULT P_s * V[s], ACC.ADD (127 + 1 keys a full tile) + P row s+1
      Tl      next V tile -> R0 (no MULT: the LOAD slot is taken every MAC word)
      last    the same MAC over the tail tile (lk - 128 (ktiles - 1) keys)
      E       ACTIVATE -> o row, next channel's V tile 0 -> R0, c loop branch
    Per (u, t) 2 more words (rewind V and the next tile, or the next unit), per
    kv head 1. Unpacked, E's row is the o row itself (ds(128): P's zero
    padding lanes give O's). Packed, E stores the packed row (u, c) to o row
    u * head_dim + c (all lanes), and an unpack pass then writes every o row
    h * head_dim + c from it IN PLACE: R_CYCLIC slot 0 <- packed row, one
    MULT.RC.VE at rc_idx = m * lq (shift slot m down to lane 0) times 1.0,
    ACTIVATE with ds(lq) (lanes >= lq stored 0: O's zero padding), one word an
    o row. It walks the heads and channels DOWNWARD: a packed row u * head_dim
    + c is read only by heads h >= u, whose rows h * head_dim + c' are written
    after every row below them is read, so no packed row is overwritten
    before its last read (slot 128 holds a packed row too, so the shifted read
    past lane 128 - m * lq stays finite; those lanes are stored as 0).

    Cycles (pinned by test_gqa_attn_v.py) = blocks * head_dim * tiles * (lk +
    ktiles + 1) + 2 * blocks * tiles + blocks + kv_heads + 5 [+ heads *
    (head_dim + 2) + kv_heads + 4 to unpack]. Slot floor: MULT
    = lk MACs per output row; LOAD = lk P rows + ktiles V rows per output row
    (P cannot stay resident: lk rows), so the LOAD floor is lk + ktiles and the
    loop is one word above it. Packing divides the output rows by hpr (heads
    -> blocks) at the same floor per row; the unpack costs ~ 1 / lk of it.
    Lanes left idle: >= width (28 of 128 at lq = 50) and empty slots of a
    group's last unit.
    Reads past a region: the last MAC of each row prefetches P key lk (the
    next unit's key 0, past p for the last unit: tiles rows); the last E
    loads V row kv_heads * head_dim * ktiles (one row).

    ABI: p CR2, v CR3, o CR4, CR5 = (tiles | tiles - 1), CR6 = (head_dim - 1 |
    units - 1), CR7 = (kv_heads - 1 | ktiles - 1), CR8 = (ktiles - 2 | tail - 2),
    v_rewind = head_dim * ktiles CR9, o_hstride = (head_dim - 1) * tiles + 1
    CR10, p_hstride = (lk - 1) * tiles CR11, CR12 = (ds(lq) | lq when packed,
    else 0), CR13 = ((hpr - 1) * lq | (hlast - 1) * lq), o_rows = heads *
    head_dim CR14, CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS     = "CR15.L" %}
{%- set QF     = "CR15.H" %}
{%- set TILES  = cr.tq ~ ".L" %}    {#- query tiles: P / o row stride #}
{%- set TM1    = cr.tq ~ ".H" %}    {#- tiles - 1: t-loop bound #}
{%- set DM1    = cr.dg ~ ".L" %}    {#- head_dim - 1: c-loop bound #}
{%- set GM1    = cr.dg ~ ".H" %}    {#- units - 1: k-loop bound #}
{%- set KVM1   = cr.kk ~ ".L" %}    {#- kv_heads - 1: g-loop bound #}
{%- set KTM1   = cr.kk ~ ".H" %}    {#- ktiles - 1: 0 = no full key tile #}
{%- set KTM2   = cr.kt ~ ".L" %}    {#- ktiles - 2: full-tile loop bound #}
{%- set TAILM2 = cr.kt ~ ".H" %}    {#- tail keys - 2: tail-tile loop bound #}
{%- set DSLQ   = cr.unpack ~ ".L" %}  {#- ds(lq): the unpacked o row's lanes #}
{%- set LQ     = cr.unpack ~ ".H" %}  {#- lane slot stride; 0 = unpacked #}
{%- set RP     = cr.slots ~ ".L" %}   {#- rc_idx of a full unit's top slot #}
{%- set RL     = cr.slots ~ ".H" %}   {#- rc_idx of a last unit's top slot #}
{%- set zero   = "LR0" %}   {#- const 0: R_CYCLIC slot 0, mask_shift, element 0 #}
{%- set si     = "LR1" %}   {#- key index within the tile = element of R0 #}
{%- set pp     = "LR2" %}   {#- P row; unpack: packed row #}
{%- set vp     = "LR3" %}   {#- V row of the tile in R0 #}
{%- set op     = "LR4" %}   {#- o row, pre-offset by -tiles; unpack: by +1, walking down #}
{%- set kt     = "LR5" %}   {#- full tiles done; unpack: rc_idx = m * lq #}
{%- set c      = "LR6" %}   {#- channel; unpack: head_dim #}
{%- set t      = "LR7" %}   {#- query tile; unpack: head_dim - 2 #}
{%- set pt     = "LR8" %}   {#- P row of (u, key 0, t); unpack: the unit's top packed row #}
{%- set ot     = "LR9" %}   {#- o row of (u, 0, t), pre-offset by -tiles; unpack: the unit's packed row 1 #}
{%- set j      = "LR10" %}  {#- unit within the group (unpack: counting down) #}
{%- set g      = "LR11" %}  {#- kv head (unpack: counting down) #}
{%- set full   = "LR12" %}  {#- 126: full-tile loop bound; unpack: 128 #}
{%- set rcx = kt %}{%- set dd = c %}{%- set dm2 = t %}{%- set ptop = pt %}{%- set pbot = ot %}

    SET {{ zero }} CR0 ; SET {{ vp }} CR0 ; SET {{ full }} CR0 ;;
    INC {{ full }} 126 ; SET {{ pt }} CR0 ; SET {{ ot }} CR0 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;;
    SUB {{ ot }} {{ ot }} {{ TILES }} ; SET {{ c }} CR0 ; SET {{ t }} CR0 ;;
    SET {{ op }} {{ ot }} ; SET {{ j }} CR0 ; SET {{ g }} CR0 ;;

row:
    SET {{ pp }} {{ pt }} ; SUB {{ si }} {{ zero }} CR1 ; SET {{ kt }} CR0 ;
    LD.MULT.CYCLIC {{ pp }} {{ cr.p }} {{ zero }} ;
    MULT.VE {{ zero }} CR0 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BEQ {{ KTM1 }} CR0 tail ;;
full_tile:
    ADD {{ si }} {{ si }} CR1 ; ADD {{ pp }} {{ pp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ pp }} {{ cr.p }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ si }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ si }} {{ full }} full_tile ;;
    ADD {{ vp }} {{ vp }} CR1 ; SUB {{ si }} {{ zero }} CR1 ; ADD {{ kt }} {{ kt }} CR1 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    BLT.S {{ kt }} {{ KTM2 }} full_tile ;;
tail:
    ADD {{ si }} {{ si }} CR1 ; ADD {{ pp }} {{ pp }} {{ TILES }} ;
    LD.MULT.CYCLIC {{ pp }} {{ cr.p }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ si }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ si }} {{ TAILM2 }} tail ;;
    ADD {{ op }} {{ op }} {{ TILES }} ; ADD {{ vp }} {{ vp }} CR1 ; ADD {{ c }} {{ c }} CR1 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ op }} ;
    BLT.S {{ c }} {{ DM1 }} row ;;

# Channel loop done: the next query tile of this unit, else the next unit.
    ADD {{ t }} {{ t }} CR1 ; ADD {{ pt }} {{ pt }} CR1 ; SUB {{ vp }} {{ vp }} {{ cr.v_rewind }} ;
    BLT.S {{ t }} {{ TM1 }} next_tile ;;
    ADD {{ pt }} {{ pt }} {{ cr.p_hstride }} ; ADD {{ ot }} {{ ot }} {{ cr.o_hstride }} ; ADD {{ j }} {{ j }} CR1 ;
    BLT.S {{ j }} {{ GM1 }} next_unit ;;
    ADD {{ vp }} {{ vp }} {{ cr.v_rewind }} ; SET {{ j }} CR0 ; ADD {{ g }} {{ g }} CR1 ;
    BLT.S {{ g }} {{ KVM1 }} next_unit ;;
    SET {{ ptop }} {{ op }} ; SET {{ dd }} {{ DM1 }} ; SET {{ dm2 }} {{ DM1 }} ;
    BNZ {{ LQ }} unpack ;;
    HALT ;;

next_tile:
    ADD {{ ot }} {{ ot }} CR1 ; ADD {{ op }} {{ ot }} CR1 ; SET {{ c }} CR0 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    B row ;;
next_unit:
    SET {{ op }} {{ ot }} ; SET {{ c }} CR0 ; SET {{ t }} CR0 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    B row ;;

# -- unpack (packed only): o rows hold the packed rows u * head_dim + c, the
# last one at ptop. Heads walk down from heads - 1: units from the last, in a
# unit the slots from the top (rc_idx = (hk - 1) * lq) to 0.
unpack:
    SET {{ op }} {{ cr.o_rows }} ; INC {{ dd }} 1 ; DEC {{ dm2 }} 1 ;;
    SET {{ j }} {{ GM1 }} ; SET {{ g }} {{ KVM1 }} ; SET {{ rcx }} {{ RL }} ;;
    SET {{ full }} CR0 ;;
    INC {{ full }} 128 ;
    LD.MULT.CYCLIC {{ ptop }} {{ cr.o }} {{ full }} ;;
u_head:
    SET {{ pp }} {{ ptop }} ; SUB {{ pbot }} {{ ptop }} {{ dm2 }} ;
    LD.MULT.CYCLIC {{ pp }} {{ cr.o }} {{ zero }} ;
    BZ {{ DM1 }} u_last ;;
u_row:
    SUB {{ pp }} {{ pp }} CR1 ; SUB {{ op }} {{ op }} CR1 ;
    LD.MULT.CYCLIC {{ pp }} {{ cr.o }} {{ zero }} ;
    MULT.RC.VE {{ rcx }} CR1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DSLQ }} {{ cr.o }} {{ op }} ;
    BLT.S {{ pbot }} {{ pp }} u_row ;;
u_last:
    SUB {{ op }} {{ op }} CR1 ;
    MULT.RC.VE {{ rcx }} CR1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DSLQ }} {{ cr.o }} {{ op }} ;
    BNZ {{ rcx }} u_slot ;;
    SUB {{ ptop }} {{ ptop }} {{ dd }} ; SET {{ rcx }} {{ RP }} ; SUB {{ j }} {{ j }} CR1 ;
    BLT.S CR0 {{ j }} u_head ;;
    SET {{ j }} {{ GM1 }} ; SET {{ rcx }} {{ RL }} ; SUB {{ g }} {{ g }} CR1 ;
    BLT.S CR0 {{ g }} u_head ;;
    HALT ;;
u_slot:
    SUB {{ rcx }} {{ rcx }} {{ LQ }} ;
    B u_head ;;
