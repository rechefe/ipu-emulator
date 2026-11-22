{#- ==========================================================================
    gqa_attn_v.asm -- GQA attention output: O[h, c, i] = SUM_s P[h, s, i] * V[h // group, c, s], key-major P -> channel-major O, FP32.

    SmolVLA / Llama grouped-query attention: query head h reads KV head
    g = h // group, group = heads / kv_heads. One binary for every shape:
    every count is a CR.

    Layout (rows; tiles = ceil(lq / 128) query tiles, ktiles = ceil(lk / 128)):
    - p  ["heads", "lk", "lq"] KEY-major probabilities, as softmax_columns
      emits them per head (gqa_scores' layout): row (h * lk + s) * tiles + t,
      queries in the lanes.
    - v  ["kv_heads * head_dim", "lk"] CHANNEL-major, as the V projection emits
      channel-major activations (the layout of q): row (g * head_dim + c) *
      ktiles + kt, keys in the lanes. (Not key-major: the scalar operand of a
      MAC must come from R0 by element index, so a V row has to hold many keys
      of ONE channel; a key-major V row would cost a V load per MAC on top of
      the P load -- 2 loads a MAC, half the MULT rate.)
    - o  ["heads * head_dim", "lq"] channel-major, the layout of q / what the
      o_proj reads: row (h * head_dim + c) * tiles + t.

    Mapping: lanes = queries. Per output row (h, c, t) R_ACC accumulates over
    the keys: R_CYCLIC slot 0 streams P row (h, s, t) (one load a MAC), R0
    holds V[g, c, 128 kt .. 128 kt + 127] (scalar by element index s - 128 kt),
    reloaded once per key tile. Loop nest g > j > t > c > kt > s.
    One output row = lk + ktiles + 1 words:
      B       zero seed R_ACC = R0 * 0.0 (ACC.ADD.FIRST)        + P row 0
      full    MULT P_s * V[s], ACC.ADD (127 + 1 keys a full tile) + P row s+1
      Tl      next V tile -> R0 (no MULT: the LOAD slot is taken every MAC word)
      last    the same MAC over the tail tile (lk - 128 (ktiles - 1) keys)
      E       ACTIVATE -> o row, next channel's V tile 0 -> R0, c loop branch
    The zero seed multiplies the V tile just loaded (finite: real data or zero
    padding), never garbage, and lets every key use the same ACC.ADD word.
    Per (h, t) 2 more words (rewind V, next tile), per head 3, per kv head 1.

    Cycles ~ heads * head_dim * tiles * (lk + ktiles + 1) + 2 * heads * tiles
    + 3 * heads + kv_heads + 5. Slot floor: MULT = lk MACs per output row;
    LOAD = lk P rows + ktiles V rows per output row (P cannot stay resident:
    lk rows), so the LOAD floor is lk + ktiles and the loop is one word above
    it (the zero-seed word's P load is real, its wasted twin is the last
    MAC's prefetch of key lk).
    Reads past a region: the last MAC of each row prefetches P key lk (the
    next head's key 0, past p for the last head: tiles rows); the last E
    loads V row kv_heads * head_dim * ktiles (one row).

    ABI: p CR2, v CR3, o CR4, CR5 = (tiles | tiles - 1), CR6 = (head_dim - 1 |
    group - 1), CR7 = (kv_heads - 1 | ktiles - 1), CR8 = (ktiles - 2 | tail - 2),
    v_rewind = head_dim * ktiles CR9, o_hstride = (head_dim - 1) * tiles + 1
    CR10, p_hstride = (lk - 1) * tiles CR11, CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS     = "CR15.L" %}
{%- set QF     = "CR15.H" %}
{%- set TILES  = cr.tq ~ ".L" %}    {#- query tiles: P / o row stride #}
{%- set TM1    = cr.tq ~ ".H" %}    {#- tiles - 1: t-loop bound #}
{%- set DM1    = cr.dg ~ ".L" %}    {#- head_dim - 1: c-loop bound #}
{%- set GM1    = cr.dg ~ ".H" %}    {#- group - 1: j-loop bound #}
{%- set KVM1   = cr.kk ~ ".L" %}    {#- kv_heads - 1: g-loop bound #}
{%- set KTM1   = cr.kk ~ ".H" %}    {#- ktiles - 1: 0 = no full tile #}
{%- set KTM2   = cr.kt ~ ".L" %}    {#- ktiles - 2: full-tile loop bound #}
{%- set TAILM2 = cr.kt ~ ".H" %}    {#- tail keys - 2: tail-tile loop bound #}
{%- set zero   = "LR0" %}   {#- const 0: R_CYCLIC slot 0, mask_shift, element 0 #}
{%- set si     = "LR1" %}   {#- key index within the tile = element of R0 #}
{%- set pp     = "LR2" %}   {#- P row #}
{%- set vp     = "LR3" %}   {#- V row of the tile in R0 #}
{%- set op     = "LR4" %}   {#- o row, pre-offset by -tiles #}
{%- set kt     = "LR5" %}   {#- full tiles done #}
{%- set c      = "LR6" %}   {#- channel #}
{%- set t      = "LR7" %}   {#- query tile #}
{%- set pt     = "LR8" %}   {#- P row of (h, key 0, t) #}
{%- set ot     = "LR9" %}   {#- o row of (h, 0, t), pre-offset by -tiles #}
{%- set j      = "LR10" %}  {#- head within the group #}
{%- set g      = "LR11" %}  {#- kv head #}
{%- set full   = "LR12" %}  {#- 126: full-tile loop bound #}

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

# Channel loop done: the next query tile of this head, else the next head.
    ADD {{ t }} {{ t }} CR1 ; ADD {{ pt }} {{ pt }} CR1 ; SUB {{ vp }} {{ vp }} {{ cr.v_rewind }} ;
    BLT.S {{ t }} {{ TM1 }} next_tile ;;
    ADD {{ pt }} {{ pt }} {{ cr.p_hstride }} ; ADD {{ ot }} {{ ot }} {{ cr.o_hstride }} ; SET {{ t }} CR0 ;;
    ADD {{ j }} {{ j }} CR1 ;
    BLT.S {{ j }} {{ GM1 }} next_head ;;
    ADD {{ vp }} {{ vp }} {{ cr.v_rewind }} ; SET {{ j }} CR0 ; ADD {{ g }} {{ g }} CR1 ;
    BLT.S {{ g }} {{ KVM1 }} next_head ;;
    HALT ;;

next_tile:
    ADD {{ ot }} {{ ot }} CR1 ; ADD {{ op }} {{ ot }} CR1 ; SET {{ c }} CR0 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    B row ;;
next_head:
    SET {{ op }} {{ ot }} ; SET {{ c }} CR0 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    B row ;;
