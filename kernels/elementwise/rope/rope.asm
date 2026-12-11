{#- ==========================================================================
    rope.asm -- y = half-split RoPE of channel-major x with host-supplied cos/sin, FP32.

    Per head h, pair index i < D/2 (D = head_dim) and token t:
        y[h, i,       t] = x[h, i, t] * cos[i, t] - x[h, i + D/2, t] * sin[i, t]
        y[h, i + D/2, t] = x[h, i + D/2, t] * cos[i, t] + x[h, i, t] * sin[i, t]
    (SmolVLA / Gemma / openpi apply_rope, NOT interleaved.)

    Host contract
    - cos, sin: [D/2, tokens], already gathered for THIS call's position ids:
      cos[i, t] = cos(pos[t] * theta^(-2i/D)), sin likewise (theta 10000 in the
      models; the kernel never sees theta or the positions, so any position ids
      work: self-attention 241.., cross-attention 0.., arbitrary). sin is the
      plain sin, not pre-negated (the subtraction costs nothing: ACC.SUB.FIRST).
    - x, y: [heads * D, tokens], channel-major as layernorm and
      l2_normalize_channels: row = (h * D + d) * tiles + tile, tokens in the
      lanes, tiles = ceil(tokens / 128), zero padding past tokens (padding
      lanes give 0 * cos - 0 * sin = 0). cos/sin: row = i * tiles + tile.

    Layout trick: rotate_half is a ROW pairing. With j = i * tiles + tile
    (0 <= j < J, J = half_rows = D/2 * tiles), x1 of (h, j) is row
    h * head_stride + j and its partner x2 is J rows on. The loop runs j
    outer (cos_j/sin_j loaded ONCE, shared by all heads and both halves) and
    heads inner (step head_stride = D * tiles).

    Registers
    - R0 = x1 row, R1 = x2 row (reloaded in place every head).
    - R_CYCLIC holds two (cos, sin) pairs: slots (0, 128) and (256, 384). The
      current pair feeds the MULTs, the other is filled with cos_{j+1}/sin_{j+1}
      during the last head of step j and the two swap.

    One head = 4 words, every word a MULT (VV: R_CYCLIC slot x R0/R1):
      W1  x2 * sin  ACC.SUB.FIRST                       (acc = -x2 sin)
      W2  x1 * cos  ACC.ADD   ACTIVATE -> y row of x1   (y1)
      W3  x1 * sin  ACC.ADD.FIRST    LD.MULT R0 <- next x1 (R0 last read here)
      W4  x2 * cos  ACC.ADD   ACTIVATE -> y row of x2   LD.MULT R1 <- next x2
    MULT reads R0/R1 at cycle start, so each in-place reload sits in the word
    of that register's last read. In the LAST head of a step (block `last`)
    the free LOAD slots of W1/W2 fetch cos_{j+1}/sin_{j+1} into the other
    pair, the x pointers take `wrap` instead of `head_stride`, and W4 swaps the
    pairs. W4 reads cos through c_old (a copy refreshed in every W1), so the
    swap in W4 cannot reach W4's own MULT (MULT sees forwarded LRs).

    Control: `regular` covers heads 0..heads-2 of a step (BLT.S on h vs
    heads - 1, CR7), then falls into `last`, which branches back to `regular`.
    With heads == 1 there is no regular head: the prologue jumps to
    `last_self`, the same block looping on itself (one macro, two targets).
    The exit test sits in W2 of the last block (BGE.S on the step counter);
    `tail` is that block's W3/W4 without the prefetches, then HALT.

    Cycles = 4 * heads * J + 5 (4 prologue words + HALT), output rows
    2 * heads * J: 2 cycles per output row plus 5.
    Slot floor: each output element is a sum of two products and there is no
    multiply-add, so 2 MULTs per output row: MULT floor = 2 cycles/row, which
    the loop meets (every loop word issues a MULT). LOAD: 1 x row per output
    row + 2 rows of cos/sin per (2 * heads) output rows; AAQ: 1 store per
    row - both below 1/word.
    Reads past a region: the last step's W1/W2 fetch cos/sin row J (never
    used): overhead_rows = 1 on both.

    ABI: x CR2, y CR3, cos CR4, sin CR5, heads CR6, heads - 1 CR7,
    J = half_rows CR8, head_stride CR9, wrap CR10 (1 - (heads-1) * head_stride),
    slot = 128 CR11, qf CR14, CR15.L = default DS (all 128 lanes).
    One binary for every shape: nothing in this file depends on a shape param.
========================================================================== -#}
{%- set zero   = "LR0" %}   {#- const 0: mask_shift #}
{%- set cs     = "LR1" %}   {#- cos/sin row = step j #}
{%- set c_cur  = "LR2" %}   {#- R_CYCLIC slot of cos_j #}
{%- set s_cur  = "LR3" %}   {#- R_CYCLIC slot of sin_j #}
{%- set c_nxt  = "LR4" %}   {#- slot that receives cos_j+1 #}
{%- set s_nxt  = "LR5" %}   {#- slot that receives sin_j+1 #}
{%- set c_old  = "LR6" %}   {#- copy of c_cur, read by W4 #}
{%- set ld_a   = "LR7" %}   {#- x1 row of the current head: load + y1 store #}
{%- set ld_b   = "LR8" %}   {#- x2 row = ld_a + J #}
{%- set yb     = "LR9" %}   {#- y2 store row (ld_b before its advance) #}
{%- set h      = "LR10" %}  {#- regular heads done in this step #}
{%- set DS     = "CR15.L" %}
{%- set QF     = cr.qf ~ ".L" %}

{%- macro last_head(label, next) %}
{{ label }}:
    ADD {{ cs }} {{ cs }} CR1 ; SET {{ c_old }} {{ c_cur }} ; ADD {{ s_nxt }} {{ c_nxt }} {{ cr.slot }} ;
    LD.MULT.CYCLIC {{ cs }} {{ cr.cos }} {{ c_nxt }} ;
    MULT.RC.VV {{ s_cur }} R1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.SUB.FIRST ;;
    SET {{ h }} CR0 ;
    LD.MULT.CYCLIC {{ cs }} {{ cr.sin }} {{ s_nxt }} ;
    MULT.RC.VV {{ c_cur }} R0 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ ld_a }} ;
    BGE.S {{ cs }} {{ cr.half_rows }} tail ;;
    ADD {{ ld_a }} {{ ld_a }} {{ cr.wrap }} ; ADD {{ ld_b }} {{ ld_b }} {{ cr.wrap }} ; SET {{ yb }} {{ ld_b }} ;
    LD.MULT R0 {{ ld_a }} {{ cr.x }} ;
    MULT.RC.VV {{ s_cur }} R0 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SET {{ c_cur }} {{ c_nxt }} ; SET {{ c_nxt }} {{ c_cur }} ; ADD {{ s_cur }} {{ c_nxt }} {{ cr.slot }} ;
    LD.MULT R1 {{ ld_b }} {{ cr.x }} ;
    MULT.RC.VV {{ c_old }} R1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ yb }} ;
    B {{ next }} ;;
{%- endmacro %}

# Prologue: cos_0 -> slot 0, sin_0 -> slot 128, x1/x2 of (head 0, step 0) -> R0/R1.
    SET {{ zero }} CR0 ; SET {{ cs }} CR0 ; SET {{ c_cur }} CR0 ;
    LD.MULT.CYCLIC {{ cs }} {{ cr.cos }} {{ c_cur }} ;;
    SET {{ s_cur }} {{ cr.slot }} ; SET {{ ld_a }} CR0 ; SET {{ h }} CR0 ;
    LD.MULT.CYCLIC {{ cs }} {{ cr.sin }} {{ s_cur }} ;;
    SET {{ ld_b }} {{ cr.half_rows }} ; ADD {{ c_nxt }} {{ s_cur }} {{ s_cur }} ; SET {{ c_old }} CR0 ;
    LD.MULT R0 {{ ld_a }} {{ cr.x }} ;;
    LD.MULT R1 {{ ld_b }} {{ cr.x }} ;
    BEQ {{ cr.heads }} CR1 last_self ;;

# Heads 0 .. heads-2 of step j: cos/sin stay, x pointers step one head.
regular:
    SET {{ c_old }} {{ c_cur }} ; INC {{ h }} 1 ;
    MULT.RC.VV {{ s_cur }} R1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.SUB.FIRST ;;
    MULT.RC.VV {{ c_cur }} R0 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ ld_a }} ;;
    ADD {{ ld_a }} {{ ld_a }} {{ cr.head_stride }} ; ADD {{ ld_b }} {{ ld_b }} {{ cr.head_stride }} ; SET {{ yb }} {{ ld_b }} ;
    LD.MULT R0 {{ ld_a }} {{ cr.x }} ;
    MULT.RC.VV {{ s_cur }} R0 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    LD.MULT R1 {{ ld_b }} {{ cr.x }} ;
    MULT.RC.VV {{ c_old }} R1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ yb }} ;
    BLT.S {{ h }} {{ cr.heads_m1 }} regular ;;

# The last head of step j (falls in from `regular`); heads == 1 uses `last_self`.
{{ last_head("last", "regular") }}
{{ last_head("last_self", "last_self") }}

# The last step's W3/W4 without the prefetches.
tail:
    SET {{ yb }} {{ ld_b }} ;
    MULT.RC.VV {{ s_cur }} R0 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    MULT.RC.VV {{ c_old }} R1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ yb }} ;;
    HALT ;;
