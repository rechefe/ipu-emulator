{#- ==========================================================================
    rope_tm.asm -- y = half-split RoPE of token-major x (head_dim 2..256), rotate_half as an R_CYCLIC lane shift, FP32.

    Per token t and head (head_dim D, h = D / 2, d = lane % D):
        y[d] = x[d] cos[d] - x[d + h] sin[d]      d <  h
        y[d] = x[d] cos[d] + x[d - h] sin[d]      d >= h
    (SmolVLA / Gemma / openpi apply_rope, NOT interleaved.)

    LAYOUT (token-major): x ["tokens", "width"], row t * S + j holds
      features 128 j .. 128 j + 127 of token t (S = ceil(width / 128)), 0
      past width. The kernel rotates rows first .. first + rows - 1 of every
      token (rows = ceil(features / 128), first = start / 128): q alone
      (rows 8 of 8, 960 = 15 heads), k alone (3 of 3), or q and k IN PLACE
      inside a fused [q | k | v] GEMM row group (1600 -> S = 13, rotate rows
      0 .. 9 = features 0 .. 1279: q and k share cos / sin, and every head
      starts on a 64-lane boundary). y ["tokens", "rows * 128"], row
      t * ystride + yfirst + j; the harness gives the compact y (ystride =
      rows, yfirst = 0). IN PLACE: bind y's CR to x's table and program
      ystride = S, yfirst = first: every row is read before it is written
      and never read again (test_rope_tm.py runs it so).
    Host contract: cos, sin ["tokens", 128], row t = the token's
      cos(pos_t * theta^(-2 i / D)), i = d mod h, at every lane (HF's
      cat(freqs, freqs) tiled 128 / D times; plain sin, not negated), already
      gathered for this call's position ids. mask: R_MASK slot 0 all lanes,
      slot 1 the lanes d < h, slot 2 d >= h (gen.py, a scratch bytes fill).

    rotate_half is a lane shift by +-h INSIDE a head. x row r sits in R_CYCLIC
    slot s; MULT.RC.VV reads 128 lanes from any element offset, cyclically:
      W1  RC[s]     * cos  ACC.ADD.FIRST              (R0 = cos_t)
      W2  RC[s + h] * sin  ACC.SUB, mask slot 1       (R1 = sin_t)
      W3  RC[s - h] * sin  ACC.ADD, mask slot 2, store y
    The masked lanes are exactly the ones whose window crosses into the
    neighbour head (or slot): the mask overwrites those products with 0, so
    whatever the neighbour slots hold (unloaded garbage at the start) never
    reaches y. Rows stream through the four slots (s += 128 mod 512, the
    three offsets advanced with INC.MODP2 one word after their last read);
    x[r + 1] loads in W2 into the next slot. cos / sin rows are loaded once
    per token (heads inner): the token's last row loads cos_{t+1} in W1 (R0's
    last read) and sin_{t+1} in W3 (R1's).

    SLOT FLOOR: rotate_half needs two windows (+h and -h: no single shift
    pairs every lane of two heads, a head's partner is inside the head), and
    there is no multiply-add, so 3 MULTs a row; LOAD 1 a row + 2 a token;
    AAQ 1 a row. MULT-bound: 3 cycles a row, which every loop word meets.
      CYCLES = 3 * rows * tokens + 4     (prologue 4; HALT shares the last
      store's word); test_rope_tm.py pins it.
    head_dim 256 (Gemma) takes a ROW pairing instead (block at the end):
      2 MULTs a row, the floor without a multiply-add, LOAD 2 a row (x, and
      cos / sin re-read per head: tokens run inner). CYCLES = 2 rows tokens
      + 5. head_dim 128 (Llama-2, Qwen3) is the shift path with h = 64.

    ABI: CR2 x  CR3 y  CR4 cos  CR5 sin  CR6 mask  CR7 = xfirst | xfirst + rows + 2  CR8 = h | 384 - h
      CR9 128 (the slot step)  CR10 = yfirst - 1 | yfirst - ystride  CR11 xstride (S)  CR12 ystride
      CR13 rows - 1  CR14 tokens - 1  CR15 ds(128) | QF. Overread: the last
      token's last row prefetches cos row tokens (overhead_rows = 1).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: mask shift, row 0 -#}
{%- set rc0 = "LR1" %}    {#- slot s of the row in flight -#}
{%- set rcp = "LR2" %}    {#- s + h -#}
{%- set rcm = "LR3" %}    {#- s - h, advanced in W1 (pre-offset by -128) -#}
{%- set k = "LR4" %}      {#- rows of the token started (r + 1 after W1) -#}
{%- set xtb = "LR5" %}    {#- x row of the token's first rotated row -#}
{%- set ytb = "LR6" %}    {#- y row of the token's first row, minus 1 -#}
{%- set xn = "LR7" %}     {#- x row prefetched -#}
{%- set yp = "LR8" %}     {#- y row stored -#}
{%- set cp = "LR9" %}     {#- token = cos / sin row -#}

{#- ---- the token's last row: cos_{t+1} in W1, x of the next token in W2,
    sin_{t+1} in W3; the exit test sits in W1 (tail = W2, W3 without loads). -#}
{%- macro last_row(label, next) %}
{{ label }}:
    INC {{k}} 1 ; INC.MODP2 {{rcm}} {{cr.slot}} 9 ; ADD {{cp}} {{cp}} CR1 ;
    LD.MULT R0 {{cp}} {{cr.cos}} ;
    MULT.RC.VV {{rc0}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{cp}} {{cr.tm1}} tail ;;
    INC.MODP2 {{rc0}} {{cr.slot}} 9 ; ADD {{xtb}} {{xtb}} {{cr.xstride}} ; ADD {{yp}} {{ytb}} {{k}} ;
    LD.MULT.CYCLIC {{xtb}} {{cr.x}} {{rc0}} ;
    MULT.RC.VV {{rcp}} R1 1 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;;
    INC.MODP2 {{rcp}} {{cr.slot}} 9 ; ADD {{ytb}} {{ytb}} {{cr.ystride}} ; SET {{k}} CR0 ;
    LD.MULT R1 {{cp}} {{cr.sin}} ;
    MULT.RC.VV {{rcm}} R1 2 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    B {{ next }} ;;
{%- endmacro %}

{#- ---- prologue: cos_0 -> R0, sin_0 -> R1; head_dim 256 branches off at P2,
    the shift path loads the mask and x[0, first] -> slot 0 ------------------- -#}
    SET {{Z}} CR0 ; SET {{rc0}} CR0 ; SET {{cp}} CR0 ; LD.MULT R0 {{cp}} {{cr.cos}} ;;
    SET {{xtb}} {{cr.firsts}}.L ; SET {{rcp}} {{cr.shifts}}.L ; SET {{k}} CR0 ;
    LD.MULT R1 {{cp}} {{cr.sin}} ; BEQ {{cr.shifts}}.L {{cr.slot}} pro256 ;;
    SET {{rcm}} {{cr.shifts}}.H ; SET {{ytb}} {{cr.yfirsts}}.L ; LD.MASK {{Z}} {{cr.mask}} ;;
    LD.MULT.CYCLIC {{xtb}} {{cr.x}} {{rc0}} ; BEQ {{cr.rm1}} CR0 last_self ;;

{#- ---- rows 0 .. rows - 2 of a token: cos / sin stay ----------------------- -#}
regular:
    INC {{k}} 1 ; INC.MODP2 {{rcm}} {{cr.slot}} 9 ;
    MULT.RC.VV {{rc0}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC.MODP2 {{rc0}} {{cr.slot}} 9 ; ADD {{xn}} {{xtb}} {{k}} ;
    LD.MULT.CYCLIC {{xn}} {{cr.x}} {{rc0}} ;
    MULT.RC.VV {{rcp}} R1 1 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;;
    INC.MODP2 {{rcp}} {{cr.slot}} 9 ; ADD {{yp}} {{ytb}} {{k}} ;
    MULT.RC.VV {{rcm}} R1 2 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{k}} {{cr.rm1}} regular ;;
{{ last_row("last", "regular") }}
{{ last_row("last_self", "last_self") }}

{#- ---- the last token's last row, W2 and W3 without the prefetches -------- -#}
tail:
    ADD {{yp}} {{ytb}} {{k}} ;
    MULT.RC.VV {{rcp}} R1 1 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;;
    MULT.RC.VV {{rcm}} R1 2 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ; HALT ;;

{#- ==== head_dim 256: the partner of channel d is d +- 128, i.e. row 2p pairs
    with row 2p + 1 at the same lane. x goes to R_CYCLIC (x0 in slot a, x1 in
    slot b = a + 128, the next token's pair into the other two slots), cos_t
    in R0, sin_t in R1 (both rows of a head take the same 128 angles). Tokens
    run INNER per head, so every 4-word step loads x0, x1, cos, sin of the
    next token: LOAD 4 = MULT 4 a step, 2 cycles a row, and moving to the
    next head costs no word (its step loads the next head's first token).
      s1  x0 * cos  ACC.ADD.FIRST                 (slot aold = a; a += 256)
      s2  x1 * sin  ACC.SUB  -> y row 2p
      s3  x1 * cos  ACC.ADD.FIRST                 (R0 <- cos_{t+1})
      s4  x0 * sin  ACC.ADD  -> y row 2p + 1      (R1 <- sin_{t+1})
    Registers: a = LR1, b = LR2, aold = LR3, bn = LR4, xb = LR5 (the next
    head's first x row), yb = LR6, xp = LR7, yp = LR8, cp = LR9, xq = LR10,
    yq = LR11. ==== -#}
{%- set a = "LR1" %}{%- set b = "LR2" %}{%- set aold = "LR3" %}{%- set bn = "LR4" %}
{%- set xb = "LR5" %}{%- set yb = "LR6" %}{%- set xp = "LR7" %}{%- set yq = "LR11" %}
{%- set xq = "LR10" %}{%- set ST = cr.shifts ~ ".H" %}
{%- macro last256(label, next) %}
{{ label }}:
    SET {{aold}} {{a}} ; INC.MODP2 {{a}} {{ST}} 9 ; SET {{xp}} {{xb}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{a}} ;
    MULT.RC.VV {{aold}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    ADD {{bn}} {{a}} {{cr.slot}} ; ADD {{yp}} {{yp}} {{cr.ystride}} ; ADD {{xq}} {{xp}} CR1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{bn}} ;
    MULT.RC.VV {{b}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;;
    SET {{cp}} CR0 ; ADD {{yq}} {{yp}} CR1 ; INC {{xb}} 2 ; LD.MULT R0 {{cp}} {{cr.cos}} ;
    MULT.RC.VV {{b}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{b}} {{bn}} ; SET {{yp}} {{yb}} ; INC {{yb}} 2 ; LD.MULT R1 {{cp}} {{cr.sin}} ;
    MULT.RC.VV {{aold}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yq}} ;
    BLT.S {{xb}} {{cr.firsts}}.H {{ next }} ;;
{%- endmacro %}
pro256:
    LD.MULT.CYCLIC {{xb}} {{cr.x}} {{a}} ; SET {{yp}} {{cr.yfirsts}}.H ; SET {{yb}} {{cr.yfirsts}}.H ;
    ADD {{xq}} {{xb}} CR1 ;;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{b}} ; INC {{yb}} 2 ; SET {{xp}} {{xb}} ; INC {{xb}} 2 ;
    BEQ {{cr.tm1}} CR0 l256_self ;;
s256:
    SET {{aold}} {{a}} ; INC.MODP2 {{a}} {{ST}} 9 ; ADD {{xp}} {{xp}} {{cr.xstride}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{a}} ;
    MULT.RC.VV {{aold}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    ADD {{bn}} {{a}} {{cr.slot}} ; ADD {{yp}} {{yp}} {{cr.ystride}} ; ADD {{xq}} {{xp}} CR1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{bn}} ;
    MULT.RC.VV {{b}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;;
    ADD {{cp}} {{cp}} CR1 ; ADD {{yq}} {{yp}} CR1 ; LD.MULT R0 {{cp}} {{cr.cos}} ;
    MULT.RC.VV {{b}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{b}} {{bn}} ; LD.MULT R1 {{cp}} {{cr.sin}} ;
    MULT.RC.VV {{aold}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yq}} ;
    BLT.S {{cp}} {{cr.tm1}} s256 ;;
{{ last256("l256", "s256") }}
    HALT ;;
{{ last256("l256_self", "l256_self") }}
    HALT ;;
