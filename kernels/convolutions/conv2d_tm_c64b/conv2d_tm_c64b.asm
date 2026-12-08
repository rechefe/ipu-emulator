{#- ==========================================================================
    conv2d_tm_c64b.asm -- pixel-major 3x3 s1 p1 Conv2d on 64-channel images
    in 2x2 output blocks, y[p, o] = act(b[o] + SUM w[o, i, dh, dw]
    x[p + (dh - 1, dw - 1), i] (+ r[p, o])), FP32

    conv2d_tm_c64's layer1 shape (ResNet-18's 64-channel stage: 3x3 s1 p1,
    ReLU, optional residual) at 89% instead of 75%. Same P64 layout in and
    out (pack.py: conv2d_tm_c64's "pixels64"), so it chains with
    conv2d_tm_c64 and with itself with no repack.

    WHY 75% IS A CEILING FOR PAIRS: an accumulator row holds two pixels (lanes
    0-63 / 64-127) and a MULT.RC.VE multiplies one x scalar into both halves.
    A fixed pixel pair (p, q) sees the union of their windows: 12 scalars for
    9 + 9 uses, 75%. Each x scalar has 9 users, so 5 MULTs per scalar (4.5
    paired) is the bound: 90%.

    2x2 BLOCK, H AND V ROWS: block (r, c), c even, pixels a (r, c), b (r,
    c + 1), d (r + 1, c), e (r + 1, c + 1); y rows (a|b) and (d|e) (P64). The
    4x4 union is split over four accumulator rows, each scalar into at most
    two of them, every half used except H rows' corner scalars:
      VA = (a|d), image rows r, r + 1, columns c - 1 .. c + 1   384 MACs
      VB = (e|b), image rows r, r + 1, columns c .. c + 2       384 MACs
      H1 = (a|b), image row r - 1, columns c - 1 .. c + 2       256 MACs
      H2 = (d|e), image row r + 2, columns c - 1 .. c + 2       256 MACs
    1280 MACs for 4 x 9 x 64 x 64 / 128 = 1152 rows of work: 90%. VA and VB
    are seeded with the bias and stored to scratch (vs rows 0, 1), reloaded
    into R_CYCLIC slots 2 (256: a | d) and 3 (384: e | b), and merged:
      out1 (a|b) = H1 + slot 2 masked to lanes 0-63 (R_MASK slot 1)
                      + slot 3 masked to lanes 64-127 (R_MASK slot 2) (+ r1)
      out2 (d|e) = H2 + the window at 320 (d | e, no mask)            (+ r2)
    Weights stream into slot 0 (one row a MAC), bias / residual use slot 1.

    WALK: a segment is a run of consecutive x scalars of one image row in
    R0 ++ R1 (256 lanes = 4 pixels): VA lanes 64..255 (R0 = X(y, p - 1),
    R1 = X(y, p)), VB lanes 191..0 descending (R0 = X(y, p), R1 = X(y, p +
    1)), H seg b lanes 0..63 (R0 = X(y, p + 1), column c + 2), H seg a lanes
    64..255. One MAC a word; a segment's last word prefetches the next
    segment's first weight row (packed in walk order, row 1281 = row 1 for
    the next block). Between segments one word per x row load, which also
    carries the seeds, merges, residual adds and stores: 19 words a block
    with a residual, 18 without, all LOAD-bound.
    EDGES: an image edge drops a whole pixel column (left: VA's and H seg a's
    first pixel; right: VB's first pixel, H seg b) or a whole H row (top:
    H1's MACs, bottom: H2's): an edge path replaces the clipped pixel's x
    load with a re-prime of the weight row 64 on (left, VB right: no extra
    word; H right: one word), skipping the padding's MACs.

    LAYOUT (P64, as conv2d_tm_c64): x, y, r ["h_in", "w_in", c]: row y w2 +
    w // 2, lanes 64 (w % 2) + ch, w2 = w_in / 2 (w_in, h_in even), zero past
    c. wb (pack.py conv2d_tm_c64b_weights): row 0 the bias in both halves,
    rows 1 .. 1280 the MAC rows in walk order (VA s0, VA s1, VB s0, VB s1,
    H1 b, H1 a, H2 b, H2 a), lane j the lo pixel's w[j, i, dh, dw], lane
    64 + j the hi pixel's, 0 where the scalar is outside that pixel's window;
    row 1281 = row 1.

    CYCLES = 6 + mode + h / 2 + SUM over blocks of
               1 + (4 + 384 - 128 [left]) + (4 + 384 - 128 [right])
             + H1: top ? 3 + res : 5 + res + 256 - 64 [left] - 63 [right]
             + H2: bottom ? 2 + res : 4 + 256 - 64 [left] - 63 [right]
    (mode = act + 2 res; test_conv2d_tm_c64b pins it). Interior block 1299
    (1298 no residual) words for 1152 rows of work, 88.7%; the edges skip
    the padding's MACs: ResNet-18 layer1 (56 x 56) 89.1%, 28 x 28 89.5%.
    SLOT FLOOR: LOAD, one weight row per MAC + 14 x rows + 2 V reloads (+ r1,
    r2, bias with a residual) a block: the program is at it.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 r | no_r, CR5 y, CR6 vs (2 scratch rows), CR7 lanes
      (the R_MASK image), CR8 (.L w2, .H w2 - 1), CR9 (.L w2 + 1, .H 2 w2),
      CR10 (.L 2 w2 - 1, .H 2 w2 + 1), CR11 (.L (h_in - 2) w2, .H 320),
      CR12 (.L 254, .H 62: the ascending loops' last lane - 1), CR13 (.L 64,
      .H 128), CR14 (.L 256, .H 384), CR15 (.L DS = every lane, .H mode).
      The QF operand is CR0.L (FP32 ignores it). LD.MASK leaves R_MASK slot
      0 and 3-7 all lanes, 1 lanes 0-63, 2 lanes 64-127. The program sets
      every LR it reads; R_ACC is seeded by .FIRST; nothing is multiplied
      before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead); ACTIVATE stores the forwarded R_ACC (no ACC op in its word).
========================================================================== -#}
{%- set DS = cr.mode_r ~ ".L" if residual else cr.mode_nr ~ ".L" %}
{%- set MODE = cr.mode_r ~ ".H" if residual else cr.mode_nr ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set R = cr.r if residual else cr.no_r %}
{%- set W2 = cr.pitch ~ ".L" %}
{%- set W2M1 = cr.pitch ~ ".H" %}
{%- set W2P1 = cr.pitch2 ~ ".L" %}
{%- set W22 = cr.pitch2 ~ ".H" %}
{%- set W22M1 = cr.pitch3 ~ ".L" %}
{%- set W22P1 = cr.pitch3 ~ ".H" %}
{%- set BOT = cr.bot ~ ".L" %}
{%- set C320 = cr.bot ~ ".H" %}
{%- set LIM = cr.lims ~ ".L" %}
{%- set LIM62 = cr.lims ~ ".H" %}
{%- set C64 = cr.c64s ~ ".L" %}
{%- set C128 = cr.c64s ~ ".H" %}
{%- set C256 = cr.c256s ~ ".L" %}
{%- set C384 = cr.c256s ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, vs row 0 -#}
{%- set L = "LR1" %}       {#- element of R0 ++ R1 = the x scalar -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xr = "LR3" %}      {#- the block's row X(r, p) in x, y and r -#}
{%- set t = "LR4" %}       {#- an x / y / r / vs row -#}
{%- set pc = "LR5" %}      {#- p, the block's pair column -#}
{%- set c64 = "LR6" %}
{%- set c128 = "LR7" %}    {#- R_CYCLIC slot 1: bias / residual -#}
{%- set c256 = "LR8" %}    {#- slot 2: VA -#}
{%- set c384 = "LR9" %}    {#- slot 3: VB -#}
{%- set c320 = "LR10" %}   {#- the (d | e) window -#}

{%- macro mac(lbl, step, cond, bound) %}
{{ lbl }}:
    {{ step }} {{ L }} 1 ; INC {{ wp }} 1 ;
    LD.MULT.CYCLIC {{ wp }} {{ cr.wb }} {{ zero }} ;
    MULT.RC.VE {{ zero }} {{ L }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD ;
    {{ cond }} {{ L }} {{ bound }} {{ lbl }} ;;
{%- endmacro %}

{%- macro pass(rc, mask, acc) -%}
MULT.RC.VE {{ rc }} CR1 {{ mask }} {{ zero }} {{ DS }} {{ QF }} ; {{ acc }} ;
{%- endmacro %}

{%- macro body(c, act, res) %}
{%- set store = "ACTIVATE.QUANTIZE " ~ ("relu" if act else "identity") ~ " " ~ DS ~ " " ~ QF ~ " " ~ cr.y %}
{#- VA = (a | d): bias seed, image rows r and r + 1, columns c - 1 .. c + 1 #}
blk_{{c}}:
    SET {{wp}} CR1 ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{xr}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }}
    BEQ {{pc}} {{zero}} va0l_{{c}} ;;
    SUB {{t}} {{xr}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("va0_" ~ c, "INC", "BLT.S", LIM) }}
    ADD {{t}} {{xr}} {{W2}} ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
    BEQ {{pc}} {{zero}} va1l_{{c}} ;;
    ADD {{t}} {{xr}} {{W2M1}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("va1_" ~ c, "INC", "BLT.S", LIM) }}
{#- VB = (e | b): store VA, bias seed, columns c + 2 .. c descending #}
    ADD {{L}} {{c128}} {{c64}} ;
    LD.MULT R0 {{xr}} {{cr.x}} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.vs}} {{zero}} ;
    BEQ {{pc}} {{W2M1}} vb0r_{{c}} ;;
    ADD {{t}} {{xr}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }};
{{ mac("vb0_" ~ c, "DEC", "BGT.S", "CR1") }}
    ADD {{t}} {{xr}} {{W2}} ; ADD {{L}} {{c128}} {{c64}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    BEQ {{pc}} {{W2M1}} vb1r_{{c}} ;;
    ADD {{t}} {{xr}} {{W2P1}} ;
    LD.MULT R1 {{t}} {{cr.x}} ;;
{{ mac("vb1_" ~ c, "DEC", "BGT.S", "CR1") }}
{#- H1 = (a | b): store VB, reload VA / VB, merge, image row r - 1 #}
    SET {{t}} CR1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.vs}} {{c256}} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.vs}} {{t}} ;;
    LD.MULT.CYCLIC {{t}} {{cr.vs}} {{c384}} ;
    {{ pass(c256, 1, "ACC.ADD.FIRST") }}
    BLT.S {{xr}} {{W2}} top_{{c}} ;;
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c128}} ;
    {{ pass(c384, 2, "ACC.ADD") }};
    SUB {{t}} {{xr}} {{W2M1}} ; SUB {{L}} {{zero}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD") }}
    BEQ {{pc}} {{W2M1}} h1r_{{c}} ;;
{%- else %}
    SUB {{t}} {{xr}} {{W2M1}} ; SUB {{L}} {{zero}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c384, 2, "ACC.ADD") }}
    BEQ {{pc}} {{W2M1}} h1r_{{c}} ;;
{%- endif %}
{{ mac("h1b_" ~ c, "INC", "BLT.S", LIM62) }}
h1m_{{c}}:
    SUB {{t}} {{xr}} {{W2}} ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
    BEQ {{pc}} {{zero}} h1al_{{c}} ;;
    SUB {{t}} {{xr}} {{W2P1}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("h1a_" ~ c, "INC", "BLT.S", LIM) }}
{#- H2 = (d | e): store out1, merge the (d | e) window, image row r + 2 #}
g0_{{c}}:
    ADD {{t}} {{xr}} {{W2}} ;
{%- if res %}
    LD.MULT.CYCLIC {{t}} {{R}} {{c128}} ;
{%- endif %}
    {{ store }} {{xr}} ;
    BGE.S {{xr}} {{BOT}} bot_{{c}} ;;
    ADD {{t}} {{xr}} {{W22P1}} ; SUB {{L}} {{zero}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c320, 0, "ACC.ADD.FIRST") }}
    BEQ {{pc}} {{W2M1}} g1r_{{c}} ;;
{{ mac("h2b_" ~ c, "INC", "BLT.S", LIM62) }}
g3_{{c}}:
    ADD {{t}} {{xr}} {{W22}} ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
{%- if res %}
    {{ pass(c128, 0, "ACC.ADD") }}
{%- endif %}
    BEQ {{pc}} {{zero}} h2al_{{c}} ;;
    ADD {{t}} {{xr}} {{W22M1}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("h2a_" ~ c, "INC", "BLT.S", LIM) }}
{#- store out2; the next block (bias back into slot 1), the next block row #}
tail_{{c}}:
    ADD {{t}} {{xr}} {{W2}} ; INC {{pc}} 1 ; INC {{xr}} 1 ;
{%- if res %}
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{c128}} ;
{%- endif %}
    {{ store }} {{t}} ;
    BLT.S {{pc}} {{W2M1}} blk_{{c}} ;;
    SET {{pc}} CR0 ; ADD {{xr}} {{xr}} {{W2}} ;
    BLT.S {{xr}} {{BOT}} blk_{{c}} ;;
    HALT ;;
{#- edge paths: re-prime the weight row past a clipped pixel / H row #}
va0l_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B va0_{{c}} ;;
va1l_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B va1_{{c}} ;;
vb0r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; ADD {{L}} {{c128}} {{zero}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }}
    B vb0_{{c}} ;;
vb1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; ADD {{L}} {{c128}} {{zero}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B vb1_{{c}} ;;
top_{{c}}:
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c128}} ;
    {{ pass(c384, 2, "ACC.ADD") }};
    ADD {{wp}} {{wp}} {{c256}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    {{ pass(c128, 0, "ACC.ADD") }}
    B g0_{{c}} ;;
{%- else %}
    ADD {{wp}} {{wp}} {{c256}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    {{ pass(c384, 2, "ACC.ADD") }}
    B g0_{{c}} ;;
{%- endif %}
h1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B h1m_{{c}} ;;
h1al_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B h1a_{{c}} ;;
g1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B g3_{{c}} ;;
h2al_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B h2a_{{c}} ;;
bot_{{c}}:
    SET {{wp}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
{%- if res %}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }};
    {{ pass(c128, 0, "ACC.ADD") }}
    B tail_{{c}} ;;
{%- else %}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }}
    B tail_{{c}} ;;
{%- endif %}
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c64}} {{C64}} ; SET {{c128}} {{C128}} ;
    LD.MASK {{zero}} {{cr.lanes}} ;;
    SET {{c256}} {{C256}} ; SET {{c384}} {{C384}} ; SET {{c320}} {{C320}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{c128}} ;;
    SET {{xr}} CR0 ; SET {{pc}} CR0 ; SET {{wp}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;;
    SET {{L}} {{MODE}} ;;
{%- for c in range(3) %}
    BEQ {{L}} CR0 blk_{{c}} ; DEC {{L}} 1 ;;
{%- endfor %}
    B blk_3 ;;
{%- for c in range(4) %}
{{ body(c, c % 2, c >= 2) }}
{%- endfor %}
