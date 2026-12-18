{#- ==========================================================================
    conv2d_tm_c64b.asm -- pixel-major 3x3 s1 p1 Conv2d on 64-channel images
    in 2x2 output blocks, y[p, o] = act(b[o] + SUM w[o, i, dh, dw]
    x[p + (dh - 1, dw - 1), i] (+ r[p, o])), FP32

    conv2d_tm_c64's layer1 shape (ResNet-18's 64-channel stage: 3x3 s1 p1,
    ReLU, optional residual) at 89% instead of 75%, any h_in, w_in >= 2. Same
    P64 layout in and out (pack.py: conv2d_tm_c64's "pixels64"), so it chains
    with conv2d_tm_c64 and with itself with no repack. act: 0 none, 1 relu
    (ACTIVATE.QUANTIZE), 2 silu (ACTIVATE.EXACT, emulator-only: YOLO's
    C2f bottlenecks); one body copy per (act, residual).

    WHY 75% IS A CEILING FOR PAIRS: an accumulator row holds two pixels (lanes
    0-63 / 64-127) and a MULT.RC.VE multiplies one x scalar into both halves.
    A fixed pixel pair (p, q) sees the union of their windows: 12 scalars for
    9 + 9 uses, 75%. Each x scalar has 9 users, so 5 MULTs per scalar (4.5
    paired) is the bound: 90%.

    2x2 BLOCK, H AND V ROWS: block (r, c), c even, pixels a (r, c), b (r,
    c + 1), d (r + 1, c), e (r + 1, c + 1); y rows (a|b) and (d|e) (P64). The
    4x4 union is split over four accumulator rows, each scalar into at most
    two of them, every half used except H rows' corner scalars:
      VA = (a ++ d), image rows r, r + 1, columns c - 1 .. c + 1   384 MACs
      VB = (e|b), image rows r, r + 1, columns c .. c + 2       384 MACs
      H1 = (a|b), image row r - 1, columns c - 1 .. c + 2       256 MACs
      H2 = (d|e), image row r + 2, columns c - 1 .. c + 2       256 MACs
    1280 MACs for 4 x 9 x 64 x 64 / 128 = 1152 rows of work: 90%. VA and VB
    are seeded with the bias and stored to scratch (vs rows 0, 1), reloaded
    into R_CYCLIC slots 2 (256: a ++ d) and 3 (384: e ++ b), and merged:
      out1 (a|b) = H1 + slot 2 masked to lanes 0-63 (R_MASK slot 1)
                      + slot 3 masked to lanes 64-127 (R_MASK slot 2) (+ r1)
      out2 (d|e) = H2 + the window at 320 (d | e, no mask)            (+ r2)
    Weights stream into slot 0 (one row a MAC), bias / residual use slot 1.

    WALK: a segment is a run of consecutive x scalars of one image row in
    R0 ++ R1 (256 lanes = 4 pixels): VA lanes 64..255 (R0 = X(y, p - 1),
    R1 = X(y, p)), VB lanes 191..0 descending (R0 = X(y, p), R1 = X(y, p +
    1)), H seg b lanes 63..0 (R0 = X(y, p + 1), column c + 2), H seg a lanes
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
    ODD SIZES: the full blocks cover 2 (h_in // 2) rows and 2 (w_in // 2)
    columns; then tail passes with the same weight rows, the missing pixels'
    MACs skipped. Odd w_in: a column of half blocks (a | pad), (d | pad):
    VA over columns c - 1, c, H1 / H2 seg a over the same, no VB (slot 3
    holds the bias row: the pad lanes are junk, never read). Odd h_in: a row
    of half blocks (a | b) at row h_in - 1: VA s0, VB s0 and H1, out1 only.
    Both: the corner (a | pad), VA s0 and H1 seg a.

    LAYOUT (P64, as conv2d_tm_c64): x, y, r ["h_in", "w_in", c]: row y w2 +
    w // 2, lanes 64 (w % 2) + ch, w2 = ceil(w_in / 2), zero past c; an odd
    width's pad pixel (lanes 64..127 of an image row's last row) is not
    read, and y's holds junk there (as conv2d_tm_c64's). wb (pack.py
    conv2d_tm_c64b_weights): row 0 the bias in both halves, rows 1 .. 1280
    the MAC rows in walk order (VA s0, VA s1, VB s0, VB s1, H1 b, H1 a, H2 b,
    H2 a), lane j the lo pixel's w[j, i, dh, dw], lane 64 + j the hi
    pixel's, 0 where the scalar is outside that pixel's window; row 1281 =
    row 1.

    CYCLES = 6 + mode + h_in // 2 + SUM over full blocks of
               1 + (4 + 384 - 128 [left]) + (4 + 384 - 128 [right])
             + H1: top ? 3 + res : 5 + res + 256 - 64 [left] - 63 [right]
             + H2: bottom ? 2 + res : 4 + 256 - 64 [left] - 63 [right]
             + odd tails (test_conv2d_tm_c64b.expected_cycles: half column
               16 + res + 512 a block less the top / bottom H rows, half row
               12 + res + 640 a block less the edge pixels, corner 8 + res +
               256; a few words to enter them)
    (mode = act + 2 res for none / relu, 4 + res for silu: act 2 adds
    2 - res, the dispatch's two extra tests; test_conv2d_tm_c64b pins it). Interior block 1299
    (1298 no residual) words for 1152 rows of work, 88.7%; the edges skip
    the padding's MACs: ResNet-18 layer1 (56 x 56) 89.1%, 28 x 28 89.5%,
    21 x 21 87.2%, 19 x 19 87.0%.
    SLOT FLOOR: LOAD, one weight row per MAC + 14 x rows + 2 V reloads (+ r1,
    r2, bias with a residual) a block: the program is at it.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 r | no_r, CR5 y, CR6 vs (2 scratch rows), CR7 lanes
      (the R_MASK image), CR8 (.L w2, .H the row step: w2 + w_in % 2),
      CR9 (.L w2 + 1, .H 2 w2), CR10 (.L 2 w2 - 1, .H 2 w2 + 1), CR11 (.L
      the bottom block row's X(r, 0), 32767 for odd h_in; .H the last full
      block row's X(r, 0)), CR12 (.L 254: the ascending loops' last lane - 1,
      .H w_in % 2 + h_in % 2), CR13 (.L 64, .H 128), CR14 (.L the last full
      block's p, .H the right-edge p, -1 for odd w_in), CR15 (.L DS = every
      lane, .H the copy: 0, 1, 64, 128; silu 256, 320). The QF operand is CR0.L (FP32
      ignores it). LD.MASK leaves R_MASK slot 0 and 3-7 all lanes, 1 lanes
      0-63, 2 lanes 64-127. The program sets every LR it reads; R_ACC is
      seeded by .FIRST; nothing is multiplied before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead); ACTIVATE stores the forwarded R_ACC (no ACC op in its word).
========================================================================== -#}
{%- set DS = cr.mode_r ~ ".L" if residual else cr.mode_nr ~ ".L" %}
{%- set MODE = cr.mode_r ~ ".H" if residual else cr.mode_nr ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set R = cr.r if residual else cr.no_r %}
{%- set W2 = cr.pitch ~ ".L" %}
{%- set RSTEP = cr.pitch ~ ".H" %}
{%- set W2P1 = cr.pitch2 ~ ".L" %}
{%- set W22 = cr.pitch2 ~ ".H" %}
{%- set W22M1 = cr.pitch3 ~ ".L" %}
{%- set W22P1 = cr.pitch3 ~ ".H" %}
{%- set BOTT = cr.rows ~ ".L" %}
{%- set ROWEND = cr.rows ~ ".H" %}
{%- set LIM = cr.lims ~ ".L" %}
{%- set ODD = cr.lims ~ ".H" %}
{%- set C64 = cr.c64s ~ ".L" %}
{%- set C128 = cr.c64s ~ ".H" %}
{%- set LASTF = cr.cols ~ ".L" %}
{%- set RIGHTP = cr.cols ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, vs row 0 -#}
{%- set L = "LR1" %}       {#- element of R0 ++ R1 = the x scalar; vs row 1 -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xr = "LR3" %}      {#- the block's row X(r, p) in x, y and r -#}
{%- set t = "LR4" %}       {#- an x / y / r row -#}
{%- set pc = "LR5" %}      {#- p, the block's pair column -#}
{%- set c64 = "LR6" %}
{%- set c128 = "LR7" %}    {#- R_CYCLIC slot 1: bias / residual -#}
{%- set c256 = "LR8" %}    {#- slot 2: VA -#}
{%- set c384 = "LR9" %}    {#- slot 3: VB -#}
{%- set c320 = "LR10" %}   {#- the (d | e) window -#}
{%- set one = "LR11" %}    {#- 1 (the odd tails) -#}
{%- set c190 = "LR12" %}   {#- a two-pixel ascending loop's last lane - 1 -#}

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

{%- macro prime() -%}
LD.MULT.CYCLIC {{ wp }} {{ cr.wb }} {{ zero }} ;
{%- endmacro %}

{%- macro body(c, act, res) %}
{%- if act == 2 %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y %}
{%- else %}
{%- set store = "ACTIVATE.QUANTIZE " ~ ("relu" if act else "identity") ~ " " ~ DS ~ " " ~ QF ~ " " ~ cr.y %}
{%- endif %}
{%- set vstore = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.vs %}
{#- VA = (a ++ d): bias seed, image rows r and r + 1, columns c - 1 .. c + 1 #}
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
    SUB {{t}} {{t}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("va1_" ~ c, "INC", "BLT.S", LIM) }}
{#- VB = (e ++ b): store VA, bias seed, columns c + 2 .. c descending #}
    ADD {{L}} {{c128}} {{c64}} ;
    LD.MULT R0 {{xr}} {{cr.x}} ;
    {{ vstore }} {{zero}} ;
    BEQ {{pc}} {{RIGHTP}} vb0r_{{c}} ;;
    ADD {{t}} {{xr}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }};
{{ mac("vb0_" ~ c, "DEC", "BGT.S", "CR1") }}
    ADD {{t}} {{xr}} {{W2}} ; ADD {{L}} {{c128}} {{c64}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    BEQ {{pc}} {{RIGHTP}} vb1r_{{c}} ;;
    ADD {{t}} {{xr}} {{W2P1}} ;
    LD.MULT R1 {{t}} {{cr.x}} ;;
{{ mac("vb1_" ~ c, "DEC", "BGT.S", "CR1") }}
{#- H1 = (a | b): store VB, reload VA / VB, merge, image row r - 1 #}
    SET {{L}} CR1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.vs}} {{c256}} ;
    {{ vstore }} {{L}} ;;
    SUB {{t}} {{xr}} {{W2}} ;
    LD.MULT.CYCLIC {{L}} {{cr.vs}} {{c384}} ;
    {{ pass(c256, 1, "ACC.ADD.FIRST") }}
    BLT.S {{xr}} {{W2}} top_{{c}} ;;
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c128}} ;
    {{ pass(c384, 2, "ACC.ADD") }};
    ADD {{t}} {{t}} CR1 ; ADD {{L}} {{c64}} {{zero}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD") }}
    BEQ {{pc}} {{RIGHTP}} h1r_{{c}} ;;
{%- else %}
    ADD {{t}} {{t}} CR1 ; ADD {{L}} {{c64}} {{zero}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c384, 2, "ACC.ADD") }}
    BEQ {{pc}} {{RIGHTP}} h1r_{{c}} ;;
{%- endif %}
{{ mac("h1b_" ~ c, "DEC", "BGT.S", "CR1") }}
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
    BGE.S {{xr}} {{BOTT}} bot_{{c}} ;;
    ADD {{t}} {{xr}} {{W22P1}} ; ADD {{L}} {{c64}} {{zero}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c320, 0, "ACC.ADD.FIRST") }}
    BEQ {{pc}} {{RIGHTP}} g1r_{{c}} ;;
{{ mac("h2b_" ~ c, "DEC", "BGT.S", "CR1") }}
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
    BLT.S {{pc}} {{LASTF}} blk_{{c}} ;;
    SET {{pc}} CR0 ; ADD {{xr}} {{xr}} {{RSTEP}} ;
    BLT.S {{xr}} {{ROWEND}} blk_{{c}} ;;
    BNE {{ODD}} CR0 ot_{{c}} ;;
    HALT ;;
{#- edge paths: re-prime the weight row past a clipped pixel / H row #}
va0l_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    {{ prime() }}
    B va0_{{c}} ;;
va1l_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    {{ prime() }}
    B va1_{{c}} ;;
vb0r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; ADD {{L}} {{c128}} {{zero}} ;
    {{ prime() }}
    {{ pass(c128, 0, "ACC.ADD.FIRST") }}
    B vb0_{{c}} ;;
vb1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; ADD {{L}} {{c128}} {{zero}} ;
    {{ prime() }}
    B vb1_{{c}} ;;
top_{{c}}:
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c128}} ;
    {{ pass(c384, 2, "ACC.ADD") }};
    ADD {{wp}} {{wp}} {{c256}} ;
    {{ prime() }}
    {{ pass(c128, 0, "ACC.ADD") }}
    B g0_{{c}} ;;
{%- else %}
    ADD {{wp}} {{wp}} {{c256}} ;
    {{ prime() }}
    {{ pass(c384, 2, "ACC.ADD") }}
    B g0_{{c}} ;;
{%- endif %}
h1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ;
    {{ prime() }}
    B h1m_{{c}} ;;
h1al_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    {{ prime() }}
    B h1a_{{c}} ;;
g1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ;
    {{ prime() }}
    B g3_{{c}} ;;
h2al_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    {{ prime() }}
    B h2a_{{c}} ;;
bot_{{c}}:
    SET {{wp}} CR1 ;
    {{ prime() }}
{%- if res %}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }};
    {{ pass(c128, 0, "ACC.ADD") }}
    B tail_{{c}} ;;
{%- else %}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }}
    B tail_{{c}} ;;
{%- endif %}
{#- ODD w_in: the half-block column (a | pad), (d | pad) at p = w2 - 1 #}
ot_{{c}}:
    SET {{xr}} {{W2}} ; ADD {{c190}} {{c128}} {{c64}} ; SET {{one}} CR1 ;
    BEQ {{RIGHTP}} {{LASTF}} hbs_{{c}} ;;
    DEC {{xr}} 1 ; DEC {{c190}} 2 ;;
hr_{{c}}:
    SET {{wp}} CR1 ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{xr}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }};
    SUB {{t}} {{xr}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("hra0_" ~ c, "INC", "BLT.S", c190) }}
    ADD {{wp}} {{wp}} {{c64}} ; ADD {{t}} {{xr}} {{W2}} ; SUB {{L}} {{c64}} CR1 ;
    {{ prime() }};
    LD.MULT R1 {{t}} {{cr.x}} ;;
    SUB {{t}} {{t}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("hra1_" ~ c, "INC", "BLT.S", c190) }}
    ADD {{wp}} {{wp}} {{c256}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{c384}} ;
    {{ vstore }} {{zero}} ;;
    ADD {{wp}} {{wp}} {{c256}} ; SUB {{t}} {{xr}} {{W2}} ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.vs}} {{c256}} ;;
    {{ prime() }}
    {{ pass(c256, 1, "ACC.ADD.FIRST") }}
    BLT.S {{xr}} {{W2}} hrt_{{c}} ;;
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c128}} ;;
    LD.MULT R1 {{t}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD") }};
{%- else %}
    LD.MULT R1 {{t}} {{cr.x}} ;;
{%- endif %}
    SUB {{t}} {{xr}} {{W2P1}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("hrh1_" ~ c, "INC", "BLT.S", c190) }}
hrg_{{c}}:
    ADD {{t}} {{xr}} {{W2}} ;
{%- if res %}
    LD.MULT.CYCLIC {{t}} {{R}} {{c128}} ;
{%- endif %}
    {{ store }} {{xr}} ;
    BGE.S {{xr}} {{BOTT}} hrb_{{c}} ;;
    ADD {{wp}} {{wp}} {{c128}} ;
    {{ prime() }}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }};
    ADD {{t}} {{xr}} {{W22}} ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
{%- if res %}
    {{ pass(c128, 0, "ACC.ADD") }};
{%- else %};
{%- endif %}
    SUB {{t}} {{t}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("hrh2_" ~ c, "INC", "BLT.S", c190) }}
hrz_{{c}}:
    ADD {{t}} {{xr}} {{W2}} ;
{%- if res %}
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{c128}} ;
{%- endif %}
    {{ store }} {{t}} ;;
    ADD {{xr}} {{xr}} {{W22}} ; SET {{wp}} CR1 ;
    {{ prime() }}
    BLT.S {{xr}} {{ROWEND}} hr_{{c}} ;;
{#- ODD h_in: the half-block row (a | b) at r = h_in - 1, then the corner #}
hbs_{{c}}:
    SET {{xr}} {{ROWEND}} ; SET {{pc}} CR0 ;
    BEQ {{BOTT}} {{ROWEND}} done_{{c}} ;;
    ADD {{xr}} {{xr}} {{W22}} ;;
hb_{{c}}:
    SET {{wp}} CR1 ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{xr}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }}
    BEQ {{pc}} {{zero}} hbl_{{c}} ;;
    SUB {{t}} {{xr}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("hbva_" ~ c, "INC", "BLT.S", LIM) }}
    ADD {{L}} {{c128}} {{c64}} ; ADD {{wp}} {{wp}} {{c128}} ;
    LD.MULT R0 {{xr}} {{cr.x}} ;
    {{ vstore }} {{zero}} ;
    BEQ {{pc}} {{RIGHTP}} hbr_{{c}} ;;
    ADD {{wp}} {{wp}} {{c64}} ; ADD {{t}} {{xr}} CR1 ;
    {{ prime() }};
    LD.MULT R1 {{t}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }};
{{ mac("hbvb_" ~ c, "DEC", "BGT.S", "CR1") }}
    SET {{L}} CR1 ; ADD {{wp}} {{wp}} {{c128}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.vs}} {{c256}} ;
    {{ vstore }} {{L}} ;;
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{t}} {{xr}} {{W2}} ;
    LD.MULT.CYCLIC {{L}} {{cr.vs}} {{c384}} ;
    {{ pass(c256, 1, "ACC.ADD.FIRST") }};
    ADD {{t}} {{t}} CR1 ; ADD {{L}} {{c64}} {{zero}} ;
    {{ prime() }}
    {{ pass(c384, 2, "ACC.ADD") }};
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c384}} ;;
    LD.MULT R0 {{t}} {{cr.x}} ;
    {{ pass(c384, 0, "ACC.ADD") }}
    BEQ {{pc}} {{RIGHTP}} hbh1r_{{c}} ;;
{%- else %}
    LD.MULT R0 {{t}} {{cr.x}} ;
    BEQ {{pc}} {{RIGHTP}} hbh1r_{{c}} ;;
{%- endif %}
{{ mac("hbh1b_" ~ c, "DEC", "BGT.S", "CR1") }}
hbh1m_{{c}}:
    SUB {{t}} {{xr}} {{W2}} ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{t}} {{cr.x}} ;
    BEQ {{pc}} {{zero}} hbh1al_{{c}} ;;
    SUB {{t}} {{xr}} {{W2P1}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("hbh1a_" ~ c, "INC", "BLT.S", LIM) }}
    INC {{pc}} 1 ; INC {{xr}} 1 ; ADD {{t}} {{xr}} {{zero}} ;
    LD.MULT.CYCLIC {{one}} {{cr.wb}} {{zero}} ;
    {{ store }} {{t}} ;
    BLT.S {{pc}} {{LASTF}} hb_{{c}} ;;
    BNE {{RIGHTP}} {{LASTF}} cn_{{c}} ;;
done_{{c}}:
    HALT ;;
hbl_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    {{ prime() }}
    B hbva_{{c}} ;;
hbr_{{c}}:
    ADD {{wp}} {{wp}} {{c128}} ; ADD {{L}} {{c128}} {{zero}} ;
    {{ prime() }}
    {{ pass(c128, 0, "ACC.ADD.FIRST") }}
    B hbvb_{{c}} ;;
hbh1r_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ;
    {{ prime() }}
    B hbh1m_{{c}} ;;
hbh1al_{{c}}:
    ADD {{wp}} {{wp}} {{c64}} ; SUB {{L}} {{c128}} CR1 ;
    {{ prime() }}
    B hbh1a_{{c}} ;;
hrt_{{c}}:
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c128}} ;;
    ADD {{wp}} {{wp}} {{c128}} ;
    {{ pass(c128, 0, "ACC.ADD") }}
    B hrg_{{c}} ;;
{%- else %}
    ADD {{wp}} {{wp}} {{c128}} ;
    B hrg_{{c}} ;;
{%- endif %}
hrb_{{c}}:
{%- if res %}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }};
    {{ pass(c128, 0, "ACC.ADD") }}
    B hrz_{{c}} ;;
{%- else %}
    {{ pass(c320, 0, "ACC.ADD.FIRST") }}
    B hrz_{{c}} ;;
{%- endif %}
{#- the corner (a | pad) at (h_in - 1, w_in - 1) #}
cn_{{c}}:
    SET {{wp}} CR1 ; SUB {{L}} {{c64}} CR1 ;
    LD.MULT R1 {{xr}} {{cr.x}} ;
    {{ pass(c128, 0, "ACC.ADD.FIRST") }};
    SUB {{t}} {{xr}} CR1 ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("cva_" ~ c, "INC", "BLT.S", c190) }}
    ADD {{wp}} {{c384}} {{c384}} ; ADD {{t}} {{c64}} CR1 ;
    {{ vstore }} {{zero}} ;;
    ADD {{wp}} {{wp}} {{t}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.vs}} {{c256}} ;;
    SUB {{t}} {{xr}} {{W2}} ; SUB {{L}} {{c64}} CR1 ;
    {{ prime() }}
    {{ pass(c256, 1, "ACC.ADD.FIRST") }};
{%- if res %}
    LD.MULT.CYCLIC {{xr}} {{R}} {{c384}} ;;
    LD.MULT R1 {{t}} {{cr.x}} ;
    {{ pass(c384, 0, "ACC.ADD") }};
{%- else %}
    LD.MULT R1 {{t}} {{cr.x}} ;;
{%- endif %}
    SUB {{t}} {{xr}} {{W2P1}} ;
    LD.MULT R0 {{t}} {{cr.x}} ;;
{{ mac("ch1_" ~ c, "INC", "BLT.S", c190) }}
    {{ store }} {{xr}} ;
    HALT ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c64}} {{C64}} ; SET {{c128}} {{C128}} ;
    LD.MASK {{zero}} {{cr.lanes}} ;;
    ADD {{c256}} {{c128}} {{c128}} ; SET {{xr}} CR0 ; SET {{pc}} CR0 ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{c128}} ;;
    SET {{wp}} CR1 ; ADD {{c384}} {{c256}} {{c128}} ; ADD {{c320}} {{c256}} {{c64}} ;
    {{ prime() }};
    BEQ {{MODE}} CR0 blk_0 ;;
    BEQ {{MODE}} CR1 blk_1 ;;
    BEQ {{MODE}} {{c64}} blk_2 ;;
    BEQ {{MODE}} {{c128}} blk_3 ;;
    BEQ {{MODE}} {{c256}} blk_4 ;;
    B blk_5 ;;
{%- for c in range(6) %}
{{ body(c, 2 if c >= 4 else c % 2, c in (2, 3, 5)) }}
{%- endfor %}
