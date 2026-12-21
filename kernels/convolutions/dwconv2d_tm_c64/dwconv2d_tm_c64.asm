{#- ==========================================================================
    dwconv2d_tm_c64.asm -- depthwise Conv2d on P64 images (C <= 64), two
    output pixels an accumulator row, y[p, c] = act(b[c] + SUM_{dh, dw}
    w[c, dh, dw] * x[tap(p, dh, dw), c]), FP32

    dwconv2d_tm's variant for the small-channel MBConv layers (EfficientNet-B3
    stage 1: 40 and 24 channels at 150 x 150). dwconv2d_tm puts one pixel in
    the lanes (31% / 19% lane fill there) and loads an x row per tap. Here
    the image is P64 (two pixels a row, as conv2d_tm_c64 / maxpool2d_tm /
    groupnorm_mish_tm), the output too, and a kernel row's x rows are loaded
    ONCE into R_CYCLIC: every tap is a 128-lane window of that ring at an
    element offset of 64 a pixel, so the two output pixels of a row share
    the loads. k 3 / 5 (kwu <= 6), stride 1 / 2, pw <= 2, ph < kh, any
    h_in, w_in (>= the n_ok minimum), act: one binary.

    LAYOUT P64 (pack.py "pixels64")
      x   ["h_in", "w_in", "channels"]: row h w2 + w // 2, lanes 64 (w % 2)
          + c, w2 = ceil(w_in / 2); an odd w_in leaves each image row's last
          upper half a pad pixel (junk: never weighted, see wb).
      y   ["h_out", "w_out", "channels"]: P64 (an odd w_out's pad pixel holds
          the conv one column past the edge; nothing reads it).
      wb  ["channels", "kh * kw + 1"] (torch's weight flattened, the bias
          last), stored (pack.py, dwconv2d_tm_c64_weights): row 0 the bias
          (both halves), then nb blocks of kh kwu rows, kwu = kw + sw - 1,
          and one zero row. Block b serves the b-th pair that runs the edge
          setup E (pair 0; pair 1 after a left edge; every pair from jr on):
          row 1 + b kh kwu + dh kwu + u, lane c = w[c, dh, u] (u < kw), lane
          64 + c = w[c, dh, u + 1 - sw], each ZERO where its pixel's column
          c0 + u (+ 1) is outside the image. That zero is what keeps the pad
          pixel's junk, the clipped rows' stale ring slots and the next image
          row out of the sum. The pairs between use the last E block.

    MAPPING: output pair j of row ho (pixels 2j, 2j + 1) is one R_ACC row:
    the bias (R0, MULT.VE .FIRST), then per kernel row in range: load the x
    rows r0 .. r0 + NR - 1 (r0 = j sw - ceil(pw / 2), NR = (par + kwu) // 2
    + 1 <= 4, par = pw % 2; rows outside the image row clipped) into ring
    slots 0 .. NR - 1, then kwu MULT.RC.VV: ring window 64 (par + u) (low
    half pixel c0 + u, high half pixel c0 + u + 1, c0 = 2 j sw - pw) times
    the weight row (R1).

    WORDS per pair, nkh kernel rows in range, n x rows a kernel row:
      ST (store; next pair; its block's first weight) + S1 (bias seed,
      first x row) + nkh (n + kwu): D (next kernel row's first x row, or one
      speculative), X n - 1, W kwu.
      An E pair replaces S1 by E: 5 + 2 [left] + 2 hi (hi rows clipped).
    CYCLES = 5 + act + SUM over output rows (4 + khmin + [bottom clipped]
             + SUM over pairs (start + nkh (n + kwu) + 1))
             + 2 (start: 1, or 5 + 2 lo + 2 hi on E pairs;
             test_dwconv2d_tm_c64 pins it exactly).
    3 x 3 s1 interior: 20 words a pair against dwconv2d_tm's 58 for the same
    two pixels (2.9x); 5 x 5 s1: 42 against 128 (3.0x).
    SLOT FLOOR: LOAD (n + kwu a kernel row), which the program meets in the
    kernel-row loop; MULT is busy kwu of n + kwu (50% at 3 x 3).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 wb, CR4 y, CR5 (.L w2, .H sw), CR6
    (.L -w2, .H kwu), CR7 (.L sh w2, .H the last row's vrow), CR8 (.L NR - 1
    + (kh - 1) w2, .H pr0), CR9 (.L (h_in - kh) w2, .H 1 - blk), CR10 (.L
    blk, .H prt), CR11 (.L pre, .H w2 - NR), CR12 (.L w2 - NR + 1, .H 128
    (NR - 2)), CR13 (.L 64 par - 64, .H 64 (par + kwu - 2)), CR14 (.L -128,
    .H vrow0 - sh w2), CR15 (.L DS, .H act). QF = CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = cr.mode ~ ".L" %}
{%- set MODE = cr.mode ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set P = cr.a ~ ".L" %}
{%- set SW = cr.a ~ ".H" %}
{%- set NEGP = cr.b ~ ".L" %}
{%- set KWU = cr.b ~ ".H" %}
{%- set SHP = cr.c ~ ".L" %}
{%- set VRL = cr.c ~ ".H" %}
{%- set XLV0 = cr.d ~ ".L" %}
{%- set PR0 = cr.d ~ ".H" %}
{%- set BOT = cr.e ~ ".L" %}
{%- set WPI0 = cr.e ~ ".H" %}
{%- set BLK = cr.f ~ ".L" %}
{%- set PRT = cr.f ~ ".H" %}
{%- set PRE = cr.g ~ ".L" %}
{%- set HIT = cr.g ~ ".H" %}
{%- set XJI = cr.h ~ ".L" %}
{%- set XSLI = cr.h ~ ".H" %}
{%- set RI0 = cr.i ~ ".L" %}
{%- set RL = cr.i ~ ".H" %}
{%- set M128 = cr.j ~ ".L" %}
{%- set VR0M = cr.j ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R0 window, mask shift -#}
{%- set xr = "LR1" %}      {#- x row; mode scratch -#}
{%- set xs = "LR2" %}      {#- ring slot of the x row -#}
{%- set ri = "LR3" %}      {#- ring window; hi count in E -#}
{%- set wp = "LR4" %}      {#- weight row -#}
{%- set xlim = "LR5" %}    {#- the pair's last x row; bottom excess in R -#}
{%- set xs0 = "LR6" %}     {#- the pair's first slot: 128 lo -#}
{%- set xj = "LR7" %}      {#- last x row -> next kernel row's first: w2 - n + 1 -#}
{%- set xsl = "LR8" %}     {#- X loop bound: 128 (lo + n - 2) -#}
{%- set yp = "LR9" %}      {#- y row -#}
{%- set wpi = "LR10" %}    {#- the block's first weight row (+ top clip) -#}
{%- set pr = "LR11" %}     {#- r0, the pair's first x row in the image row -#}
{%- set rf = "LR12" %}     {#- the first kernel row in range's x row 0 -#}
{%- set xlv = "LR13" %}    {#- xlim - pr for an unclipped pair -#}
{%- set prt = "LR14" %}    {#- run E after the pair whose r0 >= prt -#}
{%- set vrow = "LR15" %}   {#- hlo w2 -#}

{%- macro body(c) %}
{%- if c == 0 %}
{%- set store = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- elif c == 1 %}
{%- set store = "ACTIVATE.QUANTIZE relu " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- else %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y ~ " " ~ yp %}
{%- endif %}
x_{{c}}:
    INC {{xr}} 1 ; INC {{xs}} 128 ; SET {{ri}} {{RI0}} ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{xs}} ;
    BLT.S {{xs}} {{xsl}} x_{{c}} ;;
w_{{c}}:
    INC {{wp}} 1 ; INC {{ri}} 64 ;
    LD.MULT R1 {{wp}} {{cr.wb}} ;
    MULT.RC.VV {{ri}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{ri}} {{RL}} w_{{c}} ;;
{#- D: the next kernel row's first x row (speculative after the last) #}
    ADD {{xr}} {{xr}} {{xj}} ; ADD {{xs}} {{xs0}} CR0 ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{xs}} ;
    BLT.S {{xr}} {{xlim}} x_{{c}} ;;
{#- ST: store the pair; the next pair's first weight row #}
    ADD {{pr}} {{pr}} {{SW}} ; INC {{yp}} 1 ; ADD {{wp}} {{wpi}} CR0 ;
    LD.MULT R1 {{wpi}} {{cr.wb}} ;
    {{ store }} ;
    BGE.S {{pr}} {{prt}} e0_{{c}} ;;
    ADD {{xr}} {{pr}} {{rf}} ; ADD {{xs}} {{xs0}} CR0 ; ADD {{xlim}} {{pr}} {{xlv}} ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{xs}} ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    B x_{{c}} ;;
{#- E: an edge pair's clipping and weight block; the row end #}
e0_{{c}}:
    SET {{xs0}} CR0 ; SET {{xj}} {{XJI}} ; SET {{prt}} {{PRT}} ;
    BGE.S {{pr}} {{PRE}} rs_{{c}} ;;
    SUB {{ri}} {{pr}} {{HIT}} ; ADD {{wpi}} {{wpi}} {{BLK}} ; SET {{xsl}} {{XSLI}} ;;
    ADD {{xlim}} {{pr}} {{xlv}} ; ADD {{xr}} {{pr}} {{rf}} ;
    LD.MULT R1 {{wpi}} {{cr.wb}} ;
    BGE.S {{pr}} CR0 e2_{{c}} ;;
    INC {{xs0}} 128 ; INC {{xj}} 1 ; ADD {{prt}} {{pr}} CR0 ;;
    INC {{xr}} 1 ;;
e2_{{c}}:
    BLE.S {{ri}} CR0 e3_{{c}} ;;
eh_{{c}}:
    ADD {{xsl}} {{xsl}} {{M128}} ; INC {{xj}} 1 ; SUB {{xlim}} {{xlim}} CR1 ;;
    SUB {{ri}} {{ri}} CR1 ;
    BGT.S {{ri}} CR1 eh_{{c}} ;;
e3_{{c}}:
    ADD {{wp}} {{wpi}} CR0 ; ADD {{xs}} {{xs0}} CR0 ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{xs}} ;
    MULT.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    B x_{{c}} ;;
{#- the next output row: its first kernel row in range, top / bottom clip #}
rs_{{c}}:
    ADD {{vrow}} {{vrow}} {{SHP}} ;
    BGE.S {{vrow}} {{VRL}} done ;;
    ADD {{rf}} {{vrow}} CR0 ; SET {{wpi}} {{WPI0}} ; SUB {{xlim}} {{vrow}} {{BOT}} ;
    BGE.S {{vrow}} CR0 r2_{{c}} ;;
top_{{c}}:
    ADD {{rf}} {{rf}} {{P}} ; ADD {{wpi}} {{wpi}} {{KWU}} ;
    BLT.S {{rf}} {{NEGP}} top_{{c}} ;;
r2_{{c}}:
    ADD {{xlv}} {{vrow}} {{XLV0}} ; SET {{pr}} {{PR0}} ;
    BLE.S {{xlim}} CR0 e0_{{c}} ;;
    SUB {{xlv}} {{xlv}} {{xlim}} ; B e0_{{c}} ;;
{%- endmacro %}

{#- the ring starts finite (row 0): a clipped slot is weighted 0, never NaN #}
    SET {{zero}} CR0 ; SET {{vrow}} {{VR0M}} ; SET {{xs}} CR0 ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{xs}} ;;
    INC {{xs}} 128 ; SET {{xr}} {{MODE}} ; SUB {{yp}} {{zero}} CR1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{xs}} ;;
    INC {{xs}} 128 ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{xs}} ;;
    INC {{xs}} 128 ;
    LD.MULT.CYCLIC {{zero}} {{cr.wb}} {{xs}} ;;
    DEC {{xr}} 1 ;
    LD.MULT R0 {{zero}} {{cr.wb}} ;
    BEQ {{xr}} CR0 rs_0 ;;
    DEC {{xr}} 1 ; BEQ {{xr}} CR0 rs_1 ;;
    B rs_2 ;;
{%- for c in range(3) %}
{{ body(c) }}
{%- endfor %}
done:
    HALT ;;
