{#- ==========================================================================
    cm_tm_convert_bf.asm -- cm_tm_convert by a butterfly transpose, FP32: to_cm = 0: y[i, j, c] = x[c, i, j] (cm -> tm, the pad ring dropped); to_cm = 1: y[c, i, j] = x[i, j, c] (tm -> cm, the pad ring stored zero). Stride 1 only (cm_tm_convert keeps stride 2)

    LAYOUT as cm_tm_convert (pack.py "cm_plane"): channel c is nb rows,
    pixel (i, j) at plane element q = (i + pad) pitch + pad + j, pitch = w +
    pad; tm pixel p = i w + j is ct rows, row p ct + t, zero past C.

    BUTTERFLY: per 128-channel tile (n channels, C2 = the power of 2 >= n,
    at least 8, k = log2 C2) the C2 x 128 blocks of every plane block are
    transposed in k swap stages on ws, row (tb +) r nb + blk. Stage i swaps
    row bit i with lane bit i: rows A (bit i of r = 0) and B = A + m nb,
    m = 2^i, become
      A' = A on lanes with bit i = 0 (R_MASK slot 0) + B shifted up m (slot 1)
      B' = A shifted down m (slot 0)              + B on lanes with bit i = 1
    four MULT.RC.VE windows (0, 128 - m, m, 128) of R_CYCLIC = A | B, two
    stores: 2 words a row a stage. After the k stages ws row (r, blk) holds
    pixel q = 128 blk + r + C2 g at lanes C2 g .. C2 g + C2 - 1.
    cm -> tm: the top stage (i = k - 1) reads x (B rows past n reread A:
    their lanes are masked at the end), k - 1 stages, then EMIT: one word a
    real pixel (ws row loaded one word ahead, the window at C2 g, R_MASK
    slot 0 = lanes < n), in segments that break at image row ends and every
    C2 pixels.
    tm -> cm: PAD COPY (x -> tp, the plane order, one word a q, pad rows
    stored zero), GATHER (tp -> ws: G = 128 / C2 rows a ws row, MULT.VE of
    R0 = z | R1 = the tp row at 128 - C2 g), k - 1 stages, the top stage
    writing y (channels past n not stored).

    CYCLES: walk.py replays this program word by word (test_cm_tm_convert_bf
    pins it against the emulator). Roughly, per tile and per plane block:
    2 C2 (k - 1) + 2 C2 + the tm side, 1 word a pixel (emit) or 2 words a
    plane element (pad copy + gather).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 y, CR4 z, CR5 ws, CR6 tp (to_cm),
    CR7 bm (R_MASK rows: 0 all lanes, 1 lanes < n of the last tile, 2 + i
    stage i), CR8 = (nb | pad nb), CR9 = (ct | pad), CR10 = (q0 | pad + w -
    1), CR11 = (h | to_cm), CR12 = (n - C2 / 2) nb of the last tile, CR13 =
    q0 nb, CR14 = (C2 of the last tile | w - 1). CR15.L = the default DS.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set X = cr.x_tm if to_cm else cr.x_cm %}
{%- set Y = cr.y_cm if to_cm else cr.y_tm %}
{%- set TP = cr.tp if to_cm else cr.tp_none %}
{%- set WS = cr.ws %}
{%- set BM = cr.bm %}
{%- set DQ = "CR15.L CR0.L" %}
{%- macro MV(rc, slot) %}MULT.RC.VE {{ rc }} CR1 {{ slot }} LR0 {{ DQ }}{% endmacro %}
{%- macro ST(tab, ptr) %}ACTIVATE.QUANTIZE identity {{ DQ }} {{ tab }} {{ ptr }}{% endmacro %}
{#- LR15 = 128, LR14 = t, LR13 = tb (the tile's first ws / y row), LR12 = tbe = tb + C2 nb.
    Stages: LR11 M = m nb, LR10 m, LR9 128 - m, LR8 the mask row, LR7 a, LR6 b, LR5 the next b,
    LR4 the run end, LR3 2 M (x top: the x row of B; y top: the store row), LR2 the stage's last
    run end (x top: B's x offset), LR1 C2 nb (tops: tb + M). -#}
{%- macro PAIR(src, dst, lbl) %}
{{ lbl }}:
    SET LR6 LR5 ; {{ MV("LR0", 0) }} ; ACC.ADD.FIRST ;;
    {{ MV("LR9", 1) }} ; ACC.ADD ; {{ ST(dst, "LR7") }} ;;
    INC LR7 1 ; LD.MULT.CYCLIC LR7 {{ src }} LR0 ; {{ MV("LR10", 0) }} ; ACC.ADD.FIRST ;;
{%- endmacro %}
    SET LR0 CR0 ; SET LR15 CR0 ; SET LR14 CR0 ;;
    INC LR15 128 ; SET LR13 CR0 ; LD.MULT R0 LR0 {{ cr.z }} ;;
{#- ---------------------------------------------------------------- per tile: C2, m = C2 / 2, M, the top mask row -#}
tile:
    SET LR1 LR15 ; ADD LR2 LR14 CR1 ;;
    SET LR10 CR1 ; SET LR11 {{ cr.nbp }}.L ; SET LR8 CR1 ; BNE LR2 {{ cr.ctp }}.L tile_d ;;
    SET LR1 {{ cr.cw }}.L ;;
tile_d:
    ADD LR9 LR10 LR10 ; INC LR8 1 ;;
    BGE.S LR9 LR1 tile_e ;;
    SET LR10 LR9 ; ADD LR11 LR11 LR11 ; B tile_d ;;
tile_e:
    ADD LR12 LR13 LR11 ;;
    ADD LR12 LR12 LR11 ; BNE CR11.H CR0 cm_tile ;;
{#- ---------------------------------------------------------------- cm -> tm: the top stage, x -> ws -#}
    SUB LR9 LR15 LR10 ; SET LR7 LR13 ; ADD LR5 LR13 LR11 ; LD.MASK LR8 {{ BM }} ;;
    ADD LR4 LR13 LR11 ; ADD LR1 LR14 CR1 ; SET LR2 LR11 ; LD.MULT.CYCLIC LR7 {{ X }} LR0 ;;
    SET LR3 LR5 ; BNE LR1 {{ cr.ctp }}.L xt_full ;;
    ADD LR4 LR13 {{ cr.arl }} ;;
xt_full:
    ADD LR1 LR13 LR11 ; LD.MULT.CYCLIC LR3 {{ X }} LR15 ;;
{{- PAIR(X, WS, "xw0") }}
    ADD LR5 LR6 CR1 ; ADD LR3 LR7 LR2 ; LD.MULT.CYCLIC LR3 {{ X }} LR15 ; {{ MV("LR15", 1) }} ; ACC.ADD ; {{ ST(WS, "LR6") }} ; BLT.S LR7 LR4 xw0 ;;
    BGE.S LR7 LR1 gs_init ;;
    SET LR2 LR0 ; SET LR3 LR7 ; SET LR4 LR1 ; LD.MULT.CYCLIC LR3 {{ X }} LR15 ; B xw0 ;;
{#- ---------------------------------------------------------------- swap stages i = 0 .. k - 2, ws -> ws -#}
gs_init:
    SET LR10 CR1 ; SET LR11 {{ cr.nbp }}.L ; SET LR8 CR1 ;;
    SUB LR1 LR12 LR13 ;;
gst:
    SUB LR9 LR15 LR10 ; ADD LR3 LR11 LR11 ; INC LR8 1 ;;
    SUB LR7 LR13 LR11 ; SUB LR4 LR13 LR11 ; SUB LR2 LR12 LR11 ; LD.MASK LR8 {{ BM }} ; B go0 ;;
{{- PAIR(WS, WS, "gw0") }}
    ADD LR5 LR6 CR1 ; LD.MULT.CYCLIC LR5 {{ WS }} LR15 ; {{ MV("LR15", 1) }} ; ACC.ADD ; {{ ST(WS, "LR6") }} ; BLT.S LR7 LR4 gw0 ;;
go0:
    ADD LR7 LR7 LR11 ; ADD LR5 LR7 LR3 ; ADD LR4 LR4 LR3 ; BGE.S LR7 LR2 gs_next ;;
    LD.MULT.CYCLIC LR7 {{ WS }} LR0 ;;
    LD.MULT.CYCLIC LR5 {{ WS }} LR15 ; B gw0 ;;
gs_next:
    ADD LR10 LR10 LR10 ; ADD LR11 LR11 LR11 ; ADD LR3 LR3 LR3 ;;
    BLT.S LR3 LR1 gst ;;
    BNE CR11.H CR0 ytop ;;
{#- ---------------------------------------------------------------- cm -> tm: emit, ws -> y, one word a pixel.
    LR10 C2, LR11 C2 nb, LR9 C2 - 1, LR7 the ws row, LR6 y (pre-offset -ct), LR5 r = q mod C2,
    LR4 the r of the image row's last pixel, LR3 the segment's last r, LR2 the window C2 g, LR1 rows left -#}
{%- set PX = "ADD LR7 LR7 " ~ cr.nbp ~ ".L ; ADD LR6 LR6 " ~ cr.ctp ~ ".L ; INC LR5 1 ; LD.MULT.CYCLIC LR7 " ~ WS ~ " LR0 ; " ~ MV("LR2", 0) ~ " ; ACC.ADD.FIRST ; " ~ ST(Y, "LR6") %}
    ADD LR10 LR10 LR10 ; SUB LR11 LR12 LR13 ; ADD LR2 LR14 CR1 ;;
    SET LR8 LR0 ; SUB LR9 LR10 CR1 ; BNE LR2 {{ cr.ctp }}.L em_m ;;
    SET LR8 CR1 ;;
em_m:
    LD.MASK LR8 {{ BM }} ; SET LR5 {{ cr.qw }}.L ; ADD LR7 LR13 {{ cr.q0nb }} ; SUB LR6 LR14 {{ cr.ctp }}.L ;;
    SET LR2 LR0 ; ADD LR4 LR5 {{ cr.cw }}.H ; SET LR1 CR11.L ;;
en0:
    BLT.S LR5 LR10 eok ;;
    SUB LR5 LR5 LR10 ; SUB LR7 LR7 LR11 ; ADD LR2 LR2 LR10 ;;
    SUB LR4 LR4 LR10 ; BNE LR2 LR15 en0 ;;
    SET LR2 LR0 ; INC LR7 1 ; B en0 ;;
pxr:
    {{ PX }} ; BLT.S LR5 LR3 pxr ;;
    ADD LR5 LR5 {{ cr.ctp }}.H ; ADD LR7 LR7 {{ cr.nbp }}.H ; ADD LR4 LR5 {{ cr.qw }}.H ; BEQ LR1 CR1 tdone ;;
    DEC LR1 1 ; BGE.S LR5 LR10 g1 ;;
eok:
    SET LR3 LR4 ; LD.MULT.CYCLIC LR7 {{ WS }} LR0 ; BLT.S LR4 LR10 pxr ;;
    SET LR3 LR9 ;;
pxg:
    {{ PX }} ; BLT.S LR5 LR3 pxg ;;
g1:
    SUB LR5 LR5 LR10 ; SUB LR7 LR7 LR11 ; ADD LR2 LR2 LR10 ;;
    SUB LR4 LR4 LR10 ; BNE LR2 LR15 eok ;;
    SET LR2 LR0 ; INC LR7 1 ; B eok ;;
{#- ---------------------------------------------------------------- tm -> cm: pad copy, x -> tp.
    LR10 C2, LR11 128 nb - 2, LR9 the row's last q - 1, LR8 the mask row, LR7 q (pre-offset -1),
    LR6 the x row, LR5 the zero run's last q - 1, LR4 pad - 1, LR3 rows left -#}
{%- set ZERO = "INC LR7 1 ; MULT.VE LR0 CR1 7 LR0 " ~ DQ ~ " ; ACC.ADD.FIRST ; " ~ ST(TP, "LR7") %}
cm_tile:
    ADD LR10 LR10 LR10 ; ADD LR2 LR14 CR1 ; SET LR6 LR14 ;;
    SET LR8 LR0 ; SUB LR7 LR0 CR1 ; BNE LR2 {{ cr.ctp }}.L pc_m ;;
    SET LR8 CR1 ;;
pc_m:
    LD.MASK LR8 {{ BM }} ; SET LR11 {{ cr.nbp }}.L ; SET LR3 CR11.L ; SET LR4 {{ cr.ctp }}.H ;;
    LD.MULT.CYCLIC LR6 {{ X }} LR0 ; ADD LR11 LR11 LR11 ; DEC LR4 1 ; SET LR5 {{ cr.qw }}.L ;;
    ADD LR11 LR11 LR11 ; DEC LR5 2 ;;
    ADD LR11 LR11 LR11 ;;
    ADD LR11 LR11 LR11 ;;
    ADD LR11 LR11 LR11 ;;
    ADD LR11 LR11 LR11 ;;
    ADD LR11 LR11 LR11 ;;
    DEC LR11 2 ; BEQ {{ cr.ctp }}.H CR0 prow ;;
zh:
    {{ ZERO }} ; BLT.S LR7 LR5 zh ;;
prow:
    ADD LR9 LR7 {{ cr.cw }}.H ;;
cl:
    INC LR7 1 ; ADD LR6 LR6 {{ cr.ctp }}.L ; LD.MULT.CYCLIC LR6 {{ X }} LR0 ; {{ MV("LR0", 0) }} ; ACC.ADD.FIRST ; {{ ST(TP, "LR7") }} ; BLT.S LR7 LR9 cl ;;
    ADD LR5 LR7 LR4 ; BEQ LR3 CR1 ptail ;;
    DEC LR3 1 ; BEQ {{ cr.ctp }}.H CR0 prow ;;
zg:
    {{ ZERO }} ; BLT.S LR7 LR5 zg ;;
    ADD LR9 LR7 {{ cr.cw }}.H ; B cl ;;
ptail:
    SET LR5 LR11 ; BLT.S LR11 LR7 gather ;;
zt:
    {{ ZERO }} ; BLT.S LR7 LR5 zt ;;
{#- ---------------------------------------------------------------- tm -> cm: gather, tp -> ws.
    G >= 2: LR7 the tp row, LR6 C2 g, LR5 128 - C2 g, LR4 the ws row (pre-offset -1), LR3 the run's
    last ws row, LR2 r, LR1 128 - C2. G = 1: LR7 q, LR4 the ws row (pre-offset -nb), LR3 the
    block's last q, LR11 128 nb, LR9 128 nb - 1 -#}
gather:
    SUB LR1 LR15 LR10 ; SET LR2 LR0 ; SUB LR4 LR13 CR1 ;;
    ADD LR3 LR13 {{ cr.nbp }}.L ; SET LR7 LR0 ; BEQ LR10 LR15 gcopy ;;
    DEC LR3 1 ; LD.MULT R1 LR7 {{ TP }} ; B gF ;;
gL:
    ADD LR7 LR7 LR10 ; INC.MODP2 LR6 LR10 7 ; SUB LR5 LR15 LR6 ; LD.MULT R1 LR7 {{ TP }} ; MULT.VE LR5 CR1 7 LR0 {{ DQ }} ; ACC.ADD ; {{ ST(WS, "LR4") }} ; BLT.S LR6 LR1 gL ;;
gF:
    ADD LR7 LR7 LR10 ; SET LR6 LR10 ; INC LR4 1 ; LD.MULT R1 LR7 {{ TP }} ; MULT.VE LR15 CR1 7 LR0 {{ DQ }} ; ACC.ADD.FIRST ; BLT.S LR4 LR3 gL ;;
    INC LR2 1 ; ADD LR3 LR3 {{ cr.nbp }}.L ; DEC LR4 1 ;;
    SET LR7 LR2 ; LD.MULT R1 LR7 {{ TP }} ; BLT.S LR2 LR10 gF ;;
    B gs_init ;;
gcopy:
    SUB LR11 LR12 LR13 ; SET LR7 LR0 ; SUB LR4 LR13 {{ cr.nbp }}.L ;;
    SUB LR3 LR15 CR1 ; SUB LR9 LR11 CR1 ; LD.MULT.CYCLIC LR7 {{ TP }} LR0 ;;
gcl:
    INC LR7 1 ; ADD LR4 LR4 {{ cr.nbp }}.L ; LD.MULT.CYCLIC LR7 {{ TP }} LR0 ; {{ MV("LR0", 7) }} ; ACC.ADD.FIRST ; {{ ST(WS, "LR4") }} ; BLT.S LR7 LR3 gcl ;;
    SUB LR4 LR4 LR9 ; ADD LR3 LR3 LR15 ; BLT.S LR7 LR11 gcl ;;
    B gs_init ;;
{#- ---------------------------------------------------------------- tm -> cm: the top stage, ws -> y -#}
ytop:
    SUB LR9 LR15 LR10 ; INC LR8 1 ; SET LR7 LR13 ;;
    ADD LR5 LR13 LR11 ; ADD LR4 LR13 LR11 ; ADD LR1 LR14 CR1 ; LD.MASK LR8 {{ BM }} ;;
    LD.MULT.CYCLIC LR7 {{ WS }} LR0 ; BNE LR1 {{ cr.ctp }}.L yt_full ;;
    ADD LR4 LR13 {{ cr.arl }} ;;
yt_full:
    ADD LR1 LR13 LR11 ; LD.MULT.CYCLIC LR5 {{ WS }} LR15 ;;
{{- PAIR(WS, Y, "yw0") }}
    ADD LR5 LR6 CR1 ; LD.MULT.CYCLIC LR5 {{ WS }} LR15 ; {{ MV("LR15", 1) }} ; ACC.ADD ; {{ ST(Y, "LR6") }} ; BLT.S LR7 LR4 yw0 ;;
    BGE.S LR7 LR1 tdone ;;
    SET LR6 LR5 ; SUB LR3 LR7 CR1 ; SET LR4 LR1 ;;
yh0:
    INC LR7 1 ; LD.MULT.CYCLIC LR7 {{ WS }} LR0 ; {{ MV("LR0", 0) }} ; ACC.ADD.FIRST ;;
    INC LR6 1 ; INC LR3 1 ; LD.MULT.CYCLIC LR6 {{ WS }} LR15 ; {{ MV("LR9", 1) }} ; ACC.ADD ; {{ ST(Y, "LR3") }} ; BLT.S LR7 LR4 yh0 ;;
tdone:
    INC LR14 1 ; SET LR13 LR12 ;;
    BLT.S LR14 {{ cr.ctp }}.L tile ;;
    HALT ;;
