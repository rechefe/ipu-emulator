{#- ==========================================================================
    cm_tm_convert.asm -- relayout between the cm plane and token-major rows, FP32: to_cm = 0: y[i, j, c] = x[c, s i, s j] (cm -> tm, the pad ring dropped, s = stride 1 or 2); to_cm = 1: y[c, i, j] = x[i, j, c] (tm -> cm, the pad ring stored zero)

    The glue between the channel-major MBConv kernels (pwconv2d_cm,
    dwconv2d_cm) and the token-major ones (conv2d_tm, dwconv2d_tm, gemm_tm).
    Stride 2 decimates while it converts, so a stride-2 depthwise layer can
    run as the stride-1 dwconv2d_cm followed by this kernel.

    LAYOUT cm plane (pack.py "cm_plane", pwconv2d_cm's): channel c is nb
    rows, pixel (i, j) at element q = (i + pad) pitch + pad + j of its block,
    pitch = w + pad, zero elsewhere. tm: pixel p = i w + j is ct =
    ceil(C / 128) rows, row p ct + t holding channels 128 t .. in its lanes,
    zero past C. z is one zero row (scratch), R0 for the whole run: every
    R_ACC seed is MULT.VE R0 x 1.0 = +0.

    TRANSPOSE: the ISA has no gather, and every MULT / ACC op is
    lane-preserving except AGG (MULT_RES -> one R_ACC lane), ACC.RESHAPE
    (8 lanes) and the R_CYCLIC window (a rotation that mixes at most two
    rows). Each output row draws ONE element from each of its source rows
    (C channel rows for a tm row, up to 128 pixel rows for a cm row), so a
    single-pass transpose moves one element a MULT: MULT.RC.VE picks
    R_CYCLIC[rc] into lane 0, AGG.SUM.FIRST (DS valid 1) writes it to R_ACC
    lane LR % 128. LOAD is equally bound: 6 resident rows against C (or 128)
    sources a row. So the floor of this scheme is 1 cycle an element; the
    kernel reaches it in its inner loops (one word an element, the store and
    the next row's load overlapped).

    cm -> tm (per 128-channel tile t, per output pixel): words E2, CL x
    (n - 2), E1 = n, n = channels in the tile (>= 3). The pixel's channel
    rows c nb + b stream through R_CYCLIC slot 0 (load one word ahead), the
    pixel's lane l is the MULT rc; E1 stores R_ACC (lanes past n are the
    tile seed's zeros) and loads the next pixel's first row. A segment is a
    run of output pixels in one 128-element block and one image row; a
    segment break costs 3 words (block crossing) or 4 (row end) + the
    block normalisation of the new row.
    tm -> cm (per channel, per segment): one word a real pixel (the pixel
    rows p ct + c // 128 stream through slot 0, rc = c % 128, AGG lane = the
    plane position q); a block is seeded zero, so the pad ring costs only
    the 2 words of a block store, plus 1 - 3 words a segment break.

    CYCLES: walk.py replays this program's control flow word by word
    (test_cm_tm_convert pins it against the emulator). Roughly
    cm -> tm  C ho wo + 3 (ho + crossings) per tile;
    tm -> cm  C (h w + 2 nb + 4 h + crossings).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 y, CR4 z, CR5 nb, CR6 ct, CR7 =
    (s pitch | q0), CR8 = (s (wo - 1) | s - 128), CR9 = (C | pad), CR10 =
    (s | 1 - s), CR11 = (ds(1) | to_cm), CR12 128 nb, CR13 the last output
    pixel's q, CR14 ho wo ct - 1. CR15.L = the default DS, QF CR0.L.
    The program sets every LR it reads; R_ACC is seeded from R0 = z.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set X = cr.x_tm if to_cm else cr.x_cm %}
{%- set Y = cr.y_cm if to_cm else cr.y_tm %}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set DS1 = "CR11.L" %}
{%- set c128 = "LR14" %}
{%- set SEED = "MULT.VE LR0 CR1 0 LR0 " ~ DS ~ " " ~ QF ~ " ; ACC.ADD.FIRST" %}
{#- cm -> tm registers -#}
{%- set l = "LR1" %}       {#- lane of the pixel (MULT rc) -#}
{%- set b = "LR2" %}       {#- its block -#}
{%- set p = "LR3" %}       {#- x row loaded -#}
{%- set ch = "LR4" %}      {#- AGG lane (channel) -#}
{%- set yp = "LR5" %}      {#- y row, pre-offset -ct -#}
{%- set qb = "LR6" %}      {#- 128 b -#}
{%- set qr = "LR7" %}      {#- q of the output row's first pixel -#}
{%- set qe = "LR8" %}      {#- q of its last pixel -#}
{%- set lim = "LR9" %}     {#- E1 continues while l < lim -#}
{%- set tb = "LR10" %}     {#- the tile's first x row, 128 t nb -#}
{%- set cs = "LR11" %}     {#- the tile's first channel -#}
{%- set bnd = "LR12" %}    {#- CL bound: tile end - 3 -#}
{%- set d = "LR13" %}      {#- qe - qb -#}
{#- tm -> cm registers -#}
{%- set lc = "LR1" %}      {#- c % 128 (MULT rc) -#}
{%- set sp = "LR2" %}      {#- x row loaded: p ct + c // 128 -#}
{%- set q = "LR3" %}       {#- plane position (AGG lane), pre-offset -1 -#}
{%- set bem = "LR4" %}     {#- last element of the block -#}
{%- set rem = "LR5" %}     {#- q of the row's last pixel -#}
{%- set lm = "LR6" %}      {#- px continues while q < lm -#}
{%- set yc = "LR7" %}      {#- y row, pre-offset -1 -#}
{%- set c = "LR8" %}       {#- channel -#}
{%- set toff = "LR9" %}    {#- c // 128 -#}
{%- set PICK = "MULT.RC.VE LR1 CR1 0 LR0 " ~ DS ~ " " ~ QF %}  {#- rc = l (cm -> tm) or lc (tm -> cm), both LR1 -#}
{%- set STORE = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ Y %}
    SET LR0 CR0 ; SET {{c128}} CR0 ; SET {{cs}} CR0 ; LD.MULT R0 LR0 {{cr.z}} ;;
    INC {{c128}} 128 ; SET {{tb}} CR0 ; SUB {{yp}} LR0 CR6 ; BNE CR11.H CR0 to_cm ;;
{#- ---------------------------------------------------------------- cm -> tm -#}
tile:
    ADD {{bnd}} {{cs}} {{c128}} ; SET {{qr}} CR7.H ; SET {{qb}} CR0 ;;
    SET {{b}} CR0 ; {{SEED}} ; BLT.S {{bnd}} CR9.L tile_b ;;
    SET {{bnd}} CR9.L ;;
tile_b:
    DEC {{bnd}} 3 ; ADD {{qe}} {{qr}} CR8.L ; SUB {{l}} {{qr}} {{qb}} ;;
norm:
    SUB {{d}} {{qe}} {{qb}} ; BLT.S {{l}} {{c128}} seg_d ;;
    ADD {{qb}} {{qb}} {{c128}} ; INC {{b}} 1 ; SUB {{l}} {{l}} {{c128}} ; B norm ;;
seg:
    SUB {{d}} {{qe}} {{qb}} ;;
seg_d:
    BLT.S {{d}} {{c128}} seg_b ;;
    SUB {{d}} {{c128}} CR1 ;;
seg_b:
    ADD {{lim}} {{d}} CR10.H ; ADD {{p}} {{tb}} {{b}} ; SUB {{l}} {{l}} CR10.L ; LD.MULT.CYCLIC {{p}} {{X}} LR0 ;;
e2:
    ADD {{l}} {{l}} CR10.L ; SET {{ch}} {{cs}} ; ADD {{p}} {{p}} CR5 ; LD.MULT.CYCLIC {{p}} {{X}} LR0 ;
    {{PICK}} ; AGG.SUM.FIRST {{ch}} {{DS1}} ;;
cl:
    INC {{ch}} 1 ; ADD {{p}} {{p}} CR5 ; SUB {{d}} {{qe}} {{qb}} ; LD.MULT.CYCLIC {{p}} {{X}} LR0 ;
    {{PICK}} ; AGG.SUM.FIRST {{ch}} {{DS1}} ; BLT.S {{ch}} {{bnd}} cl ;;
    INC {{ch}} 1 ; ADD {{p}} {{tb}} {{b}} ; ADD {{yp}} {{yp}} CR6 ; LD.MULT.CYCLIC {{p}} {{X}} LR0 ;
    {{PICK}} ; AGG.SUM.FIRST {{ch}} {{DS1}} ; {{STORE}} {{yp}} ; BLT.S {{l}} {{lim}} e2 ;;
    BNE {{l}} {{d}} blk ;;
    BEQ {{qe}} CR13 tile_end ;;
    ADD {{qr}} {{qr}} CR7.L ;;
    ADD {{qe}} {{qr}} CR8.L ; SUB {{l}} {{qr}} {{qb}} ; B norm ;;
blk:
    ADD {{qb}} {{qb}} {{c128}} ; INC {{b}} 1 ; ADD {{l}} {{l}} CR8.H ; B seg ;;
tile_end:
    SUB {{yp}} {{yp}} CR14 ; ADD {{cs}} {{cs}} {{c128}} ; ADD {{tb}} {{tb}} CR12 ;;
    BLT.S {{cs}} CR9.L tile ;;
    HALT ;;
{#- ---------------------------------------------------------------- tm -> cm -#}
to_cm:
    SET {{c}} CR0 ; SET {{lc}} CR0 ; SET {{toff}} CR0 ;;
    SUB {{yc}} LR0 CR1 ;;
chan:
    SET {{q}} CR7.H ; SUB {{bem}} {{c128}} CR1 ; ADD {{sp}} {{toff}} CR0 ; LD.MULT.CYCLIC {{sp}} {{X}} LR0 ; {{SEED}} ;;
    DEC {{q}} 1 ; ADD {{rem}} {{q}} CR8.L ;;
gap:
    BLT.S {{q}} {{bem}} cseg ;;
    ADD {{yc}} {{yc}} CR1 ; ADD {{bem}} {{bem}} {{c128}} ; {{STORE}} {{yc}} ;;
    {{SEED}} ; B gap ;;
cseg:
    SUB {{lm}} {{rem}} CR1 ; BLT.S {{rem}} {{bem}} px ;;
    SUB {{lm}} {{bem}} CR1 ;;
px:
    INC {{q}} 1 ; ADD {{sp}} {{sp}} CR6 ; LD.MULT.CYCLIC {{sp}} {{X}} LR0 ;
    {{PICK}} ; AGG.SUM.FIRST {{q}} {{DS1}} ; BLT.S {{q}} {{lm}} px ;;
    BNE {{q}} {{bem}} tr_row ;;
    ADD {{yc}} {{yc}} CR1 ; ADD {{bem}} {{bem}} {{c128}} ; {{STORE}} {{yc}} ;;
    {{SEED}} ; BNE {{q}} {{rem}} cseg ;;
tr_row:
    BEQ {{rem}} CR13 fin ;;
    ADD {{q}} {{q}} CR9.H ; ADD {{rem}} {{rem}} CR7.L ; B gap ;;
fin:
    BGE.S {{bem}} CR12 nextc ;;
    ADD {{yc}} {{yc}} CR1 ; ADD {{bem}} {{bem}} {{c128}} ; {{STORE}} {{yc}} ;;
    {{SEED}} ; B fin ;;
nextc:
    INC {{c}} 1 ; INC {{lc}} 1 ;;
    BGE.S {{c}} CR9.L halt ;;
    BLT.S {{lc}} {{c128}} chan ;;
    SET {{lc}} CR0 ; INC {{toff}} 1 ; B chan ;;
halt:
    HALT ;;
