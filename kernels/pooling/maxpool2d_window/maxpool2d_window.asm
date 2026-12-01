{#- ==========================================================================
    maxpool2d_window.asm -- stride-1 KxK windowed max, FP32 wide-vector mode

    out[c, y, x] = max over dy, dx in [0, K) of pad(in)[c, y+dy-P, x+dx-P]

    with K odd and P = K//2, so the output is the same H x W as the input and
    every output is the maximum of the window CENTRED on it. That is
    SuperPoint's `simple_nms` pool (K = 2*nms_radius+1, so K = 9 at the default
    radius 4), and any other stride-1 local-maximum pool. kernel.toml's derived
    value centred refuses an even K and a padding other than K//2.

    K IS A RUN-TIME BOUND, NOT AN UNROLL: one assembled binary serves every
    window size (the unrolled maxpool2d_nms7/nms9 entries are faster).

    SEPARABLE, AND EVERY R_CYCLIC READ STARTS 0..3 PAST A SLOT (F-10):
      A MULT.RC.* window may start only within 3 of a multiple of 16 (the
      FPGA's rule, ADR 0008), so a row cannot be read at shifts 4..12 and the
      K horizontal taps cannot all be read from one loaded row once K > 4.
      The max is taken in two phases per channel instead:

      1. HORIZONTAL, once per padded input row (every row of the plane, each
         tile alike): H[i] = max over dx in [0, K) of row i shifted by dx.
         Let W_n be the max over a window of n. Reading W_n at shifts 0..3
         gives W_(n+3) (the four windows [s, s+n) overlap into [0, n+3)), so
         F = (K-1)//3 full passes take the row from W_1 to W_(1+3F), each
         stored to the scratch row tmp and loaded again; a last pass reads
         that at shifts 0, (e+1)//2 and e, with e = K-1-3F in 0..2 (three
         windows [s, s+n) whose union is [0, n+e) for any n >= 1), and
         stores W_K into the scratch plane H. (With F = 0 the last pass reads
         the input row itself; with K = 1 it is a copy.)

      2. VERTICAL, per output tile: out[y, t] = max over dy of H[y+dy, t],
         every tap at shift 0. Row y is read once as ACC.MAX.FIRST and again
         by the dy loop (a maximum does not change by taking an element
         twice), so the loop runs K >= 1 times with no guard and no seed row.

    HALO TILING (what makes the horizontal shift work at a tile edge):
      A spatial row is cut into tiles of TC = 128 - (K-1) output columns, each
      stored as one 128-element XMEM row:

        element e of tile t = input column (t*TC + e - P)

      Output lane j (0..TC-1) is column t*TC + j and reads elements j..j+K-1
      <= 127 of its own tile row. Each pass keeps that: W_n at lane j uses
      elements up to j+n-1, so the lanes past 127-(n-1) hold values of no
      column (the next slot's) and no valid lane reads them. Columns outside
      the image are stored as -FLT_MAX, which IS the window's border: the
      identity of a maximum can never win (../pack.py: halo_tiled lays the
      input out, tiled reads the output back).

    VERTICAL BORDER COSTS NOTHING:
      Each input plane carries P rows of -FLT_MAX above and below (the plane is
      H + 2P spatial rows), and H keeps that layout. Output row y then reads
      H rows y .. y+K-1 unconditionally.

    TIMING: R_CYCLIC's CONTENTS are read from the start-of-word snapshot, so a
    load needs one word before its first tap (the BEQ / BLT.S words below
    double as that word). A store (ACTIVATE.EXACT) is read back by the next
    word's load. BLT.S/BEQ read their registers from the start-of-word
    snapshot: every counter is incremented at least one word before its
    branch, so each compares its post-increment value.

    ABI (kernel.toml [abi]; CR0/CR1 are READ-ONLY hardware constants):
      CR0  = 0                        CR1  = 1  (-> 1.0 scalar; every +1)
      CR2  = INPUT_BASE   (rows)      CR3  = OUTPUT_BASE (rows)
      CR4  = TMP_ROW      (rows)      -- one scratch row: W_n between passes
      CR5  = TILES_PER_ROW -- tile-loop bound AND the row step between dy taps
      CR6  = IN_PLANE_STRIDE = (H + 2P) * TILES_PER_ROW (also H's rows)
      CR7  = HEIGHT (output rows == input rows)
      CR8  = CHANNELS                 CR9  = K   (dy bound)
      CR10 = H_BASE       (rows)      -- the scratch plane H, one channel's
      CR11 = F = (K-1)//3 (full horizontal passes)
      CR12 = e = K-1-3F   (the last pass's last shift)
      CR13 = (e+1)//2     (the last pass's middle shift)
      CR15.L = the default DS (ds(128)); CR14 = the QF

    LR uses 3 sub-slots; ";;" ends a VLIW word, ";" separates sub-instructions.
    Slot order within a word is LR -> LOAD -> MULT -> ACC -> AAQ -> AAQ_EXACT ->
    COND, so a load or a tap can share a word with the LR add that positions
    it (LR offsets and the rc index are read LIVE).
========================================================================== -#}

{%- set lr_zero  = "LR0"  -%}  {#- 0: mask_shift, slot-0 index, tmp offset -#}
{%- set lr_c     = "LR1"  -%}  {#- channel counter -#}
{%- set lr_out   = "LR2"  -%}  {#- running OUTPUT row counter (one row per store) -#}
{%- set lr_cbase = "LR3"  -%}  {#- first input row of this channel's plane -#}
{%- set lr_y     = "LR4"  -%}  {#- output spatial row -#}
{%- set lr_i     = "LR5"  -%}  {#- phase 1: plane row; phase 2: H row of row y, tile 0 -#}
{%- set lr_t     = "LR6"  -%}  {#- tile counter AND within-row row offset -#}
{%- set lr_addr  = "LR7"  -%}  {#- input / H row address -#}
{%- set lr_n     = "LR8"  -%}  {#- phase 1: full passes done; phase 2: dy taps done -#}
{%- set lr_rc    = "LR9"  -%}  {#- R_CYCLIC read index (slot 0 + shift) -#}
{%- set tap = "CR1 0 " ~ lr_zero ~ " CR15.L " ~ cr.qf ~ ".L" -%}

    SET {{lr_zero}}  CR0 ;
    SET {{lr_c}}     CR0 ;
    SET {{lr_out}}   CR0 ;;
    SET {{lr_cbase}} CR0 ;;

chan_loop:
    SET {{lr_i}} CR0 ;;

{#- ---- phase 1: H[i] = max over dx of plane row i shifted by dx ----------- -#}
h_row:
    ADD {{lr_addr}} {{lr_cbase}} {{lr_i}} ;
    SET {{lr_n}} CR0 ;
    LD.MULT.CYCLIC {{lr_addr}} CR2 {{lr_zero}} ;;        {#- slot0 <- W_1 = input row -#}
    BEQ {{lr_n}} CR11 h_last ;;                          {#- F = 0: the last pass reads it -#}

h_full:                                                  {#- slot0 holds W_n: W_(n+3) -#}
    MULT.RC.VE {{lr_zero}} {{tap}} ; ACC.MAX.FIRST ;;
    ADD {{lr_rc}} {{lr_zero}} CR1 ;
    MULT.RC.VE {{lr_rc}} {{tap}} ; ACC.MAX ;;
    ADD {{lr_rc}} {{lr_rc}} CR1 ;
    MULT.RC.VE {{lr_rc}} {{tap}} ; ACC.MAX ;;
    ADD {{lr_rc}} {{lr_rc}} CR1 ;
    MULT.RC.VE {{lr_rc}} {{tap}} ; ACC.MAX ;;
    ACTIVATE.EXACT identity CR15.L CR4 {{lr_zero}} ;;    {#- tmp <- W_(n+3) -#}
    ADD {{lr_n}} {{lr_n}} CR1 ;
    LD.MULT.CYCLIC {{lr_zero}} CR4 {{lr_zero}} ;;        {#- slot0 <- tmp -#}
    BLT.S {{lr_n}} CR11 h_full ;;

h_last:                                                  {#- slot0 holds W_(1+3F): W_K -#}
    MULT.RC.VE {{lr_zero}} {{tap}} ; ACC.MAX.FIRST ;;
    SET {{lr_rc}} CR13 ;
    MULT.RC.VE {{lr_rc}} {{tap}} ; ACC.MAX ;;
    SET {{lr_rc}} CR12 ;
    MULT.RC.VE {{lr_rc}} {{tap}} ; ACC.MAX ;;
    ACTIVATE.EXACT identity CR15.L CR10 {{lr_i}} ;;      {#- H[i] -#}
    ADD {{lr_i}} {{lr_i}} CR1 ;;
    BLT.S {{lr_i}} CR6 h_row ;;

{#- ---- phase 2: out[y, t] = max over dy of H[y+dy, t] --------------------- -#}
    SET {{lr_y}} CR0 ;
    SET {{lr_i}} CR0 ;;

row_loop:
    SET {{lr_t}} CR0 ;;

tile_loop:
    ADD {{lr_addr}} {{lr_i}} {{lr_t}} ;
    SET {{lr_n}} CR0 ;
    LD.MULT.CYCLIC {{lr_addr}} CR10 {{lr_zero}} ;;       {#- slot0 <- H[y, t] -#}
    SET {{lr_rc}} CR0 ;;                                 {#- (the load's separation word) -#}
    MULT.RC.VE {{lr_zero}} {{tap}} ; ACC.MAX.FIRST ;;

dy_loop:
    LD.MULT.CYCLIC {{lr_addr}} CR10 {{lr_zero}} ;
    ADD {{lr_n}} {{lr_n}} CR1 ;;                         {#- slot0 <- H[y+dy, t] -#}
    ADD {{lr_addr}} {{lr_addr}} CR5 ;;                   {#- next row; slot0 visible NEXT word -#}
    MULT.RC.VE {{lr_zero}} {{tap}} ; ACC.MAX ;
    BLT.S {{lr_n}} CR9 dy_loop ;;

    ACTIVATE.EXACT identity CR15.L CR3 {{lr_out}} ;;     {#- OUT[c, y, tile] -#}
    ADD {{lr_out}} {{lr_out}} CR1 ;
    ADD {{lr_t}} {{lr_t}} CR1 ;;
    BLT.S {{lr_t}} CR5 tile_loop ;;

    ADD {{lr_i}} {{lr_i}} CR5 ;                          {#- next spatial row: += TPR -#}
    ADD {{lr_y}} {{lr_y}} CR1 ;;
    BLT.S {{lr_y}} CR7 row_loop ;;

    ADD {{lr_cbase}} {{lr_cbase}} CR6 ;                  {#- next channel plane -#}
    ADD {{lr_c}} {{lr_c}} CR1 ;;
    BLT.S {{lr_c}} CR8 chan_loop ;;

end:
    HALT ;;
