{#- ==========================================================================
    maxpool2d_nms.asm -- KxK stride-1 centred max, UNROLLED

    out[c, y, x] = max over dy, dx in [0, K) of pad(in)[c, y+dy-P, x+dx-P]

    K = kernel_size and P = padding = K//2. The template of the registry.toml
    entries maxpool2d_nms7 (K = 7) and maxpool2d_nms9 (K = 9): SuperPoint's
    simple_nms window at nms_radius = 3 (a tighter suppression than the
    default) and at its default nms_radius = 4. This is the bespoke twin of
    maxpool2d_window: same result and the same two phases, with K fixed per
    entry and every pass and tap unrolled (no loop counters, no branch per
    pass, and the vertical phase's loads hidden behind its taps).

    SEPARABLE, AND EVERY R_CYCLIC READ STARTS 0..3 PAST A SLOT (F-10):
      A MULT.RC.* window may start only within 3 of a multiple of 16 (the
      FPGA's rule, ADR 0008), so the horizontal taps at shifts 4..K-1 cannot
      be read from one loaded row. Per channel:

      1. HORIZONTAL, once per padded input row: W_n (the max over a window of
         n) read at shifts 0..3 is W_(n+3). F = (K-1)//3 such passes take the
         row from W_1 to W_(1+3F), each stored to the scratch row tmp and
         loaded again; with e = K-1-3F > 0 a last pass reads W_(1+3F) at
         shifts 0..e. The last pass stores W_K into the scratch plane h.
           K = 7: W_1 -> W_4 -> W_7          (two passes, 4 taps each)
           K = 9: W_1 -> W_4 -> W_7 -> W_9   (4 + 4 + 3 taps)

      2. VERTICAL, per output tile: out[y, t] = max over dy of h[y+dy, t],
         every tap at an R_CYCLIC slot start (shift 0).

        per output tile, H rows:  ~ (K + 5) + (7 * passes + 2) * (H + K - 1) / H
                     K = 7: 54 words (one-row-at-a-time taps)  ->  ~28
                     K = 9: 86 words                           ->  ~36

    THREE ROTATING R_CYCLIC SLOTS IN THE VERTICAL PHASE:
      Row dy is read from slot dy%3 while row dy+2 is loaded into slot (dy+2)%3
      -- the slot holding row dy-1, whose tap is done. R_CYCLIC's CONTENTS are
      read from the start-of-word snapshot, so a load needs one word before
      its first tap; loading two rows ahead gives it.

        dy=0  read slot0   load row2 -> slot2
        dy=1  read slot1   load row3 -> slot0   (row 0 is done)
        dy=2  read slot2   load row4 -> slot1   (row 1 is done)

      Rows 0 and 1 are preloaded before the tap stream. The rc for row dy is
      the LR holding 128*(dy%3). The horizontal phase has nothing to overlap a
      pass's load with (each pass reads what the one before stored), so each
      pass spends one word between its load and its first tap.

    HALO TILING is maxpool2d_window's, unchanged: TC = 128-(K-1) output
    columns per row (122 for K = 7, 120 for K = 9), element e of tile t is
    input column t*TC + e - P, and the largest element a valid lane reads is
    (TC-1)+(K-1) = 127; W_n at lane j uses elements up to j+n-1, so each pass
    keeps every valid lane's window inside its own tile row. The P border
    rows and the halo elements hold -FLT_MAX (the family pack transform
    halo_tiled, ../pack.py), and h keeps the plane's layout.

    ABI (kernel.toml [abi]; CR0/CR1 are READ-ONLY hardware constants):
      CR0  = 0                        CR1  = 1  (-> 1.0 scalar; every +1)
      CR2  = INPUT_BASE   (rows)      CR3  = OUTPUT_BASE (rows)
      CR4  = 128 (R_CYCLIC slot stride)
      CR5  = TILES_PER_ROW -- tile-loop bound AND the row step between dy taps
      CR6  = IN_PLANE_STRIDE = (H + K - 1) * TILES_PER_ROW (also h's rows)
      CR7  = HEIGHT                   CR8  = CHANNELS
      CR9  = TMP_ROW      (rows)      CR10 = H_BASE (rows): one channel's h
      CR15.L = the default DS (ds(128)); CR14 = the QF

    LR uses 3 sub-slots; ";;" ends a VLIW word, ";" separates sub-instructions.
    Slot order within a word is LR -> LOAD -> MULT -> ACC -> AAQ -> AAQ_EXACT ->
    COND, so a load or a tap can share a word with the LR add that positions
    it, and a store is read back by the next word's load.
========================================================================== -#}

{%- set K = kernel_size -%}
{%- set F = (K - 1) // 3 -%}
{%- set e = K - 1 - 3 * F -%}
{%- set NP = F + (1 if e > 0 or F == 0 else 0) -%}
{%- set lr_zero  = "LR0"  -%}  {#- 0: mask_shift, slot-0 index, tmp offset -#}
{%- set lr_c     = "LR1"  -%}  {#- channel counter -#}
{%- set lr_out   = "LR2"  -%}  {#- running OUTPUT row counter -#}
{%- set lr_cbase = "LR3"  -%}  {#- first input row of this channel's plane -#}
{%- set lr_y     = "LR4"  -%}  {#- output spatial row -#}
{%- set lr_i     = "LR5"  -%}  {#- phase 1: plane row; phase 2: h row of row y, tile 0 -#}
{%- set lr_t     = "LR6"  -%}  {#- tile counter AND within-row row offset -#}
{%- set lr_addr  = "LR7"  -%}  {#- walking input / h row address -#}
{%- set lr_rc    = "LR8"  -%}  {#- R_CYCLIC read index -#}
{%- set slots    = ["LR0", "LR9", "LR10"] -%}  {#- slot indices 0, 128, 256 -#}
{%- set tap = "CR1 0 " ~ lr_zero ~ " CR15.L " ~ cr.qf ~ ".L" -%}

    SET {{lr_zero}}  CR0 ;
    SET {{lr_c}}     CR0 ;
    SET {{lr_out}}   CR0 ;;
    SET {{lr_cbase}} CR0 ;
    SET LR9 CR4 ;;                                       {#- 128 -#}
    ADD LR10 LR9 LR9 ;;                                  {#- 256 -#}

chan_loop:
    SET {{lr_i}} CR0 ;;

{#- ---- phase 1: h[i] = max over dx of plane row i shifted by dx ----------- -#}
h_row:
{%- for p in range(NP) %}
{%- set shifts = 4 if p < F else e + 1 %}
{#- pass {{p}}: W_{{1 + 3 * p}} at shifts 0..{{shifts - 1}} -#}
{%- if p == 0 %}
    ADD {{lr_addr}} {{lr_cbase}} {{lr_i}} ;
    LD.MULT.CYCLIC {{lr_addr}} CR2 {{lr_zero}} ;;        {#- slot0 <- input row i -#}
{%- else %}
    LD.MULT.CYCLIC {{lr_zero}} CR9 {{lr_zero}} ;;        {#- slot0 <- tmp -#}
{%- endif %}
    SET {{lr_rc}} CR0 ;;                                 {#- (the load's separation word) -#}
    MULT.RC.VE {{lr_zero}} {{tap}} ; ACC.MAX.FIRST ;;
{%- for s in range(1, shifts) %}
    ADD {{lr_rc}} {{lr_rc}} CR1 ;
    MULT.RC.VE {{lr_rc}} {{tap}} ; ACC.MAX ;;
{%- endfor %}
{%- if p == NP - 1 %}
    ACTIVATE.EXACT identity CR15.L CR10 {{lr_i}} ;;      {#- h[i] = W_K -#}
{%- else %}
    ACTIVATE.EXACT identity CR15.L CR9 {{lr_zero}} ;;    {#- tmp <- W_{{4 + 3 * p}} -#}
{%- endif %}
{%- endfor %}
    ADD {{lr_i}} {{lr_i}} CR1 ;;
    BLT.S {{lr_i}} CR6 h_row ;;

{#- ---- phase 2: out[y, t] = max over dy of h[y+dy, t] --------------------- -#}
    SET {{lr_y}} CR0 ;
    SET {{lr_i}} CR0 ;;

row_loop:
    SET {{lr_t}} CR0 ;;

tile_loop:
    ADD {{lr_addr}} {{lr_i}} {{lr_t}} ;
    LD.MULT.CYCLIC {{lr_addr}} CR10 {{slots[0]}} ;;      {#- slot0 <- h[y+0, t] -#}
    ADD {{lr_addr}} {{lr_addr}} CR5 ;
    LD.MULT.CYCLIC {{lr_addr}} CR10 {{slots[1]}} ;;      {#- slot1 <- h[y+1, t] -#}
{%- for dy in range(K) %}
{#- row {{dy}}: read slot {{dy % 3}}{% if dy + 2 < K %}, load row {{dy + 2}} into slot {{(dy + 2) % 3}}{% endif %} -#}
{%- if dy + 2 < K %}
    ADD {{lr_addr}} {{lr_addr}} CR5 ;
    LD.MULT.CYCLIC {{lr_addr}} CR10 {{slots[(dy + 2) % 3]}} ;
{%- endif %}
    MULT.RC.VE {{slots[dy % 3]}} {{tap}} ; {% if dy == 0 %}ACC.MAX.FIRST{% else %}ACC.MAX{% endif %} ;;
{%- endfor %}

    ACTIVATE.EXACT identity CR15.L CR3 {{lr_out}} ;;     {#- OUT[c, y, tile] -#}
    ADD {{lr_out}} {{lr_out}} CR1 ;
    ADD {{lr_t}} {{lr_t}} CR1 ;;
    BLT.S {{lr_t}} CR5 tile_loop ;;

    ADD {{lr_i}} {{lr_i}} CR5 ;
    ADD {{lr_y}} {{lr_y}} CR1 ;;
    BLT.S {{lr_y}} CR7 row_loop ;;

    ADD {{lr_cbase}} {{lr_cbase}} CR6 ;
    ADD {{lr_c}} {{lr_c}} CR1 ;;
    BLT.S {{lr_c}} CR8 chan_loop ;;

end:
    HALT ;;
