{#- ==========================================================================
    gated_residual_rows.asm -- out = act(r + gate (.) y) on token-major rows (pi0.5's gated residual), FP32

    openpi gemma.py _gated_residual: x + y * gate, after the action expert's
    attention and FFN, gate = the third part of the adaRMS modulation (per
    feature, per sample, the same for every token, new each flow step).
    LAYOUT: y, r, out ["tokens", "features"], row t * T + j (T = ceil(features
      / 128)), 0 past features; gate ["features"], T rows. IN PLACE over the
      residual stream: bind out's CR to r's table (every row of r is read
      one token before its out row is written, never again).
    OTHER USES: act = relu (CR10 = 1) with gate = 1 is ResNet's basic-block
      exit relu(GN(conv2(..)) + shortcut) on any row layout with the
      channels in place: one pixel a row (features = channels) or P64
      (features = 128, a row two pixels). gate = dt in every lane is the
      flow-matching Euler step x += dt v (out bound to x's table).
    ACT: identity or relu, chosen by CR10 at run time: the second prologue
      word's free COND slot branches to the relu copy of the loop, so the
      count below holds for both.
    ORDER: blocks of tokens (2048 rows, 3 banks; one tile: all of them), in a
      block tile j outer, tokens inner, so gate_j stays in R1 for a tile and
      y, r and out are walked once each, not once a tile:
      W1  y_t * gate_j   ACC.ADD.FIRST        (y streams through slot 0)
      W2  r_t * 1.0      ACC.ADD, store out_t (r streams through slot 1)
      E   gate_{j+1} -> R1, once a tile of a block (no MULT)
    SLOT FLOOR: there is no vector add, so 2 MULTs a row; LOAD y and r a row
      and gate once a tile: 2 tokens + 1 a tile, the binding slot, met.
      CYCLES = T (2 tokens + blocks) + 4 (two prologue words, the block's end,
      HALT) + 3 a block past the first (+ 1: the last one's size); pinned by
      test_gated_residual_rows.py.
    WHY NOT IN THE GEMM: gate (.) (W a) costs gemm_tm the same 2 MULTs an
      output row (no ACC multiply: store, reload, * gate, + r), and folding
      gate into W each step costs out * in / 128 MULTs a step (16384 for the
      expert's o_proj) against 8 (2 * 50 + 1) = 808 here.
    ABI: CR2 y  CR3 r  CR4 gate  CR5 out  CR6 T  CR7 the x step to the
      next tile (.L a full block, .H the last)  CR8 a block's tokens - 1  CR9
      T - 1  CR10 act (0 identity, 1 relu)  CR11 128 (.L) | a block's rows - T
      (.H)  CR12.L the last block's tokens - 1  CR13 its first row  CR14 where
      its last prefetch lands  CR15 ds(128) | QF. A block's last tile
      prefetches its first token's row T (past y and r only when tokens = 1).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0 (y), mask shift -#}
{%- set S128 = "LR1" %}   {#- slot 1 (r) -#}
{%- set p = "LR2" %}      {#- the y / r row loaded next -#}
{%- set q = "LR3" %}      {#- the out row stored -#}
{%- set lane = "LR4" %}   {#- tokens done in the tile -#}
{%- set j = "LR5" %}      {#- tile -#}
{%- set n = "LR6" %}      {#- the block's tokens - 1 -#}
{%- set bk = "LR7" %}     {#- its step to the next tile -#}

{%- macro loop(k, act) %}
tile_{{k}}:
    SET {{lane}} CR0 ; LD.MULT R1 {{j}} {{cr.gate}} ; BEQ {{n}} CR0 last_{{k}} ;;
body_{{k}}:
    INC {{lane}} 1 ; SET {{q}} {{p}} ; ADD {{p}} {{p}} {{cr.tiles}} ;
    LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ;
    MULT.RC.VE {{S128}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE {{act}} {{DS}} {{QF}} {{cr.out}} {{q}} ;
    BLT.S {{lane}} {{n}} body_{{k}} ;;
last_{{k}}:
    SET {{q}} {{p}} ; ADD {{p}} {{p}} {{bk}} ; LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{j}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ;
    MULT.RC.VE {{S128}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE {{act}} {{DS}} {{QF}} {{cr.out}} {{q}} ;
    BLT.S {{j}} {{cr.tm1}} tile_{{k}} ;;
    ADD {{p}} {{p}} {{cr.h_c}}.H ; SET {{j}} CR0 ; BLT.S {{p}} {{cr.pend}} block_{{k}} ;;
    HALT ;;
block_{{k}}:
    LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;;
    LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ; BLT.S {{p}} {{cr.lastf}} tile_{{k}} ;;
    SET {{n}} {{cr.h_nl}}.L ; SET {{bk}} {{cr.h_bk}}.H ; B tile_{{k}} ;;
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{S128}} {{cr.h_c}}.L ; SET {{p}} CR0 ; LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;;
    SET {{j}} CR0 ; SET {{n}} {{cr.nm1}} ; SET {{bk}} {{cr.h_bk}}.L ; LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ;
    BNE {{cr.act}} CR0 tile_1 ;;
{{- loop(0, "identity") }}
{{- loop(1, "relu") }}
