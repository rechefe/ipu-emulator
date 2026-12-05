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
    ORDER: tile j outer, tokens inner, so gate_j stays in R1 for a tile:
      W1  y_t * gate_j   ACC.ADD.FIRST        (y streams through slot 0)
      W2  r_t * 1.0      ACC.ADD, store out_t (r streams through slot 1)
      E   gate_{j+1} -> R1, once a tile (no MULT)
    SLOT FLOOR: there is no vector add, so 2 MULTs a row; LOAD y and r a row
      and gate once a tile: 2 tokens + 1 a tile, the binding slot, met.
      CYCLES = T (2 tokens + 1) + 3 (two prologue words, HALT); pinned by
      test_gated_residual_rows.py.
    WHY NOT IN THE GEMM: gate (.) (W a) costs gemm_tm the same 2 MULTs an
      output row (no ACC multiply: store, reload, * gate, + r), and folding
      gate into W each step costs out * in / 128 MULTs a step (16384 for the
      expert's o_proj) against 8 (2 * 50 + 1) = 808 here.
    ABI: CR2 y  CR3 r  CR4 gate  CR5 out  CR6 T  CR7 back = 1 - (tokens - 1) T
      CR8 tokens - 1  CR9 T - 1  CR10 act (0 identity, 1 relu)
      CR15 ds(128) | QF. The last tile prefetches
      y and r row T (past both only when tokens = 1).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0 (y), mask shift -#}
{%- set S128 = "LR1" %}   {#- slot 1 (r) -#}
{%- set p = "LR2" %}      {#- the y / r row loaded next -#}
{%- set q = "LR3" %}      {#- the out row stored -#}
{%- set lane = "LR4" %}   {#- tokens done in the tile -#}
{%- set j = "LR5" %}      {#- tile -#}

{%- macro loop(k, act) %}
tile_{{k}}:
    SET {{lane}} CR0 ; LD.MULT R1 {{j}} {{cr.gate}} ; BEQ {{cr.nm1}} CR0 last_{{k}} ;;
body_{{k}}:
    INC {{lane}} 1 ; SET {{q}} {{p}} ; ADD {{p}} {{p}} {{cr.tiles}} ;
    LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ;
    MULT.RC.VE {{S128}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE {{act}} {{DS}} {{QF}} {{cr.out}} {{q}} ;
    BLT.S {{lane}} {{cr.nm1}} body_{{k}} ;;
last_{{k}}:
    SET {{q}} {{p}} ; ADD {{p}} {{p}} {{cr.back}} ; LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{j}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ;
    MULT.RC.VE {{S128}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE {{act}} {{DS}} {{QF}} {{cr.out}} {{q}} ;
    BLT.S {{j}} {{cr.tm1}} tile_{{k}} ;;
    HALT ;;
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{S128}} CR0 ; SET {{p}} CR0 ; LD.MULT.CYCLIC {{p}} {{cr.y}} {{Z}} ;;
    INC {{S128}} 128 ; SET {{j}} CR0 ; SET {{lane}} CR0 ; LD.MULT.CYCLIC {{p}} {{cr.r}} {{S128}} ;
    BNE {{cr.act}} CR0 tile_1 ;;
{{- loop(0, "identity") }}
{{- loop(1, "relu") }}
