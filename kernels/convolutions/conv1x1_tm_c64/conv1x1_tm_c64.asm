{#- ==========================================================================
    conv1x1_tm_c64.asm -- pixel-major 1x1 Conv2d, cin > 64, cout <= 64, y[p, o] = act(b[o] + SUM_i w[o, i] x[p, i]), FP32

    ResNet-50's bottleneck reduces (1x1 256 -> 64, 512 -> 64 class) and any
    pixel-major 1x1 conv whose few outputs would fill half the lanes in
    conv2d_tm (one MULT.RC.VE a input channel, the outputs in the lanes: 48%
    at cout = 64). Here the input channels are in the lanes (the dot
    orientation, as gemm_tm's AGG tile): per (pixel, output o, input tile t)
    one MULT.RC.VV of the x tile by the weight row W[o, tile t] and AGG.SUM
    into lane o of R_ACC. Two horizontally adjacent output pixels A, B share
    an accumulator row (lanes o and 64 + o) and every weight row: y is
    written P64, conv2d_tm_c64's layout, which the 3x3 64 -> 64
    (conv2d_tm_c64b) reads. BatchNorm folds into w, b (conv2d_tm's
    pack.fold_batchnorm). Stride (sh, sw) any; kh = kw = 1, no padding, no
    residual (conv2d_tm keeps those).

    LAYOUT
      x   ["h_in", "w_in", "cin"]: row (h * w_in + w) * ct + t, ct = ceil(cin
          / 128), zero past cin (conv2d_tm's).
      wb  ["cout", "cin + 1"]: stored (pack.py) row t * r + o = W[o, 128 t
          ..] (r = max(cout, 3), rows o >= cout zero), row ct r = row 0
          again, row ct r + 1 the bias in lanes o and 64 + o.
      y   P64: row h * w2 + w // 2 (= the pair index q), lanes 64 (w % 2) +
          o, w2 = ceil(w_out / 2); lanes past cout act(0) = 0; an odd
          width's pad pixel (upper half of a row's last pair) holds junk
          (as conv2d_tm_c64's).

    MAPPING. R0 = the weight row (one LOAD a pair of MAC words), R_CYCLIC
    holds x tiles: the current A tile at slot xa, B at xa - 128 (mod 512).
    Per tile, words A(o) (x_A * W_o -> lane o) and B(o) (x_B * W_o -> lane
    64 + o, and LD R0 W_{o+1}): 2 r MAC words, every one a MULT. The
    next tile's x_A is loaded (the same row, again) by every A(o < r - 1)
    into slot xa + 128, its x_B by A(r - 1) into slot xa (read at A(r - 1)'s
    cycle start, free after it): xa += 128 a tile (INC.MODP2), no word
    spent on a load. B(r - 1) stores act(R_ACC) (every tile: the last store
    is final) and prefetches the next tile's (or, row ct r, the next pair's)
    W_0. A pair: S1 seeds R_ACC with the bias row (R1) and loads the next
    A row, S2 / S3 are the first tile's A(0) / B(0) (S2 loads its B row),
    so a pair costs one word besides its MACs; R1 at a row end (r1: the
    pointer jump to the next image row, and the exit test).

    CYCLES = 6 + act (start, dispatch) + npairs (2 r ct + 1) + h_out (r1)
             + 1 (the final S1) + 1 (HALT); npairs = h_out * ceil(w_out / 2).
    test_conv1x1_tm_c64 pins it. 1x1 256 -> 64 + ReLU @ 64x64: 526,409 against
    conv2d_tm's 1,085,640 (cin + ct + 7 a pixel) and gemm_tm's AGG tile's
    544,780 (2 + 1 + ct (r + 1) a pixel, one pixel a row).
    SLOT FLOOR: MULT, ct r a pixel (one per (pixel, o, tile)); the program
    spends 1 / 2 + h_out / npairs words a pixel more (99.6% at 256 -> 64).
    Utilisation = cin cout / (128 ct r) of that: cin % 128 and cout < 64
    (or r = 3 > cout) are the padding. An odd w_out spends a pair on its last pixel: kernel.toml's cost routes a shape here only where the CYCLES formula is below conv2d_tm's.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 y, CR5 (.L 63, .H 128), CR6 (.L 384, .H sw ct),
      CR7 (.L r - 2, .H ct r - 1), CR8 (.L ja, .H ja + 1), CR9 (.L the row
      jump, .H w2), CR10 (.L npairs - 1, .H DS), CR11 (.L act, .H -ja),
      CR12 (.L w2 - 1, .H r - 1), CR13 (.L r + 63, .H ct r + 1).
    The QF operand is CR0.L (FP32 ignores it). The program sets every LR it
    reads; R_ACC is seeded by .FIRST; nothing is multiplied before it is
    loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead).
========================================================================== -#}
{%- set QF = "CR0.L" %}
{%- set C63 = cr.c_slots ~ ".L" %}
{%- set C128 = cr.c_slots ~ ".H" %}
{%- set C384 = cr.c_b ~ ".L" %}
{%- set SWC = cr.c_b ~ ".H" %}
{%- set BND = cr.bounds ~ ".L" %}
{%- set WEND = cr.bounds ~ ".H" %}
{%- set JA = cr.jumps ~ ".L" %}
{%- set J1 = cr.jumps ~ ".H" %}
{%- set RA = cr.rows ~ ".L" %}
{%- set W2 = cr.rows ~ ".H" %}
{%- set YLAST = cr.ends ~ ".L" %}
{%- set DS = cr.ends ~ ".H" %}
{%- set MODE = cr.init ~ ".L" %}
{%- set PA0 = cr.init ~ ".H" %}
{%- set RE0 = cr.lanes ~ ".L" %}
{%- set RM1 = cr.lanes ~ ".H" %}
{%- set RB = cr.lanes_b ~ ".L" %}
{%- set BROW = cr.lanes_b ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: mask shift -#}
{%- set la = "LR1" %}      {#- the AGG lane: o (A words), 64 + o (B words) -#}
{%- set wp = "LR2" %}      {#- weight row (t r + o); start-up scratch -#}
{%- set xa = "LR3" %}      {#- R_CYCLIC slot of the A tile (exact: a load index) -#}
{%- set xb = "LR4" %}      {#- xa + 384 (mod 512 in MULT): the B tile -#}
{%- set na = "LR5" %}      {#- xa + 128: the next A tile's slot -#}
{%- set pa = "LR6" %}      {#- x row of the next tile's A -#}
{%- set pb = "LR7" %}      {#- x row of the next tile's B -#}
{%- set yp = "LR8" %}      {#- y row = the pair -#}
{%- set re = "LR9" %}      {#- the current image row's last pair -#}
{%- set tq = "LR10" %}     {#- the B slot of a pair's first tile (exact) -#}
{%- set rm1 = "LR11" %}    {#- r - 1: A(r - 1)'s lane -#}
{%- set rb = "LR12" %}     {#- r + 63: B(r - 1)'s lane -#}
{%- set c128 = "LR13" %}   {#- 128: R1 for the seed -#}

{%- macro body(k) %}
{%- if k == 0 %}
{%- set store = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- elif k == 1 %}
{%- set store = "ACTIVATE.QUANTIZE relu " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- else %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y ~ " " ~ yp %}
{%- endif %}
{#- A(o), B(o), o < r - 1: the next A row into slot na every A word #}
ta_{{k}}:
    SUB {{la}} {{la}} {{C63}} ; ADD {{pb}} {{pa}} {{SWC}} ;
    LD.MULT.CYCLIC {{pa}} {{cr.x}} {{na}} ;
    MULT.RC.VV {{xa}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{la}} {{DS}} ;;
    INC {{la}} 64 ; INC {{wp}} 1 ; ADD {{xb}} {{xa}} {{C384}} ;
    LD.MULT R0 {{wp}} {{cr.wb}} ;
    MULT.RC.VV {{xb}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{la}} {{DS}} ;
    BLT.S {{la}} {{BND}} ta_{{k}} ;;
{#- A(r - 1): the next B row into the A slot (free after this read) #}
    INC {{pa}} 1 ; INC.MODP2 {{na}} {{C128}} 9 ; ADD {{tq}} {{xa}} CR0 ;
    LD.MULT.CYCLIC {{pb}} {{cr.x}} {{xa}} ;
    MULT.RC.VV {{xa}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{rm1}} {{DS}} ;;
{#- B(r - 1): store, the next W_0, the slots move; the next tile or the pair end #}
    SET {{la}} {{C63}} ; INC {{wp}} 1 ; INC.MODP2 {{xa}} {{C128}} 9 ;
    LD.MULT R0 {{wp}} {{cr.wb}} ;
    MULT.RC.VV {{xb}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{rb}} {{DS}} ;
    {{ store }} ;
    BLT.S {{wp}} {{WEND}} ta_{{k}} ;;
{#- S1: seed the next pair, load its A row; the row end below #}
s1_{{k}}:
    ADD {{pb}} {{pa}} {{JA}} ; ADD {{pa}} {{pa}} {{J1}} ;
    LD.MULT.CYCLIC {{pb}} {{cr.x}} {{xa}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BNE {{yp}} {{re}} s2_{{k}} ;;
    ADD {{pb}} {{pb}} {{RA}} ; ADD {{pa}} {{pa}} {{RA}} ; ADD {{re}} {{re}} {{W2}} ;
    LD.MULT.CYCLIC {{pb}} {{cr.x}} {{xa}} ;
    BGE.S {{yp}} {{YLAST}} done ;;
{#- S2 = the first tile's A(0) (+ its B row), S3 = its B(0) #}
s2_{{k}}:
    SUB {{la}} {{la}} {{C63}} ; ADD {{pb}} {{pb}} {{SWC}} ; INC {{yp}} 1 ;
    LD.MULT.CYCLIC {{pb}} {{cr.x}} {{tq}} ;
    MULT.RC.VV {{xa}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{la}} {{DS}} ;;
    INC {{la}} 64 ; SET {{wp}} CR1 ;
    LD.MULT R0 {{wp}} {{cr.wb}} ;
    MULT.RC.VV {{tq}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{la}} {{DS}} ;
    B ta_{{k}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{la}} {{C63}} ; SET {{wp}} {{BROW}} ;;
    SUB {{yp}} {{zero}} CR1 ; SET {{xa}} CR0 ; SET {{na}} {{C128}} ;
    LD.MULT R1 {{wp}} {{cr.wb}} ;;
    SET {{pa}} {{PA0}} ; SET {{re}} {{RE0}} ; SET {{rm1}} {{RM1}} ;
    LD.MULT R0 {{zero}} {{cr.wb}} ;;
    SET {{rb}} {{RB}} ; SET {{c128}} {{C128}} ; SET {{tq}} {{C384}} ;;
    SET {{wp}} {{MODE}} ;;
{%- for k in range(2) %}
    BEQ {{wp}} CR0 s1_{{k}} ; DEC {{wp}} 1 ;;
{%- endfor %}
    B s1_2 ;;
{%- for k in range(3) %}
{{ body(k) }}
{%- endfor %}
done:
    HALT ;;
