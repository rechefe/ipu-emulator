{#- ==========================================================================
    conv2d_tm_c3.asm -- pixel-major Conv2d with few input channels, two
    output pixels an accumulator row, y[p, o] = act(b[o] + SUM w[o, i, dh,
    dw] x[tap(p, dh, dw), i]), FP32

    The ResNet stem of every visuomotor policy (ACT, Diffusion Policy, HPT,
    ResNet-18 at 224): 7x7 s2 p3, 3 -> 64, BN folded, ReLU, then
    maxpool2d_tm (x_p64 = 1) on its P64 output. gemm_tm on im2col patches
    spends 133 words a pixel on it (147 features: 55%); conv2d_tm 34%.
    Here an accumulator row holds output pixels A = (oh, 2j) in lanes 0-63
    and B = (oh, 2j + 1) in lanes 64-127, and every MULT is MULT.RC.VE: one
    x scalar (R0 / R1 lane) times a 128-lane weight window of R_CYCLIC.

    THE CHAIN (pack.py): the pair's union window is kwu = kw + sw columns;
    union column c is A's tap c and B's tap c - sw. Per kernel row and input
    channel the columns go class by class (c mod sw) from the largest c
    down (7x7 s2: 8 6 4 2 0 7 5 3 1), so the B block of a MULT (w[:, i, dh,
    c - sw]) is the next MULT's A block, and a class ends and starts with a
    zero block: the weights are ONE stream of 64-lane blocks and MULT m
    reads the window at block m. The window slides 64 elements a word; a
    stream row is loaded every second word into the 4-slot ring.
    nl = kh cin kwu MULTs a pair (+ 1, all zero, when even), plus the bias.

    LAYOUT
      x  (pack "c3_pairs", host im2col over pairs: a gather with zero pad)
         rows 2P (R0) and 2P + 1 (R1) hold pair P's union taps in MULT
         order at Ra index o + 1 .., o = 255 - nl; row 2N is zero.
      wb ["cout", "cin * kh * kw + 1"] (torch's weight flattened, the bias
         last) stored as the weight-load schedule T (256 rows): word k of a
         pair loads row T[o + k]; stream row 0 = (b | b), row r = chain
         blocks 2r - 2 | 2r - 1.
      y  P64 (pack "pixels64"): row oh * groups + ow // 2, lanes 64 (ow % 2)
         + o; an odd w_out leaves each row's last upper half a pad pixel.

    WORDS a pair (k = 0 .. nl; s = o + k the scalar index, also the T row):
      k = 0      bias: R_CYCLIC (b | b) x 1.0, ACC.ADD.FIRST; load R1.
      k = 1      the first union tap; rc steps 128 (past the bias row).
      k = 2 ..   rc steps 64; even k step the slot, odd k load T[s].
      k = nl - 3 loads the next pair's R0; k = nl - 1, nl load the next
                 pair's stream rows 0 and 1; k = nl stores (ACTIVATE).
    SLOT FLOOR: one MULT a union tap of the pair, met: every word is a MULT.
    LOAD (nl + 3) / 2 + 2 a pair, LR 3 a word (s, rc, and a slot step, a
    pointer or nothing).
      CYCLES = 4 + pairs (nl + 1)       (pairs = h_out ceil(w_out / 2))
    for every act: silu (act 2, ACTIVATE.EXACT, emulator-only) branches
    from the second word to its own copy of the third, so it adds nothing.
    pinned by test_conv2d_tm_c3.py. The stem (nl = 189): 95 words a pixel,
    77.4% of 147 x 64 MACs (77.8% is the ceiling of any two-pixel row: the
    union of two windows 2 apart is 9 columns for 7 used); gemm_tm 55.3%.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 y, CR5 (.L o, .H 248 the loop bound), CR6 (.L 128,
      .H 254), CR7 pairs - 1, CR8 (.L -128), CR15 (.L DS = every lane, .H
      act: 0 none, 1 relu, 2 silu). QF is CR0.L (FP32 ignores it). The
      program sets every LR it reads; R_ACC is seeded by .FIRST.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead).
========================================================================== -#}
{%- set DS = cr.mode ~ ".L" %}
{%- set MODE = cr.mode ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set O = cr.consts ~ ".L" %}
{%- set LIM = cr.consts ~ ".H" %}
{%- set C128 = cr.steps ~ ".L" %}
{%- set C254 = cr.steps ~ ".H" %}
{%- set M128 = cr.rc0 ~ ".L" %}
{%- set zero = "LR0" %}   {#- 0: mask shift -#}
{%- set s = "LR1" %}      {#- the scalar's Ra index = the schedule row -#}
{%- set rc = "LR2" %}     {#- the R_CYCLIC window -#}
{%- set li = "LR3" %}     {#- the ring slot the next stream row loads into -#}
{%- set xp = "LR4" %}     {#- the patch row -#}
{%- set yp = "LR5" %}     {#- the pair (y row) -#}

{%- macro mac() -%}
MULT.RC.VE {{rc}} {{s}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD
{%- endmacro %}
{%- macro ldw() -%}
LD.MULT.CYCLIC {{s}} {{cr.wb}} {{li}}
{%- endmacro %}
{%- macro slot() -%}
INC.MODP2 {{li}} {{C128}} 9
{%- endmacro %}

{%- macro body(act) %}
{%- if act == 2 %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y %}
{%- else %}
{%- set store = "ACTIVATE.QUANTIZE " ~ ("relu" if act else "identity") ~ " " ~ DS ~ " " ~ QF ~ " " ~ cr.y %}
{%- endif %}
pair_{{act}}:
    SET {{s}} {{O}} ; INC {{rc}} 128 ; INC {{xp}} 1 ;
    LD.MULT R1 {{xp}} {{cr.x}} ;
    MULT.RC.VE {{rc}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{s}} 1 ; INC {{rc}} 128 ; {{ slot() }} ; {{ ldw() }} ; {{ mac() }} ;;
loop_{{act}}:
    INC {{s}} 1 ; INC {{rc}} 64 ; {{ slot() }} ; {{ mac() }} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; {{ ldw() }} ; {{ mac() }} ;
    BLT.S {{s}} {{LIM}} loop_{{act}} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; {{ slot() }} ; {{ mac() }} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; INC {{yp}} 1 ; {{ ldw() }} ; {{ mac() }} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; INC {{xp}} 1 ; LD.MULT R0 {{xp}} {{cr.x}} ; {{ mac() }} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; {{ slot() }} ; {{ ldw() }} ; {{ mac() }} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; {{ slot() }} ; {{ ldw() }} ; {{ mac() }} ;;
    INC {{s}} 1 ; INC {{rc}} 64 ; {{ slot() }} ; {{ ldw() }} ; {{ mac() }} ;
    {{ store }} {{yp}} ;
    BLT.S {{yp}} {{cr.last}} pair_{{act}} ;;
{%- endmacro %}

{#- the prologue: stream rows 0, 1 into slots 0, 1; pair 0's R0 #}
    SET {{zero}} CR0 ; SET {{li}} CR0 ; SET {{s}} {{C254}} ; {{ ldw() }} ;;
    INC {{s}} 1 ; INC {{li}} 128 ; SET {{xp}} CR0 ; {{ ldw() }} ;
    BLT.S CR1 {{MODE}} pro_2 ;;
    SUB {{yp}} {{zero}} CR1 ; SET {{rc}} {{M128}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BEQ {{MODE}} CR0 pair_0 ;;
{{ body(1) }}
    HALT ;;
{{ body(0) }}
    HALT ;;
{#- silu (act 2): the third word again, without the test #}
pro_2:
    SUB {{yp}} {{zero}} CR1 ; SET {{rc}} {{M128}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;;
{{ body(2) }}
    HALT ;;
