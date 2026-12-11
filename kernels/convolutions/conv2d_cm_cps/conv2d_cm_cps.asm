{#- ==========================================================================
    conv2d_cm_cps.asm -- channel-major stride-1 3x3 'same' Conv2d on column-phase-split cm planes, y[o, i, j] = act(b[o] + SUM_{c, dh, dw} w[o, c, dh, dw] x[c, i + dh - 1, j + dw - 1]), act none or ReLU, the rings 0, FP32

    conv2d_cm_s1 needs the pitch P = w + 1 <= 127 (a window in rows b - 1 ..
    b + 1); a ResNet-50 layer1 at 480 x 800 is 200 wide. Here the image's
    even columns (phase 0) and odd columns (phase 1) are separate cm planes
    of [h, w] at pad 1 (P = w + 1 <= 127): cm_tm_convert_bf's to_cm
    of the P64 tm image the stem pool writes, read as 2 cin channels, so the
    stage enters cm with no repack. An even output column 2m reads x0[m]
    (dw = 0) and x1[m - 1], x1[m] (dw = -1, +1); an odd one 2m + 1 reads
    x1[m] and x0[m], x0[m + 1]: per (output, input channel) 9 taps, 6 in
    one phase plane (A) and 3 in the other (B), every one a window of
    element offset d in {0, +-1, +-(P - 1), +-P, +-(P + 1)} (the rings hold
    column -1 and column w: zero). PIXELS are in the lanes: a tap is one
    MULT.RC.VE, 128 output pixels times the tap's weight.

    LAYOUT (pack.py)
      x, y  [2 c, h, w] (an image [c, h, 2 w]): phase 0's c planes, then
            phase 1's (plane p c + j rows (p c + j) nb ..), each
            pwconv2d_cm's cm plane at pad 1, ring zero; nb rows a plane.
      wb    2 rows (R0 | R1) a (phase, o, chunk of 28 channels), the 9 taps
            in the phase's program order (TAPS), the bias at chunk 0's lane
            252 - 9 first (conv2d_cm_s1's chunk lanes).
      m     the R_MASK rows of one phase plane (row nb = row 0).

    MAPPING: R_ACC = one output row (phase p, o, block b), seeded with the
    bias (MULT.EE, masked to the block's pixels), then 9 masked taps a
    channel. With P <= 127 a plane's windows lie in its rows b - 1, b, b + 1:
    A's rows sit in R_CYCLIC slots 384, 0, 128 (base 0), B's in 128, 256,
    384 (base 256), so a tap of offset d reads the window at base + d mod
    512 and the two planes share slots 128 and 384 one after the other.
    TAP ORDER a channel (A = x1, B = x0 in phase 0; A = x0, B = x1 in 1):
      phase 0  d = P, P - 1, -1, 0, -P - 1, -P (A), -P, 0, P (B)
      phase 1  d = 0, -P, -P + 1, 1, P, P + 1 (A), -P, 0, P (B)
    LOADS a channel c (one a word; MULT reads R_CYCLIC at cycle start, a
    load is visible one word later):
      phase 0  t0 A(c, b - 1) -> 384, t1 B(c, b - 1) -> 128, t3 B(c, b) ->
               256, t5 B(c, b + 1) -> 384, t6 A(c + 1, b + 1) -> 128, t7
               A(c + 1, b) -> 0
      phase 1  t0 A(c, b - 1) -> 384, t2 B(c, b + 1) -> 384, t3 B(c, b) ->
               256, t5 B(c, b - 1) -> 128, t6 A(c + 1, b + 1) -> 128, t7
               A(c + 1, b) -> 0
    Each load lands after the slot's last read: phase 0's slot 128 holds A
    b + 1 for t0, t1, then B b - 1 for t6; slot 384 A b - 1 for t2, t4, t5,
    then B b + 1 for t8. The row's prologue loads A(0, b + 1), A(0, b). The
    b - 1 rows walk from row max(b - 1, 0) (block 0 reads row 0: only
    masked lanes use it), so no read precedes x; the last channel's next-
    channel loads reach nb + 1 rows past x (overhead rows, unused).
    The window LR v walks the starts with INC / ADD / SUB of P, 128, 256,
    384 (d = 0 reads LR0, phase B's d = 0 the 256 LR).

    CYCLES = 8 + act + 6 cout + 2 cout nb (9 cin + 2 nch + 4)
             (test_conv2d_cm_cps.expected_cycles, pinned against the
             emulator): a row 9 cin taps, nch chunk ends (store + the next
             R0), nch - 1 R1 reloads, 2 to step, 3 of prologue (R1 + the A
             rows + the seed), conv2d_cm_s1's row with each phase a row.
    ResNet-50 layer1's 3x3 64 -> 64 + ReLU at 120 x 200: 7,276,169 against
    conv2d_tm_c64b's 7,706,121 (P64).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 wb, CR4 y, CR5 m, CR6 (P | 511), CR7
    (nb | 251), CR8 (2 nch | 2 nch - 1), CR9 (252 - 9 first | act), CR10
    (cout nb | 2 cout nb), CR11 (X - nb - 1 | -nb - 1), X = cin nb. CR15.L =
    the default DS (mask fill 0), QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set P = cr.taps ~ ".L" %}{% set K511 = cr.taps ~ ".H" %}
{%- set NB = cr.nbs ~ ".L" %}{% set KEND = cr.nbs ~ ".H" %}
{%- set K2N = cr.chs ~ ".L" %}{% set K2NM1 = cr.chs ~ ".H" %}
{%- set WI0 = cr.wia ~ ".L" %}{% set ACT = cr.wia ~ ".H" %}
{%- set YN0 = cr.yns ~ ".L" %}{% set YN = cr.yns ~ ".H" %}
{%- set XN1 = cr.bases ~ ".L" %}{% set N1 = cr.bases ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: slot 0, the A d = 0 window, mask shift -#}
{%- set s1 = "LR1" %}      {#- 128 -#}
{%- set s2 = "LR2" %}      {#- 256: the B d = 0 window -#}
{%- set s3 = "LR3" %}      {#- 384 -#}
{%- set v = "LR4" %}       {#- the tap's window start, base + d mod 512 -#}
{%- set wi = "LR5" %}      {#- R0 | R1 element of the tap -#}
{%- set qa = "LR6" %}      {#- x row A(c, b - 1) -#}
{%- set q = "LR7" %}       {#- x row B(c, b - 1) -#}
{%- set ra = "LR8" %}      {#- x row A(c, b) / A(c, b + 1) -#}
{%- set rb = "LR9" %}      {#- x row B(c, b) / B(c, b + 1) -#}
{%- set yp = "LR10" %}     {#- y row (p cout + o) nb + b -#}
{%- set mp = "LR11" %}     {#- b: the mask row -#}
{%- set wp = "LR12" %}     {#- the last weight row loaded -#}
{%- set t = "LR13" %}      {#- the row's last chunk's R1 row: wp0 + 2 nch - 1 -#}
{%- set ab = "LR14" %}     {#- A's plane base - nb - 1 -#}
{%- set bb = "LR15" %}     {#- B's plane base - nb - 1 -#}

{%- macro MUL(rc) %}MULT.RC.VE {{ rc }} {{ wi }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD{% endmacro %}
{%- macro LDX(row, slot) %}LD.MULT.CYCLIC {{ row }} {{ cr.x }} {{ slot }}{% endmacro %}
{%- macro store(a) %}ACTIVATE.QUANTIZE {{ "relu" if a else "identity" }} {{ DS }} {{ QF }} {{ cr.y }} {{ yp }}{% endmacro %}

{%- macro body(ph, a) %}
row_{{ ph }}{{ a }}:
    INC {{ wp }} 1 ; ADD {{ ra }} {{ ra }} {{ NB }} ; ADD {{ rb }} {{ mp }} {{ bb }} ; LD.MULT R1 {{ wp }} {{ cr.wb }} ;;
    SET {{ wi }} {{ WI0 }} ; INC {{ ra }} 2 ; INC {{ rb }} {{ 1 + ph }} ; {{ LDX(ra, s1) }} ;
    MULT.EE {{ wi }} CR1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    DEC {{ ra }} 1 ; {{ LDX(ra, zero) }} ;;
c_{{ ph }}{{ a }}:
{%- if ph == 0 %}
    INC {{ wi }} 1 ; SUB {{ v }} {{ v }} {{ s2 }} ; ADD {{ qa }} {{ qa }} {{ NB }} ; {{ LDX(qa, s3) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; DEC {{ v }} 1 ; ADD {{ q }} {{ q }} {{ NB }} ; {{ LDX(q, s1) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SET {{ v }} {{ K511 }} ; INC {{ ra }} 1 ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; ADD {{ rb }} {{ rb }} {{ NB }} ; {{ LDX(rb, s2) }} ; {{ MUL(zero) }} ;;
    INC {{ wi }} 1 ; SUB {{ v }} {{ v }} {{ P }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; INC {{ v }} 1 ; INC {{ rb }} 1 ; {{ LDX(rb, s3) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SUB {{ v }} {{ v }} {{ s2 }} ; ADD {{ ra }} {{ ra }} {{ NB }} ; {{ LDX(ra, s1) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; ADD {{ v }} {{ v }} {{ P }} ; DEC {{ ra }} 1 ; {{ LDX(ra, zero) }} ; {{ MUL(s2) }} ;;
    INC {{ wi }} 1 ; ADD {{ v }} {{ v }} {{ P }} ; DEC {{ rb }} 1 ; {{ MUL(v) }} ;
    BLT.S {{ wi }} {{ KEND }} c_{{ ph }}{{ a }} ;;
{%- else %}
    INC {{ wi }} 1 ; SUB {{ v }} {{ s3 }} {{ P }} ; ADD {{ qa }} {{ qa }} {{ NB }} ; {{ LDX(qa, s3) }} ; {{ MUL(zero) }} ;;
    INC {{ wi }} 1 ; ADD {{ v }} {{ v }} {{ s1 }} ; INC {{ ra }} 1 ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; INC {{ v }} 1 ; ADD {{ rb }} {{ rb }} {{ NB }} ; {{ LDX(rb, s3) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SET {{ v }} CR1 ; DEC {{ rb }} 1 ; {{ LDX(rb, s2) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SET {{ v }} {{ P }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; INC {{ v }} 1 ; ADD {{ q }} {{ q }} {{ NB }} ; {{ LDX(q, s1) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SUB {{ v }} {{ s2 }} {{ P }} ; ADD {{ ra }} {{ ra }} {{ NB }} ; {{ LDX(ra, s1) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; ADD {{ v }} {{ v }} {{ P }} ; DEC {{ ra }} 1 ; {{ LDX(ra, zero) }} ; {{ MUL(s2) }} ;;
    INC {{ wi }} 1 ; ADD {{ v }} {{ v }} {{ P }} ; INC {{ rb }} 1 ; {{ MUL(v) }} ;
    BLT.S {{ wi }} {{ KEND }} c_{{ ph }}{{ a }} ;;
{%- endif %}
{#- a chunk's end: store (final at the last chunk), the next chunk's R0 -#}
    INC {{ wp }} 1 ; LD.MULT R0 {{ wp }} {{ cr.wb }} ; {{ store(a) }} ; BLT.S {{ wp }} {{ t }} k_{{ ph }}{{ a }} ;;
    INC {{ yp }} 1 ; INC {{ mp }} 1 ; SUB {{ wp }} {{ t }} {{ K2NM1 }} ; LD.MULT R0 {{ wp }} {{ cr.wb }} ;;
    ADD {{ qa }} {{ mp }} {{ ab }} ; ADD {{ q }} {{ mp }} {{ bb }} ; ADD {{ ra }} {{ mp }} {{ ab }} ; LD.MASK {{ mp }} {{ cr.m }} ;
    BLT.S {{ mp }} {{ NB }} row_{{ ph }}{{ a }} ;;
wrap_{{ ph }}{{ a }}:
    SET {{ mp }} CR0 ; ADD {{ qa }} {{ ab }} CR1 ; ADD {{ q }} {{ bb }} CR1 ;
    BGE.S {{ yp }} {{ YN if ph else YN0 }} {{ "done" if ph else "switch_" ~ a }} ;;
    ADD {{ wp }} {{ t }} CR1 ; ADD {{ t }} {{ t }} {{ K2N }} ; SET {{ ra }} {{ ab }} ; LD.MASK {{ zero }} {{ cr.m }} ;;
    LD.MULT R0 {{ wp }} {{ cr.wb }} ; B row_{{ ph }}{{ a }} ;;
k_{{ ph }}{{ a }}:
    INC {{ wp }} 1 ; SET {{ wi }} CR0 ; LD.MULT R1 {{ wp }} {{ cr.wb }} ; B c_{{ ph }}{{ a }} ;;
{%- endmacro %}
    SET {{ zero }} CR0 ; SET {{ s1 }} CR0 ; SET {{ yp }} CR0 ;;
    INC {{ s1 }} 128 ; SUB {{ t }} {{ zero }} CR1 ; SET {{ ab }} {{ XN1 }} ;;
    ADD {{ s2 }} {{ s1 }} {{ s1 }} ; SET {{ bb }} {{ N1 }} ;;
    ADD {{ s3 }} {{ s2 }} {{ s1 }} ; ADD {{ v }} {{ s2 }} {{ P }} ; BEQ {{ ACT }} CR0 wrap_00 ;;
    B wrap_01 ;;
{{ body(0, 1) }}
switch_1:
    SET {{ ab }} {{ N1 }} ; SET {{ bb }} {{ XN1 }} ; B wrap_11 ;;
{{ body(1, 1) }}
{{ body(0, 0) }}
switch_0:
    SET {{ ab }} {{ N1 }} ; SET {{ bb }} {{ XN1 }} ; B wrap_10 ;;
{{ body(1, 0) }}
done:
    HALT ;;
