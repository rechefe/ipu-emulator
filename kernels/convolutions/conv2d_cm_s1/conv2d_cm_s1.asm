{#- ==========================================================================
    conv2d_cm_s1.asm -- channel-major stride-1 3x3 'same' Conv2d on the pad-1 cm plane, y[o, q] = act(b[o] + SUM_{c, dh, dw} w[o, c, dh, dw] x[c, q + (dh - 1) P + dw - 1]) on the pixels, 0 on the pad ring, FP32

    Dense 3x3 convs whose cout part-fills conv2d_tm's channel lanes (YOLOv8n's
    Detect cls branch: cout 80, 62.5% of the lanes there). PIXELS are in the
    lanes: a tap is one MULT.RC.VE, 128 output pixels times the tap's weight,
    so every MAC word is full whatever cout is. In and out is pwconv2d_cm's
    cm plane at pad 1 (pitch P = w + 1, nb rows a channel, ring zero), so the
    convs chain with each other and with pwconv2d_cm / dwconv2d_cm, no repack.

    MAPPING: R_ACC = one output row (o, block b): seeded with the bias
    (MULT.EE, masked to the block's pixels), then 9 masked taps a channel.
    Output element q reads x[c, q + d], d in {0, +-1, +-(P - 1), +-P,
    +-(P + 1)}: with P <= 127 the windows lie in rows b - 1, b, b + 1 of the
    channel, held in R_CYCLIC slots 384 (B0), 0 (B1), 128 (B2), so tap d's
    window starts at element d mod 512: one LR (v) walks the 8 nonzero
    starts, d = 0 uses LR0. A pixel's window never leaves the plane, so the
    out-of-plane rows (b - 1 at b = 0, b + 1 at b = nb - 1) feed masked
    lanes only: block 0 reads row 0 as its "b - 1" row.
    TAP ORDER per channel (words w0 .. w8): d = P - 1, P, P + 1, 1 (B1, B2),
    0 (B1), -1, -P + 1, -P, -P - 1 (B0, B1); loads: w0 B0 <- (c, b - 1)
    (walk q), w4 B2 <- (c + 1, b + 1) (B2's last read is w3), w8 B1 <- (c +
    1, b) (walk r). The weights: R0 | R1 hold a chunk of 28 channels x 9
    taps; wi steps one lane a tap (INC), the chunk's last tap at lane 252.

    CYCLES = 6 + act + 3 cout + cout nb (9 cin + 2 nch + 4)
             (test_conv2d_cm_s1.expected_cycles, pinned against the emulator)
    a row: 9 cin taps, nch chunk ends (store + the next R0), nch - 1 R1
    reloads, 2 to step, 3 of prologue (R1, the B rows, the seed); a wrap
    (next o) 3. YOLOv8n P3 cls 3x3 64 -> 80 at 80 x 80: 2.44 M (conv2d_tm
    3.75 M), 80 -> 80: 3.04 M (4.66 M).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 wb, CR4 y, CR5 m, CR6 (P - 1 | P - 2),
    CR7 (511 | 251), CR8 (nb | nb + 1), CR9 (2 nch | 2 nch - 1), CR10 (252 -
    9 first | act), CR11 cout nb. CR15.L = the default DS (mask fill 0), QF
    CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set PM1 = cr.tap ~ ".L" %}{% set PM2 = cr.tap ~ ".H" %}
{%- set K511 = cr.k511 ~ ".L" %}{% set KEND = cr.k511 ~ ".H" %}
{%- set NB = cr.nbs ~ ".L" %}{% set NB1 = cr.nbs ~ ".H" %}
{%- set K2N = cr.chs ~ ".L" %}{% set K2NM1 = cr.chs ~ ".H" %}
{%- set WI0 = cr.wia ~ ".L" %}{% set ACT = cr.wia ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: slot B1, the d = 0 window, mask shift -#}
{%- set b2 = "LR1" %}      {#- 128: slot B2 (row b + 1) -#}
{%- set b0 = "LR2" %}      {#- 384: slot B0 (row b - 1) -#}
{%- set v = "LR3" %}       {#- the tap's window start, d mod 512 -#}
{%- set wi = "LR4" %}      {#- R0 | R1 element of the tap -#}
{%- set r = "LR5" %}       {#- x row of the B2 / B1 loads -#}
{%- set q = "LR6" %}       {#- x row of the B0 load -#}
{%- set yp = "LR7" %}      {#- y row o nb + b -#}
{%- set mp = "LR8" %}      {#- b: the mask row -#}
{%- set wp = "LR9" %}      {#- the last weight row loaded -#}
{%- set t = "LR10" %}      {#- the row's last chunk's R1 row - 2: wp0 + 2 nch - 1 -#}

{%- macro MUL(rc) %}MULT.RC.VE {{ rc }} {{ wi }} 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD{% endmacro %}
{%- macro LDX(row, slot) %}LD.MULT.CYCLIC {{ row }} {{ cr.x }} {{ slot }}{% endmacro %}
{%- macro store(a) %}
{%- if a == 1 -%}
ACTIVATE.EXACT silu {{ DS }} {{ cr.y }} {{ yp }}
{%- else -%}
ACTIVATE.QUANTIZE identity {{ DS }} {{ QF }} {{ cr.y }} {{ yp }}
{%- endif -%}
{%- endmacro %}

{%- macro body(a) %}
row_{{ a }}:
    INC {{ wp }} 1 ; LD.MULT R1 {{ wp }} {{ cr.wb }} ;;
    SET {{ wi }} {{ WI0 }} ; {{ LDX(r, b2) }} ;
    MULT.EE {{ wi }} CR1 0 {{ zero }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    DEC {{ r }} 1 ; {{ LDX(r, zero) }} ;;
c_{{ a }}:
    INC {{ wi }} 1 ; SET {{ v }} {{ PM1 }} ; ADD {{ q }} {{ q }} {{ NB }} ; {{ LDX(q, b0) }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; INC {{ v }} 1 ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; INC {{ v }} 1 ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SET {{ v }} CR1 ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; ADD {{ r }} {{ r }} {{ NB1 }} ; {{ LDX(r, b2) }} ; {{ MUL(zero) }} ;;
    INC {{ wi }} 1 ; SET {{ v }} {{ K511 }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; SUB {{ v }} {{ v }} {{ PM2 }} ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; DEC {{ v }} 1 ; {{ MUL(v) }} ;;
    INC {{ wi }} 1 ; DEC {{ v }} 1 ; DEC {{ r }} 1 ; {{ LDX(r, zero) }} ; {{ MUL(v) }} ;
    BLT.S {{ wi }} {{ KEND }} c_{{ a }} ;;
{#- a chunk's end: store (final at the last chunk), the next chunk's R0 -#}
    INC {{ wp }} 1 ; LD.MULT R0 {{ wp }} {{ cr.wb }} ; {{ store(a) }} ; BLT.S {{ wp }} {{ t }} k_{{ a }} ;;
    INC {{ yp }} 1 ; INC {{ mp }} 1 ; SUB {{ wp }} {{ t }} {{ K2NM1 }} ; LD.MULT R0 {{ wp }} {{ cr.wb }} ;;
    SUB {{ q }} {{ mp }} {{ NB1 }} ; ADD {{ r }} {{ mp }} CR1 ; LD.MASK {{ mp }} {{ cr.m }} ;
    BLT.S {{ mp }} {{ NB }} row_{{ a }} ;;
wrap_{{ a }}:
    SET {{ mp }} CR0 ; SET {{ r }} CR1 ; SUB {{ q }} {{ zero }} {{ NB }} ; BGE.S {{ yp }} {{ cr.yn }} done ;;
    ADD {{ wp }} {{ t }} CR1 ; ADD {{ t }} {{ t }} {{ K2N }} ; LD.MASK {{ zero }} {{ cr.m }} ;;
    LD.MULT R0 {{ wp }} {{ cr.wb }} ; B row_{{ a }} ;;
k_{{ a }}:
    INC {{ wp }} 1 ; SET {{ wi }} CR0 ; LD.MULT R1 {{ wp }} {{ cr.wb }} ; B c_{{ a }} ;;
{%- endmacro %}
    SET {{ zero }} CR0 ; SET {{ b2 }} CR0 ; SET {{ yp }} CR0 ;;
    INC {{ b2 }} 128 ; SUB {{ t }} {{ zero }} CR1 ;;
    ADD {{ b0 }} {{ b2 }} {{ b2 }} ;;
    ADD {{ b0 }} {{ b0 }} {{ b2 }} ; BEQ {{ ACT }} CR0 wrap_0 ;;
    B wrap_1 ;;
{{ body(1) }}
{{ body(0) }}
done:
    HALT ;;
