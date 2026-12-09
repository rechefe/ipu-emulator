{#- ==========================================================================
    cm_phase_split.asm -- a cm plane (pad 1) to its four 2x2 phase planes, X_ab[c, io, jo] = x[c, 2 io + a, 2 jo + b], stored as conv2d_cm_s2's x rows, FP32

    conv2d_cm_s2 reads a stride-2 input as four phase planes, each a cm
    plane of its output's geometry (pitch Q = wo + 1, pad 1). This is the
    re-layout from the cm plane a C2f block (or the stem) writes (pitch P =
    w + 1, P odd: w even).

    PASS 1 (4 words a Z row pair): the whole x stream decimated, Z0[d] =
    x[2 d], Z1[d] = x[2 d + 1]: two MULT.RC.VE x 1.0 an x row, ACC.STRIDE 64
    on | on_inv into R_ACC lanes 0..63 (x row 2 z) and 64..127 (2 z + 1),
    one store each a Z row (Z0 at row 4 + z, Z1 at zr + 4 + z). With P odd,
    pixel (2 io + a, 2 jo + b) of channel c sits at Z element c nb 64 +
    io P + jo + K_ab (Z_{(a + b) % 2}; K = Q, Q, P, P + 1).
    PASS 2 (per phase, channel and y block B): y element q = 128 B + l of
    plane row io reads Z element W0 + l + (io - r0)(Q - 1), W0 = c nb 64 +
    K' + 128 B + r0 (Q - 1), r0 = the row of lane 0. So the block is S = 2
    (Q >= 128) or 3 masked MULT windows (R_MASK slot s: the lanes of row
    r0 + s), Q - 1 elements apart, over the 4 Z rows from W0's (R_CYCLIC
    slot = Z row % 4, so the window index is W0 % 512); one store. W0
    steps by 128 a block, plus Q - 1 each time r0 steps (rem = 128 B % Q).

    CYCLES: walk.py replays the program word by word (test_cm_phase_split
    pins it against the emulator).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 y, CR4 z (scratch), CR5 m, CR6 (4 - dq
    | 128 dq - Q), CR7 (128 (4 - dq) | Q), CR8 (q1 | q2) with Q - 1 = 128 q1
    + q2, CR9 (128 q1 | Q - 1), CR10 (nb // 2 | 64 (nb % 2)), CR11 (128
    (nb // 2 % 4) | channels), CR12 (nbq | 3 + nz), CR13 (zr | S - 2).
    CR15.L = the default DS, QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DQ = "CR15.L CR0.L" %}
{%- set R00 = cr.c00 ~ ".L" %}{% set L00 = cr.c00 ~ ".H" %}
{%- set S00 = cr.c01 ~ ".L" %}{% set Q = cr.c01 ~ ".H" %}
{%- set Q1 = cr.cq ~ ".L" %}{% set Q2 = cr.cq ~ ".H" %}
{%- set Q128 = cr.cq2 ~ ".L" %}{% set QM1 = cr.cq2 ~ ".H" %}
{%- set NBR = cr.cnb ~ ".L" %}{% set NBL = cr.cnb ~ ".H" %}
{%- set NBRS = cr.cnb2 ~ ".L" %}{% set CH = cr.cnb2 ~ ".H" %}
{%- set NBQ = cr.cnz ~ ".L" %}{% set ZL = cr.cnz ~ ".H" %}
{%- set ZR = cr.cm ~ ".L" %}{% set SF = cr.cm ~ ".H" %}
{%- macro ST(row) %}ACTIVATE.QUANTIZE identity {{ DQ }} {{ cr.y }} {{ row }}{% endmacro %}
{%- macro MV(rc, slot) %}MULT.RC.VE {{ rc }} CR1 {{ slot }} LR0 {{ DQ }}{% endmacro %}
{#- pass 2 LRs: 2 rc, 3 the load's Z row, 4 its slot, 5 W0's Z row, 6 W0 % 128,
    7 W0's slot, 8 rem, 9 block B, 10 y row, 11..13 the channel's (5, 6, 7), 14 channel -#}
{%- macro block(p, s) %}
b{{ s }}_{{ p }}:
    SET LR3 LR5 ; SET LR4 LR7 ; SET LR2 LR7 ; LD.MASK LR9 {{ cr.m }} ;;
    INC.MODP2 LR2 LR6 9 ; INC LR10 1 ; INC LR9 1 ; LD.MULT.CYCLIC LR3 {{ cr.z }} LR4 ;;
    INC LR3 1 ; INC.MODP2 LR4 LR1 9 ; INC LR5 1 ; LD.MULT.CYCLIC LR3 {{ cr.z }} LR4 ;;
    INC LR3 1 ; INC.MODP2 LR4 LR1 9 ; INC.MODP2 LR7 LR1 9 ; LD.MULT.CYCLIC LR3 {{ cr.z }} LR4 ;
    {{ MV("LR2", 0) }} ; ACC.ADD.FIRST ;;
    INC LR3 1 ; INC.MODP2 LR4 LR1 9 ; ADD LR8 LR8 LR1 ; LD.MULT.CYCLIC LR3 {{ cr.z }} LR4 ;;
{%- for k in range(1, s) %}
    INC.MODP2 LR2 {{ QM1 }} 9 ; {{ MV("LR2", k) }} ; ACC.ADD ;{% if k == s - 1 %} {{ ST("LR10") }} ; BGE.S LR9 {{ NBQ }} ce_{{ p }} ;{% endif %};
{%- endfor %}
e{{ s }}_{{ p }}:
    BLT.S LR8 {{ Q }} b{{ s }}_{{ p }} ;;
    SUB LR8 LR8 {{ Q }} ; ADD LR6 LR6 {{ Q2 }} ; ADD LR5 LR5 {{ Q1 }} ;;
    INC.MODP2 LR7 {{ Q128 }} 9 ; BLT.S LR6 LR1 e{{ s }}_{{ p }} ;;
    SUB LR6 LR6 LR1 ; INC LR5 1 ; INC.MODP2 LR7 LR1 9 ; B e{{ s }}_{{ p }} ;;
{%- endmacro %}
{#- pass 1 -#}
    SET LR0 CR0 ; SET LR1 CR0 ; SET LR3 CR0 ;;
    INC LR1 128 ; SET LR7 CR0 ; SET LR6 CR0 ; LD.MASK LR0 {{ cr.m }} ;;
    ADD LR9 LR1 LR1 ; INC LR7 2 ; INC LR6 3 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR0 ;;
    INC LR3 1 ; SET LR4 LR1 ; SET LR2 CR0 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR1 ;;
    ADD LR5 LR9 LR1 ;;
p1:
    INC LR3 1 ; INC.MODP2 LR4 LR1 9 ; INC.MODP2 LR5 LR9 9 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR4 ;
    {{ MV("LR2", 7) }} ; ACC.STRIDE 64 on off LR0 ;;
    INC LR3 1 ; INC.MODP2 LR4 LR1 9 ; INC LR6 1 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR4 ;
    {{ MV("LR5", 7) }} ; ACC.STRIDE 64 on off LR7 ; ACTIVATE.QUANTIZE identity {{ DQ }} {{ cr.z }} LR6 ;;
    ADD LR8 LR6 {{ ZR }} ; {{ MV("LR2", 7) }} ; ACC.STRIDE 64 on_inv off LR0 ;;
    INC.MODP2 LR2 LR9 9 ; {{ MV("LR5", 7) }} ; ACC.STRIDE 64 on_inv off LR7 ;
    ACTIVATE.QUANTIZE identity {{ DQ }} {{ cr.z }} LR8 ; BLT.S LR6 {{ ZL }} p1 ;;
{#- pass 2 -#}
    SET LR10 CR0 ;;
    INC LR10 3 ;;
{%- for p in range(4) %}
{%- if p == 0 %}
    SET LR11 {{ R00 }} ; SET LR12 {{ L00 }} ; SET LR13 {{ S00 }} ;;
{%- elif p == 1 %}
    SET LR11 {{ R00 }} ; SET LR12 {{ L00 }} ; SET LR13 {{ S00 }} ;;
    ADD LR11 LR11 {{ ZR }} ;;
{%- elif p == 2 %}
    SET LR11 {{ ZR }} ; SET LR12 CR0 ; ADD LR13 LR1 LR1 ;;
    INC LR11 3 ; INC LR12 127 ; ADD LR13 LR13 LR1 ;;
{%- else %}
    SET LR11 CR0 ; SET LR12 CR0 ; SET LR13 CR0 ;;
    INC LR11 4 ;;
{%- endif %}
    SET LR14 CR0 ;;
ch_{{ p }}:
    SET LR5 LR11 ; SET LR6 LR12 ; SET LR7 LR13 ;;
    SET LR8 CR0 ; SET LR9 CR0 ; BEQ {{ SF }} CR0 b2_{{ p }} ;;
{{ block(p, 3) }}
{{ block(p, 2) }}
ce_{{ p }}:
    INC LR14 1 ; ADD LR12 LR12 {{ NBL }} ; ADD LR11 LR11 {{ NBR }} ;;
    INC.MODP2 LR13 {{ NBRS }} 9 ; BLT.S LR12 LR1 ck_{{ p }} ;;
    SUB LR12 LR12 LR1 ; INC LR11 1 ; INC.MODP2 LR13 LR1 9 ;;
ck_{{ p }}:
    BLT.S LR14 {{ CH }} ch_{{ p }} ;;
{%- endfor %}
    HALT ;;
