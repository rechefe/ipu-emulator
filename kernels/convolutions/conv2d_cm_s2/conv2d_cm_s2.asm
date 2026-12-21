{#- ==========================================================================
    conv2d_cm_s2.asm -- channel-major stride-2 3x3 'same' Conv2d over x's 2x2 phase planes, y[o, q] = act(b[o] + SUM_{c, t} w[o, c, t] X_t[c, q + off_t]) on the pixels, 0 on the pad ring, FP32

    The small-channel stride-2 convolutions of YOLOv8n (stem 3 -> 16 at 640,
    16 -> 32 at 320, 32 -> 64 at 160), whose cin x 9 dot leaves conv2d_tm's
    lanes empty. PIXELS are in the lanes: a tap is one MULT.RC.VE (128 output
    pixels times the tap's weight). A stride-2 output lane must read every
    other input pixel, which no MULT window does, so x comes as its four
    phase planes X_ab[c, io, jo] = x[c, 2 io + a, 2 jo + b] (pack.py
    "phase_split", the converter cm_phase_split writes the same rows), each
    a cm plane of y's geometry (pitch Q = wo + 1, pad 1, nbq rows a channel).
    Then output element q = (io + 1) Q + 1 + jo reads, per input channel:
      T0 X00[q]          T1 X01[q - 1]       T2 X01[q]
      T3 X10[q - Q]      T4 X10[q]           T5 X11[q - Q - 1]
      T6 X11[q - Q]      T7 X11[q - 1]       T8 X11[q]
    (taps (1,1) (1,0) (1,2) (0,1) (2,1) (0,0) (0,2) (2,0) (2,2)): a stride-1
    conv whose 9 windows start 0, 1, Q or Q + 1 elements back.

    LAYOUT x rows: 4 lead rows (read only by masked lanes), then phase p (00,
    01, 10, 11) at 4 + p ph, channel c at + c nbq (ph = cin nbq). wb: two rows
    (R0, R1) a (o, chunk) of <= 28 channels (the first chunk takes the
    remainder), w[o, c, tap T] at lane 9 c' + T; the bias at lane 255 of
    chunk 0. m: R_MASK slot 0 (the pixels) of output block b at row b + 4.

    MAPPING: R_ACC = one output row (o, block b): seeded with the bias
    (MULT.EE, masked), then 9 masked taps a channel. A window starting
    d >= 0 elements back spans rows b - ceil(d / 128) .. b; with dh =
    ceil((Q + 1) / 128) (qa = dh - 1 picks the body) a channel loads 7 (qa
    0), 9 (qa 1) or 10 (qa 2) x rows, one a word, into fixed R_CYCLIC slots
    on a 9 (qa 0, 1) or 10 (qa 2) word period, software-pipelined so the
    next channel's first rows load under this one's last taps (every window
    pair sits in adjacent slots; a slot is reloaded in the word of its last
    read, MULT reading R_CYCLIC at cycle start). Per output row: 6 words of
    prologue (mask, R0, R1, the first rows, the seed), 9 or 10 a channel,
    3 more a weight chunk past the first, 3 to store and step.
    CYCLES: test_conv2d_cm_s2.expected_cycles (pinned against the emulator).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 wb, CR4 y, CR5 m, CR6 (2ph - dh |
    2ph - dh + 1), CR7 (3ph - dh | 3ph - dh + 1), CR8 (ph - 1 | ph), CR9
    (2ph | 3ph - 1), CR10 (3ph | nbq), CR11 (nbq + 4 | ph), CR12 (first nbq |
    28 nbq), CR13 (cout nbq - 1 | 2 nch), CR14 (lane0 = 128 dh - Q | qa + 3
    act). CR15.L = the default DS (mask fill 0), QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set KA = cr.ka ~ ".L" %}{% set KB = cr.ka ~ ".H" %}
{%- set KC = cr.kc ~ ".L" %}{% set KD = cr.kc ~ ".H" %}
{%- set PHM1 = cr.kp ~ ".L" %}{% set PH = cr.kp ~ ".H" %}
{%- set PH2 = cr.k2 ~ ".L" %}{% set PH3M1 = cr.k2 ~ ".H" %}
{%- set PH3 = cr.k3 ~ ".L" %}{% set NBQ = cr.k3 ~ ".H" %}
{%- set NBQL = cr.kn ~ ".L" %}{% set CINNB = cr.kn ~ ".H" %}
{%- set C1NB = cr.kch ~ ".L" %}{% set C28NB = cr.kch ~ ".H" %}
{%- set YLAST = cr.ky ~ ".L" %}{% set NCH2 = cr.ky ~ ".H" %}
{%- set LANE0 = cr.km ~ ".L" %}{% set MODE = cr.km ~ ".H" %}
{#- LR0..LR3: 0 128 256 384 (the slots), LR4 127, LR5 / LR8 per body, LR6 lane0, LR7 lane0 - 1 -#}
{%- set S = ["LR0", "LR1", "LR2", "LR3"] %}
{%- set wi = "LR9" %}      {#- R0 | R1 element of the tap -#}
{%- set t = "LR10" %}      {#- the load's x row -#}
{%- set r = "LR11" %}      {#- 4 + c nbq + b: channel c's row b in phase 00 -#}
{%- set yp = "LR12" %}     {#- y row, pre-offset -1 -#}
{%- set mp = "LR13" %}     {#- b + 4: the mask row -#}
{%- set cend = "LR14" %}   {#- r past the chunk's last channel -#}
{%- set wp = "LR15" %}     {#- weight row -#}

{%- macro MUL(rc) %}MULT.RC.VE {{ rc }} {{ wi }} 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD{% endmacro %}
{%- macro LDX(row, slot) %}LD.MULT.CYCLIC {{ row }} {{ cr.x }} {{ slot }}{% endmacro %}
{%- macro store(a) %}
{%- if a == 1 -%}
ACTIVATE.EXACT silu {{ DS }} {{ cr.y }} {{ yp }}
{%- else -%}
ACTIVATE.QUANTIZE identity {{ DS }} {{ QF }} {{ cr.y }} {{ yp }}
{%- endif -%}
{%- endmacro %}

{#- the c loop's words: (LR ops, load, MULT rc or None), last word branches -#}
{%- macro words(qa, lbl) %}
{%- if qa == 0 %}
{%- set ws = [
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH, LDX(t, S[1]), "LR2"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KA, LDX(t, S[0]), "LR4"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KB, LDX(t, S[1]), "LR1"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KC, LDX(t, S[0]), "LR6"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KD, LDX(t, S[1]), "LR1"),
    ("", "", "LR7"),
    ("ADD " ~ r ~ " " ~ r ~ " " ~ NBQ, "", "LR6"),
    ("", LDX(r, S[2]), "LR4"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PHM1, LDX(t, S[0]), "LR1"),
] %}
{%- elif qa == 1 %}
{%- set ws = [
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KA, LDX(t, S[2]), "LR3"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KB, LDX(t, S[3]), "LR4"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH2, LDX(t, S[1]), "LR1"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KC, LDX(t, S[0]), "LR8"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KD, LDX(t, S[1]), "LR1"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ NBQ, LDX(t, S[3]), "LR7"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH3 ~ " ; ADD " ~ r ~ " " ~ r ~ " " ~ NBQ, LDX(t, S[2]), "LR6"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PHM1, LDX(t, S[0]), "LR5"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH, LDX(t, S[1]), "LR2"),
] %}
{%- else %}
{%- set ws = [
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KA, LDX(t, S[0]), "LR0"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KB, LDX(t, S[1]), "LR5"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH2, LDX(t, S[2]), "LR3"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KC, LDX(t, S[0]), "LR6"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ KD, LDX(t, S[1]), "LR2"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH3M1, LDX(t, S[2]), "LR7"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH3 ~ " ; ADD " ~ r ~ " " ~ r ~ " " ~ NBQ, LDX(t, S[3]), "LR6"),
    ("", LDX(r, S[0]), "LR5"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PHM1, LDX(t, S[2]), "LR3"),
    ("ADD " ~ t ~ " " ~ r ~ " " ~ PH, LDX(t, S[3]), None),
] %}
{%- endif %}
{%- for ops, ld, rc in ws %}
{%- set parts = [] %}
{%- if rc %}{% set _ = parts.append("INC " ~ wi ~ " 1") %}{% endif %}
{%- if ops %}{% set _ = parts.append(ops) %}{% endif %}
{%- if ld %}{% set _ = parts.append(ld) %}{% endif %}
{%- if rc %}{% set _ = parts.append(MUL(rc)) %}{% endif %}
{%- if loop.last %}{% set _ = parts.append("BLT.S " ~ r ~ " " ~ cend ~ " " ~ lbl) %}{% endif %}
    {{ parts | join(" ; ") }} ;;
{%- endfor %}
{%- endmacro %}

{%- macro body(qa, a) %}
{%- set n = qa ~ "_" ~ a %}
{#- the first rows each body's channel 0 expects: (phase-00 row b, 01 row b - 1, 01 row b) -#}
{%- set pre = {0: ("LR2", "LR0", None), 1: ("LR3", "LR0", "LR1"), 2: ("LR0", "LR2", "LR3")}[qa] %}
{%- set bias = "LR8" if qa == 2 else "LR5" %}
{%- if qa == 2 %}
e_{{ n }}:
    ADD LR5 LR5 LR1 ; ADD LR8 LR4 LR1 ;;
{%- endif %}
row_{{ n }}:
    SET {{ r }} {{ mp }} ; SUB {{ wi }} LR0 CR1 ; LD.MASK {{ mp }} {{ cr.m }} ;;
    ADD {{ cend }} {{ mp }} {{ C1NB }} ; LD.MULT R0 {{ wp }} {{ cr.wb }} ; BGE.S {{ yp }} {{ YLAST }} done ;;
    INC {{ wp }} 1 ; LD.MULT R1 {{ wp }} {{ cr.wb }} ;;
    INC {{ wp }} 1 ; {{ LDX(r, pre[0]) }} ;;
{%- if pre[2] %}
    ADD {{ t }} {{ r }} {{ PHM1 }} ; {{ LDX(t, pre[1]) }} ;;
    ADD {{ t }} {{ r }} {{ PH }} ; {{ LDX(t, pre[2]) }} ;
    MULT.EE {{ bias }} CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
{%- else %}
    ADD {{ t }} {{ r }} {{ PHM1 }} ; {{ LDX(t, pre[1]) }} ;
    MULT.EE {{ bias }} CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
{%- endif %}
c_{{ n }}:
{{- words(qa, "c_" ~ n) }}
    ADD {{ t }} {{ mp }} {{ CINNB }} ; INC {{ yp }} 1 ; INC {{ mp }} 1 ; {{ store(a) }} ;;
    BLT.S {{ r }} {{ t }} k_{{ n }} ;;
    SUB {{ wp }} {{ wp }} {{ NCH2 }} ; BLT.S {{ mp }} {{ NBQL }} row_{{ n }} ;;
    SUB {{ mp }} {{ mp }} {{ NBQ }} ; ADD {{ wp }} {{ wp }} {{ NCH2 }} ; B row_{{ n }} ;;
k_{{ n }}:
    DEC {{ yp }} 1 ; DEC {{ mp }} 1 ; LD.MULT R0 {{ wp }} {{ cr.wb }} ;;
    INC {{ wp }} 1 ; ADD {{ cend }} {{ cend }} {{ C28NB }} ; LD.MULT R1 {{ wp }} {{ cr.wb }} ;;
    INC {{ wp }} 1 ; SUB {{ wi }} LR0 CR1 ; B c_{{ n }} ;;
{%- endmacro %}
    SET LR0 CR0 ; SET LR1 CR0 ; SET LR4 CR0 ;;
    INC LR1 128 ; INC LR4 127 ; SET LR6 {{ LANE0 }} ;;
    ADD LR2 LR1 LR1 ; ADD LR5 LR4 LR1 ; SUB LR7 LR6 CR1 ;;
    ADD LR3 LR2 LR1 ; ADD LR8 LR6 LR2 ; SET {{ mp }} CR0 ;;
    INC {{ mp }} 4 ; SET {{ wp }} CR0 ; SUB {{ yp }} LR0 CR1 ;;
    SET {{ t }} CR0 ;;
{%- for m in range(6) %}
    INC {{ t }} 1 ; BEQ {{ MODE }} {{ t }} {{ "e" if m % 3 == 2 else "row" }}_{{ m % 3 }}_{{ m // 3 }} ;;
{%- endfor %}
{%- for a in (0, 1) %}
{%- for qa in (0, 1, 2) %}
{{ body(qa, a) }}
{%- endfor %}
{%- endfor %}
done:
    HALT ;;
