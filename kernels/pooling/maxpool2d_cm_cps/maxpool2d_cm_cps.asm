{#- ==========================================================================
    maxpool2d_cm_cps.asm -- channel-major MaxPool2d(3, stride 2, padding 1) from 8 phase sub-images straight into conv2d_cm_cps's column-phase-split cm planes, FP32

    y[c, i, j] = MAX over the 3 x 3 window of x[c, 2 i - 1 .., 2 j - 1 ..],
    torch's -inf padding, for an image [c, 2 h, 4 w] pooled to [c, h, 2 w].
    The ResNet stem's pool: the stem (pwconv2d_cm over host patches) lays
    its pixels out as x (pack.py to_sub: the host orders the patches), and y
    is conv2d_cm_cps's x, so layer1 enters cm with no conversion.

    LAYOUT (pack.py)
      x  8 sub-images a channel, S10 S11 S12 S13 S00 S01 S02 S03 (Saq: the
         pixels (2 i + a, 4 m + q)), each a plane in y's frame (pixel (i, m)
         at element (i + 1) P + 1 + m, P = w + 1); frame row f of sub-image
         k at x row 8 (c nbx + f) + k. Ring elements hold the clamped pixel.
      y  2 c cm planes at pad 1, nb rows each: phase 0's c, then phase 1's.
      m  the R_MASK rows of one y plane (row nb = row 0).

    TAPS. Output (i, 2 m) reads S00, S01 (m), S03 (m - 1) in rows S1 (i -
    1), S0 (i), S1 (i); (i, 2 m + 1) reads S01, S02, S03 (m). In y's frame
    a tap is the sub-image's window at element offset d in {0, -1, -P,
    -P - 1} of the output row: rows b - 1 and b of the sub-image. PIXELS
    are in the lanes: a tap is MULT (x 1.0, masked to the row's pixels) +
    ACC.MAX, 9 a row; ring lanes are 0 from every tap's mask fill.
    ITERATION (c, b): both phases' row b, 18 taps, 13 x rows + 1 mask row
    loaded (R_CYCLIC: pair A in slots 0 | 128, pair B 256 | 384; Ra = R0 |
    R1 a third pair, MULT.VE windows):
      t1  S10 d 0  A 128      t10 S11 d 0   A 128
      t2  S10 d -P A 128-P    t11 S11 d -P  A 128-P
      t3  S00 d 0  A 128      t12 S01 d 0   R0
      t4  S03 d -1 Ra 127     t13 S13 d 0   B 384
      t5  S13 d -1 B 383      t14 S13 d -P  B 384-P
      t6  S13 -P-1 B 383-P    t15 S03 d 0   R1
      t7  S01 d 0  R0         t16 S02 d 0   A 0
      t8  S11 d 0  A 128      t17 S12 d 0   B 384
      t9  S11 d -P A 128-P    t18 S12 d -P  B 384-P
      (t9 stores phase 0's row, t18 phase 1's: ACTIVATE reads R_ACC forwarded)
    LOADS (word: slot <- sub-image row; b + 1 rows feed the next iteration)
      w1 256 <- S13 b-1   w2 128 <- S00 b   w3 384 <- S13 b   w4 R0 <- S01 b
      w5 0 <- S11 b-1     w6 128 <- S11 b   w11 0 <- S02 b    w12 R0 <- S03 b
      w13 128 <- S10 b+1  w14 256 <- S12 b-1  w15 384 <- S12 b  w16 0 <- S10 b
      w17 R1 <- S03 b+1   w18 the mask row b + 1
    Each load lands at or after its slot's last read (MULT reads at cycle
    start, a load is visible one word later). One LR (a) walks the 13 rows
    with INC / DEC. The first iteration (c = 0, b = 0) is peeled: its b - 1
    rows are row b (the only lanes they reach are ring lanes, so every
    other channel's b = 0 reads the channel before's last row). A channel
    is nbx iterations; when nb = nbx + 1 its last y row (all ring) is
    stored 0 from the all-zero mask row nbx. The last iteration's b + 1
    loads reach 8 rows past x (overhead rows, unused).

    CYCLES = 6 + kx + 18 c nbx + c (2 + kx), kx = nb - nbx (0 or 1)
             (test_maxpool2d_cm_cps.expected_cycles, pinned against the
             emulator): 5 of prologue, 18 an iteration, 2 + kx a channel's
             end, the last channel's extra test (kx) and HALT.

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 y, CR4 m, CR5 (128 | 256), CR6 (384 |
    128 - P), CR7 (127 | 384 - P), CR8 (383 | 383 - P), CR9 (nbx - 1 | c nb
    - 1), CR10.L kx. CR15.L = the default DS (mask fill 0), QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set zero = "LR0" %}    {#- 0: slot 0, R0's window, mask shift -#}
{%- set s1 = "LR1" %}      {#- 128: slot 1, A's d = 0 window, R1's window -#}
{%- set s2 = "LR2" %}      {#- 256 -#}
{%- set s3 = "LR3" %}      {#- 384: B's d = 0 window -#}
{%- set ka = "LR4" %}      {#- 128 - P -#}
{%- set kr = "LR5" %}      {#- 127: Ra's d = -1 window -#}
{%- set kb = "LR6" %}      {#- 384 - P -#}
{%- set kc = "LR7" %}      {#- 383 -#}
{%- set kd = "LR8" %}      {#- 383 - P -#}
{%- set a = "LR9" %}       {#- the x row loaded -#}
{%- set y0 = "LR10" %}     {#- phase 0's y row c nb + b -#}
{%- set y1 = "LR11" %}     {#- phase 1's y row (c + c_n) nb + b -#}
{%- set mp = "LR12" %}     {#- b (the mask row b + 1 at w18) -#}

{%- macro MRC(win) %}MULT.RC.VE {{ win }} CR1 0 {{ zero }} {{ DS }} {{ QF }}{% endmacro %}
{%- macro MVE(win) %}MULT.VE {{ win }} CR1 0 {{ zero }} {{ DS }} {{ QF }}{% endmacro %}
{%- macro store(yr) %}ACTIVATE.QUANTIZE identity {{ DS }} {{ QF }} {{ cr.y }} {{ yr }}{% endmacro %}
{%- macro step(d) %}{% if d > 0 %}INC {{ a }} {{ d }}{% else %}DEC {{ a }} {{ -d }}{% endif %}{% endmacro %}

{#- the 18 words: (tap, ACC op, load (kind, slot, row from R = 8 b, peeled row)) -#}
{%- set taps = [
    (MRC(s1), "ACC.MAX.FIRST", ("c", s2, -5, 3)),
    (MRC(ka), "ACC.MAX", ("c", s1, 4, 4)),
    (MRC(s1), "ACC.MAX", ("c", s3, 3, 3)),
    (MVE(kr), "ACC.MAX", ("r", "R0", 5, 5)),
    (MRC(kc), "ACC.MAX", ("c", zero, -7, 1)),
    (MRC(kd), "ACC.MAX", ("c", s1, 1, 1)),
    (MVE(zero), "ACC.MAX", None),
    (MRC(s1), "ACC.MAX", None),
    (MRC(ka), "ACC.MAX", None),
    (MRC(s1), "ACC.MAX.FIRST", None),
    (MRC(ka), "ACC.MAX", ("c", zero, 6, 6)),
    (MVE(zero), "ACC.MAX", ("r", "R0", 7, 7)),
    (MRC(s3), "ACC.MAX", ("c", s1, 8, 8)),
    (MRC(kb), "ACC.MAX", ("c", s2, -6, 2)),
    (MVE(s1), "ACC.MAX", ("c", s3, 2, 2)),
    (MRC(zero), "ACC.MAX", ("c", zero, 0, 0)),
    (MRC(s3), "ACC.MAX", ("r", "R1", 15, 15)),
    (MRC(kb), "ACC.MAX", None),
] %}

{%- macro body(peel) %}
{%- set ns = namespace(row=7) %}
{%- for tap, accop, ld in taps %}
{%- set w = loop.index %}
{%- set parts = [] %}
{%- if ld %}{% set row = ld[3] if peel else ld[2] %}{% if row != ns.row %}{% set _ = parts.append(step(row - ns.row)) %}{% endif %}{% set ns.row = row %}{% endif %}
{%- if w == 9 %}{% set _ = parts.append("INC " ~ y0 ~ " 1") %}{% endif %}
{%- if w == 18 %}{% set _ = parts.extend(["INC " ~ y1 ~ " 1", "INC " ~ mp ~ " 1", "LD.MASK " ~ mp ~ " " ~ cr.m]) %}{% endif %}
{%- if ld %}{% if ld[0] == "c" %}{% set _ = parts.append("LD.MULT.CYCLIC " ~ a ~ " " ~ cr.x ~ " " ~ ld[1]) %}{% else %}{% set _ = parts.append("LD.MULT " ~ ld[1] ~ " " ~ a ~ " " ~ cr.x) %}{% endif %}{% endif %}
{%- set _ = parts.extend([tap, accop]) %}
{%- if w == 9 %}{% set _ = parts.append(store(y0)) %}{% endif %}
{%- if w == 18 %}{% set _ = parts.append(store(y1)) %}{% set _ = parts.append(("BGE.S " ~ mp ~ " " ~ cr.lims ~ ".L chan_end") if peel else ("BLT.S " ~ mp ~ " " ~ cr.lims ~ ".L iter")) %}{% endif %}
    {{ parts | join(" ; ") }} ;;
{%- endfor %}
{%- endmacro %}
    SET {{ zero }} CR0 ; SET {{ a }} CR0 ; SET {{ s1 }} {{ cr.k1 }}.L ; LD.MULT.CYCLIC {{ a }} {{ cr.x }} {{ zero }} ;;
    SET {{ s2 }} {{ cr.k1 }}.H ; SET {{ s3 }} {{ cr.k2 }}.L ; SET {{ ka }} {{ cr.k2 }}.H ; LD.MULT.CYCLIC {{ a }} {{ cr.x }} {{ s1 }} ;;
    INC {{ a }} 7 ; SET {{ kr }} {{ cr.k3 }}.L ; SET {{ kb }} {{ cr.k3 }}.H ; LD.MULT R0 {{ a }} {{ cr.x }} ;;
    SET {{ kc }} {{ cr.k4 }}.L ; SET {{ kd }} {{ cr.k4 }}.H ; SET {{ mp }} CR0 ; LD.MULT R1 {{ a }} {{ cr.x }} ;;
    SUB {{ y0 }} {{ zero }} CR1 ; SET {{ y1 }} {{ cr.lims }}.H ; LD.MASK {{ mp }} {{ cr.m }} ;;
{{- body(true) }}
iter:
{{- body(false) }}
chan_end:
    {{ MVE(zero) }} ; ACC.MAX.FIRST ; BEQ {{ cr.kx }}.L CR0 next ;;
    INC {{ y0 }} 1 ; {{ store(y0) }} ;;
    INC {{ y1 }} 1 ; SET {{ mp }} CR0 ; LD.MASK {{ mp }} {{ cr.m }} ; {{ store(y1) }} ; BLT.S {{ y0 }} {{ cr.lims }}.H iter ;;
next:
    SET {{ mp }} CR0 ; LD.MASK {{ mp }} {{ cr.m }} ; BLT.S {{ y0 }} {{ cr.lims }}.H iter ;;
    HALT ;;
