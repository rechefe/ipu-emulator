{#- ==========================================================================
    dwconv2d_cm.asm -- channel-major depthwise Conv2d (stride 1, k 3 / 5, 'same'), y[c, q] = act(b[c] + SUM_{dh, dw} w[c, dh, dw] x[c, q + (dh - kp) pitch + dw - kp]) on the pixels, 0 on the pad ring, FP32

    The small-channel MBConv depthwise convolutions (EfficientNet-B0 / B3
    stride-1 blocks at 24..288 channels, 12 x 12 .. 150 x 150: NoMaD, RT-1),
    on pwconv2d_cm's cm plane, so expand -> depthwise -> project stays
    channel-major with no repack. PIXELS are in the lanes: a tap is one
    MULT.RC.VE (128 pixels times the tap's weight), every lane full.

    LAYOUT cm plane (pack.py "cm_plane", pwconv2d_cm's): channel c is nb
    rows, pixel (i, j) at element (i + pad) pitch + pad + j of its block,
    pitch = w + pad, nb = ceil(((h + 2 pad) pitch + pad) / 128), every
    other element zero in x and stored zero in y. kp = (k - 1) / 2 <= pad.
      wb  ["channels", "k * k + 1"] (torch's [C, 1, k, k] flattened, then
          the bias): one row a channel (element dh k + dw, the bias at k k),
          one zero row (the last weight prefetch).
      m   scratch, nb + 1 rows: R_MASK slot 0 of block b (bit = pixel) in the
          row's first 16 bytes; row nb = row 0.

    MAPPING: the channels' blocks form one stream R = c nb + b. Block R
    reads elements 128 R - D .. 128 R + 127 + D, D = kp pitch + kp: rows
    R + lo .. R + hi (lo = -ceil(D / 128), hi = (127 + D) // 128), row r in
    R_CYCLIC slot r % 4, the tap at element 128 R + off (mod 512). Each block
    loads ONE new row, R + hi, at its first dh = 1 tap: its slot held row
    R + hi - 4, which only dh = 0 taps read (5 rows: geometry_ok). Every
    MULT is masked by block b's R_MASK: pad lanes, the only ones that reach
    a neighbouring channel, the rows before the stream (never loaded) or
    past it (overhead rows), come out exactly 0. Channel c's weights sit in
    R0 (one load a channel); the seed is the bias broadcast (MULT.EE, masked).

    WORDS per block: S (seed) + k k taps (MULT + ACC.ADD; the last stores
    act(R_ACC) and loads the next block's mask); per channel T (weights).
    CYCLES = 7 + hi + mode + channels (1 + nb (k k + 1)), mode = act + 4
    (k == 5) (test_dwconv2d_cm pins it). SLOT FLOOR: MULT, k k + 1 a block
    (the seed is a MULT: there is no vector add); LOAD is 2 a block. Util =
    k k / (k k + 1) times the plane fill h w / (128 nb): 3 x 3 at 150 x 150
    88%, at 48 x 48 81%.

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 wb, CR4 y, CR5 m, CR6 k k, CR7
    nb - 1, CR8 channels nb - 1, CR9 hi - 2, CR10 384 + D (rc before the
    first S), CR11 128 - 2 D (rc, last tap -> next S), CR12 pitch - 2 kp,
    CR13 mode (act 0 identity, 1 silu, 2 relu, 3 relu6; + 4 at k 5).
    CR15.L = the default DS (mask fill 0), QF CR0.L. The program sets every
    LR it reads; R_ACC is seeded by .FIRST.

    STRIDE 2 is not in this binary: a cm output lane must take every other
    input element (and every other row), which no MULT window does; see the
    family notes (ACC.STRIDE decimation of a stride-1 pass over the even
    rows, or a tm kernel for the s2 layers).

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set zero = "LR0" %}
{%- set c128 = "LR1" %}
{%- set mp = "LR2" %}      {#- mask row = block b -#}
{%- set bi = "LR3" %}      {#- R0 element of the bias (= k k) -#}
{%- set xr = "LR4" %}      {#- x row loaded last (R + hi) -#}
{%- set sl = "LR5" %}      {#- its R_CYCLIC slot -#}
{%- set rc = "LR6" %}      {#- R_CYCLIC element of the tap -#}
{%- set yp = "LR7" %}      {#- y row, pre-offset -1 -#}
{%- set wp = "LR8" %}      {#- weight row = channel -#}
{%- set d = "LR9" %}       {#- dispatch counter -#}
{%- set wi = "LR10" %}     {#- R0 element of the tap -#}
{%- set FNS = ["identity", "silu", "relu", "relu6"] %}
{%- set MUL = "MULT.RC.VE " ~ rc ~ " " ~ wi ~ " 0 " ~ zero ~ " " ~ DS ~ " " ~ QF %}

{%- macro store(a) %}
{%- if a == 1 -%}
ACTIVATE.EXACT silu {{DS}} {{cr.y}} {{yp}}
{%- else -%}
ACTIVATE.QUANTIZE {{FNS[a]}} {{DS}} {{QF}} {{cr.y}} {{yp}}
{%- endif -%}
{%- endmacro %}

{%- macro body(k, a) %}
{%- set n = a + 4 * ((k - 3) // 2) %}
s_{{n}}:
    ADD {{rc}} {{rc}} {{cr.back}} ; SUB {{wi}} {{zero}} CR1 ;
    MULT.EE {{bi}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
{%- for t in range(k * k) %}
{%- set ops = ["INC " ~ wi ~ " 1"] %}
{%- if t == 0 %}
{%- set _ = ops.extend(["INC " ~ xr ~ " 1", "INC.MODP2 " ~ sl ~ " " ~ c128 ~ " 9"]) %}
{%- elif t % k == 0 %}
{%- set _ = ops.append("ADD " ~ rc ~ " " ~ rc ~ " " ~ cr.step) %}
{%- else %}
{%- set _ = ops.append("INC " ~ rc ~ " 1") %}
{%- endif %}
{%- if t == k * k - 2 %}{% set _ = ops.append("INC " ~ yp ~ " 1") %}{% endif %}
{%- if t == k * k - 1 %}
    {{ ops | join(" ; ") }} ; INC {{mp}} 1 ; LD.MASK {{mp}} {{cr.m}} ;
    {{MUL}} ; ACC.ADD ; {{ store(a) }} ; BLT.S {{mp}} {{cr.nbm1}} s_{{n}} ;;
{%- elif t == k %}
    {{ ops | join(" ; ") }} ; LD.MULT.CYCLIC {{xr}} {{cr.x}} {{sl}} ; {{MUL}} ; ACC.ADD ;;
{%- else %}
    {{ ops | join(" ; ") }} ; {{MUL}} ; ACC.ADD ;;
{%- endif %}
{%- endfor %}
t_{{n}}:
    INC {{wp}} 1 ; SET {{mp}} CR0 ; LD.MULT R0 {{wp}} {{cr.wb}} ; BLT.S {{yp}} {{cr.ylast}} s_{{n}} ;;
    HALT ;;
{%- endmacro %}
    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{mp}} CR0 ;;
    INC {{c128}} 128 ; SET {{bi}} {{cr.kk}} ; SUB {{xr}} {{zero}} CR1 ; LD.MASK {{mp}} {{cr.m}} ;;
    ADD {{sl}} {{c128}} {{c128}} ; SET {{rc}} {{cr.rcinit}} ; SUB {{yp}} {{zero}} CR1 ;;
    ADD {{sl}} {{sl}} {{c128}} ; SUB {{wp}} {{zero}} CR1 ; SET {{d}} CR0 ;;
prime:
    INC {{xr}} 1 ; INC.MODP2 {{sl}} {{c128}} 9 ; LD.MULT.CYCLIC {{xr}} {{cr.x}} {{sl}} ;
    BLT.S {{xr}} {{cr.hm2}} prime ;;
{%- for n in range(8) %}
    INC {{d}} 1 ; BEQ {{cr.mode}} {{d}} t_{{n}} ;;
{%- endfor %}
{%- for k in (3, 5) %}
{%- for a in range(4) %}
{{ body(k, a) }}
{%- endfor %}
{%- endfor %}
