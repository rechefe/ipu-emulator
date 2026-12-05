{#- ==========================================================================
    conv2d_tm_c64.asm -- pixel-major Conv2d on 64-channel images, two output
    pixels an accumulator row, y[p, o] = act(b[o] + SUM w[o, i, dh, dw]
    x[tap(p, dh, dw), i] (+ r[p, o])), FP32

    conv2d_tm's variant for the ResNet-18 64-channel stage (layer1's 3x3
    convs, + the shortcut) and its exits (layer2.0's 3x3 s2 conv and 1x1 s2
    downsample, 64 -> 128). conv2d_tm puts one output pixel's channels in the
    lanes: at cout = 64 half the lanes are empty (48% at layer1). Here
    cout <= 64 puts TWO horizontally adjacent output pixels in one row
    (g = 2: lanes 0-63 pixel c, 64-127 pixel c + 1), and the input is that
    same packed layout, so a 64-channel stage stays packed end to end.
    Zero padding, any kh, kw (1..7), stride, cin <= 64, cout <= 128: one
    binary for every shape, activation and residual setting.

    LAYOUT P64 (pack.py "pixels64"; c <= 64 channels, two pixels a row)
      x   ["h_in", "w_in", "cin"]: row h * w2 + w // 2, lanes 64 (w % 2) + i,
          w2 = ceil(w_in / 2) rows an image row (an odd width leaves the last
          row's upper half a pad pixel), zero past cin.
      y, r ["h_out", "w_out", "cout"]: cout <= 64 (g = 2): P64 (a pad
          pixel's lanes, w_out odd, hold the conv one column past the edge;
          nothing reads them). 64 < cout <= 128 (g = 1): one pixel a row,
          row h * w_out + w: conv2d_tm's layout (its x / r / y).
      wb  ["cout", "cin * kh * kw + 1"] (torch's weight flattened, the bias
          last), stored by pack.py (conv2d_tm_c64_weights): row 0 the bias
          (g = 2: in both halves), then row 1 + (dh * kwu + c) * 64 + i for
          union column c = 0 .. kwu - 1, kwu = kw + (g - 1) sw: lane j <
          64 w[j, i, dh, c], lane 64 + j w[j, i, dh, c - sw] (g = 2; zero
          where the column is not that pixel's tap; zero past cin, cout).

    MAPPING: one output row (a group of g pixels) is accumulated in the one
    R_ACC: seeded with the bias (R1, MULT.VE .FIRST) and the residual
    (R_CYCLIC slot 1), then one MULT.RC.VE per (union tap in range, input
    lane): the weight row (R_CYCLIC slot 0) times the scalar x element (R0
    lane). A union kernel row's in-range columns are consecutive pixels =
    one contiguous run of x elements (64 a pixel) and of weight rows: a
    SEGMENT, walked row by row of x: it may start at lane 64 (an odd first
    pixel: ls) and end at lane 63 (lim) of its first / last x row.

    WINDOW: the group's union window starts at column wlo = 2 xr0 + par
    (par = pw % 2, xr0 its first x row, stepping g sw / 2 a group: g sw is
    even); a kernel row's segment starts w2 x rows below the last one's
    start. Edges are clipped at run time: the top / left / right clips walk
    small loops on edge groups only (top 1 + khmin, left 2 + (-xr0), right
    4 + e words, e = xr0 - xre the x rows past the image), the bottom clip
    is folded into the row's last-segment row (vlr) once an output row.

    WORDS per group: ST (store, next group), S1 (bias seed, top test), S2
    (segment rows, residual load, left test), S3 (first x row, residual
    add, right test); per segment SEG (weight prime / skip), the MACs, one
    word per x row crossing, SEND (next segment's first x row, test).
    CYCLES = 6 + mode + SUM over output rows (3 + [bottom clipped])
             + SUM over groups of 4 + nkh (nrows + 1 + 64 ncols)
               + [khmin > 0] (1 + khmin) + [xr0 < 0] (2 - xr0)
               + [xr0 > xrr] (4 + xr0 - xre)
    (ncols the union's in-range columns, nrows the x rows they span;
    test_conv2d_tm_c64 pins it exactly). ResNet-18 layer1 (64 -> 64 3x3,
    56 x 56): 4 + 3 (3 + 1 + 256) = 784 words a pair of 576 MACs-rows:
    73.5% (75% is the ceiling of any 2-pixel pairing: the union of two
    adjacent 3-wide windows is 4 wide). layer2.0 conv1 (3x3 s2, g = 1):
    4 + 3 (2 + 1 + 192) = 589 a pixel, 97.8%; the 1x1 s2 downsample 70, 91%.
    SLOT FLOOR: LOAD, one weight row per MAC (one accumulator), + one x row
    per crossing: nkh (64 ncols + nrows) a group; the program spends 4 + nkh
    more (1.0% at layer1). MULT density 3 / 4 at layer1 (the union's end
    columns serve one pixel: their rows are half zero).

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 r | no_r, CR5 y, CR6 (.L w2, .H 64 kwu), CR7 (.L
      g sw / 2, .H the last group's xr0), CR8 (.L 64 par, .H d1 - 1), CR9
      (.L w2 - d1, .H xrr), CR10 (.L xre, .H 64 c0), CR11 (.L lim, .H the
      right-clipped lim), CR12 (.L sh w2, .H the last output row's vrow),
      CR13 (.L -ph w2, .H the first xr0), CR14 (.L (kh - 1) w2 + d1 - 1,
      .H (h_in - kh) w2), CR15 (.L DS = every lane, .H mode = act + 3
      residual). The QF operand is CR0.L (FP32 ignores it). The program
      sets every LR it reads; R_ACC is seeded by .FIRST; nothing is
      multiplied before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead).
========================================================================== -#}
{%- set DS = cr.mode_r ~ ".L" if residual else cr.mode_nr ~ ".L" %}
{%- set MODE = cr.mode_r ~ ".H" if residual else cr.mode_nr ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set R = cr.r if residual else cr.no_r %}
{%- set W2 = cr.geo ~ ".L" %}
{%- set KWU64 = cr.geo ~ ".H" %}
{%- set GS2 = cr.grp ~ ".L" %}
{%- set XR0L = cr.grp ~ ".H" %}
{%- set LP64 = cr.segc ~ ".L" %}
{%- set D1M1 = cr.segc ~ ".H" %}
{%- set XJ = cr.jr ~ ".L" %}
{%- set XRR = cr.jr ~ ".H" %}
{%- set XRE = cr.rc ~ ".L" %}
{%- set C064 = cr.rc ~ ".H" %}
{%- set LIM = cr.lims ~ ".L" %}
{%- set LIMR = cr.lims ~ ".H" %}
{%- set SHP = cr.rows ~ ".L" %}
{%- set VRL = cr.rows ~ ".H" %}
{%- set VR0 = cr.start ~ ".L" %}
{%- set XR00 = cr.start ~ ".H" %}
{%- set VLR0 = cr.vert ~ ".L" %}
{%- set BSV = cr.vert ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift -#}
{%- set lane = "LR1" %}    {#- element of R0 = the x scalar; setup scratch -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xr = "LR3" %}      {#- x row -#}
{%- set c128 = "LR4" %}    {#- 128: R1 in Ra, R_CYCLIC slot 1, a 2-column step -#}
{%- set xl = "LR5" %}      {#- the segment's last x row - 1 -#}
{%- set xlast = "LR6" %}   {#- the group's last segment's xl -#}
{%- set xj = "LR7" %}      {#- a segment's last x row -> the next one's first -#}
{%- set wsk = "LR8" %}     {#- weight rows of a kernel row's clipped columns -#}
{%- set yp = "LR9" %}      {#- y / r row (the group) -#}
{%- set xr0 = "LR10" %}    {#- the group's first x row, unclipped: floor(wlo / 2) -#}
{%- set vrow = "LR11" %}   {#- the window's first image row, in x rows: hlo w2 -#}
{%- set ls = "LR12" %}     {#- a segment's first lane: 64 par, 0 when left-clipped -#}
{%- set vlr = "LR13" %}    {#- the last in-range kernel row's x row + d1 - 1 -#}
{%- set lim = "LR14" %}    {#- a segment's last lane - 1; right-clip scratch -#}
{%- set c126 = "LR15" %}   {#- 126: a whole x row's bound -#}

{%- macro body(c, act) %}
{%- if act == 0 %}
{%- set store = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- elif act == 1 %}
{%- set store = "ACTIVATE.QUANTIZE relu " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- else %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y ~ " " ~ yp %}
{%- endif %}
{%- set res = c >= 3 %}
{#- SEG: skip the clipped columns' weight rows, prime the first #}
seg_{{c}}:
    ADD {{wp}} {{wp}} {{wsk}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    BLT.S {{xl}} {{xr}} last_{{c}} ;;
inner_{{c}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} inner_{{c}} ;;
    INC {{xr}} 1 ; SUB {{lane}} {{zero}} CR1 ;
    LD.MULT R0 {{xr}} {{cr.x}} ;
    BLT.S {{xr}} {{xl}} inner_{{c}} ;;
last_{{c}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{lim}} last_{{c}} ;;
{#- SEND: the next kernel row's first x row (speculative after the last) #}
    ADD {{xr}} {{xr}} {{xj}} ; ADD {{xl}} {{xl}} {{W2}} ; SUB {{lane}} {{ls}} CR1 ;
    LD.MULT R0 {{xr}} {{cr.x}} ;
    BLT.S {{xl}} {{xlast}} seg_{{c}} ;;
{#- ST: store the group; the next group's first x row #}
    ADD {{xr0}} {{xr0}} {{GS2}} ; SET {{wsk}} CR0 ; SET {{ls}} {{LP64}} ;
    {{ store }} ;
    BGE.S {{xr0}} {{XR0L}} rs_{{c}} ;;
s1_{{c}}:
    ADD {{xr}} {{vrow}} {{xr0}} ; SET {{wp}} CR1 ; INC {{yp}} 1 ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{vrow}} CR0 s2_{{c}} ;;
    SUB {{lane}} {{zero}} {{vrow}} ;;
top_{{c}}:
    ADD {{wp}} {{wp}} {{KWU64}} ; ADD {{xr}} {{xr}} {{W2}} ; SUB {{lane}} {{lane}} {{W2}} ;
    BGT.S {{lane}} {{W2}} top_{{c}} ;;
s2_{{c}}:
    ADD {{xl}} {{xr}} {{D1M1}} ; ADD {{xlast}} {{vlr}} {{xr0}} ; SET {{xj}} {{XJ}} ;
{%- if res %}
    LD.MULT.CYCLIC {{yp}} {{R}} {{c128}} ;
{%- endif %}
    BGE.S {{xr0}} CR0 s3_{{c}} ;;
{#- left clip: start at the image row's first pixel #}
    SUB {{lane}} {{zero}} {{xr0}} ; SUB {{xr}} {{xr}} {{xr0}} ; SUB {{xj}} {{xj}} {{xr0}} ;;
    SUB {{wsk}} {{zero}} {{ls}} ; SET {{ls}} CR0 ;;
left_{{c}}:
    ADD {{wsk}} {{wsk}} {{c128}} ; SUB {{lane}} {{lane}} CR1 ;
    BGT.S {{lane}} CR1 left_{{c}} ;;
s3_{{c}}:
    SUB {{lane}} {{ls}} CR1 ;
    LD.MULT R0 {{xr}} {{cr.x}} ;
{%- if res %}
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
{%- endif %}
    BLE.S {{xr0}} {{XRR}} seg_{{c}} ;;
{#- right clip: end at the image row's last pixel; wp pre-pays the skip SEG adds #}
    SUB {{lim}} {{xr0}} {{XRE}} ;;
    SUB {{xl}} {{xl}} {{lim}} ; SUB {{xlast}} {{xlast}} {{lim}} ; ADD {{xj}} {{xj}} {{lim}} ;;
    ADD {{wsk}} {{wsk}} {{C064}} ; SUB {{wp}} {{wp}} {{C064}} ;
    BEQ {{lim}} CR0 r3_{{c}} ;;
rl_{{c}}:
    ADD {{wsk}} {{wsk}} {{c128}} ; SUB {{wp}} {{wp}} {{c128}} ; SUB {{lim}} {{lim}} CR1 ;
    BGT.S {{lim}} CR1 rl_{{c}} ;;
r3_{{c}}:
    SET {{lim}} {{LIMR}} ;
    B seg_{{c}} ;;
{#- the next output row #}
rs_{{c}}:
    ADD {{vrow}} {{vrow}} {{SHP}} ; SET {{xr0}} {{XR00}} ; SET {{lim}} {{LIM}} ;
    BGE.S {{vrow}} {{VRL}} done ;;
bc_{{c}}:
    ADD {{vlr}} {{vrow}} {{VLR0}} ; SUB {{lane}} {{vrow}} {{BSV}} ;;
    BLE.S {{lane}} CR0 s1_{{c}} ;;
    SUB {{vlr}} {{vlr}} {{lane}} ; B s1_{{c}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SUB {{yp}} {{zero}} CR1 ;
    LD.MULT R1 {{zero}} {{cr.wb}} ;;
    SET {{vrow}} {{VR0}} ; SET {{xr0}} {{XR00}} ; SET {{lim}} {{LIM}} ;;
    SET {{ls}} {{LP64}} ; SET {{wsk}} CR0 ; SET {{lane}} {{MODE}} ;;
{%- for c in range(5) %}
    BEQ {{lane}} CR0 bc_{{c}} ; DEC {{lane}} 1 ;;
{%- endfor %}
    B bc_5 ;;
{%- for c in range(6) %}
{{ body(c, c % 3) }}
{%- endfor %}
done:
    HALT ;;
