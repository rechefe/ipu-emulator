{#- ==========================================================================
    dwconv2d_tm.asm -- pixel-major depthwise Conv2d, y[p, c] = act(b[c] + SUM_{dh, dw} w[c, dh, dw] * x[tap(p, dh, dw), c]), FP32

    The MBConv depthwise convolutions of EfficientNet-B3 (RT-1): k 3 / 5,
    stride 1 / 2, "same" padding, swish; also MobileNet-style k 3 + ReLU.
    groups = channels: a tap is a lane-wise vector product (MULT.RC.VV), no
    reduction. Zero padding (ph, pw), any kh, kw (1..7), stride, channels,
    h_in, w_in: one binary for every shape and activation. BatchNorm folds
    into w and b on the host (conv2d_tm's pack.fold_batchnorm on [C, 1, k, k]).

    LAYOUT (pixel-major, channels in the lanes, as conv2d_tm / gemm_tm)
      x   ["h_in", "w_in", "channels"]: row (h * w_in + w) * CT + ct, CT =
          ceil(channels / 128), zero past channels.
      wb  ["channels", "kh * kw + 1"]: torch's [C, 1, kh, kw] weight
          flattened, the bias as the last column; stored (pack.py,
          dwconv2d_tm_weights) one block of kh * kw + 1 rows per channel tile
          ct: the bias row, then row 1 + dh * kw + dw = w[128 ct + j, dh, dw].
      y   ["h_out", "w_out", "channels"]: row p * CT + ct. Lanes past
          channels hold act(0) = 0.

    MAPPING: one output row (p, ct) in the one R_ACC: the bias (R1, the
    tile's bias row, MULT.VE .FIRST), then per tap in range one MULT.RC.VV of
    the tap's weight row (R_CYCLIC slot 0) and the tap pixel's x row (R0).
    Channel tiles are the outer loop (R1 holds a tile's bias for its pass),
    then output rows, then pixels. The window machinery is conv2d_tm's with
    one weight row a tap and CT x rows a pixel: segments per kernel row,
    run-time clipping (top / left / right loops, the bottom folded once a
    row into vlr).

    WORDS per output row (p, ct), nkh x nkw taps in range:
      tap    2: W (MULT the tap, LD the next weight row), X (LD the next x
             row, CT rows on; back to W while the segment has taps). The last
             X of a segment loads one x row past it (speculative).
      seg    2 a segment but the last 1 (+1 when clipped horizontally).
      setup  5: ST (store), S1 (bias seed, top test), S2 (left test), S3
             (weight prime, right test), S4 (bounds, first x row).
    CYCLES = SUM over passes, rows, pixels of
               2 nkh nkw + 2 nkh + 4
               + [khmin > 0] (1 + khmin) + [kwmin > 0] (1 + kwmin)
               + [kwr > 0] (1 + kwr) + [kwmin + kwr > 0] (nkh - 1)
             + per output row of a pass 3 + [bottom clipped], + 3 a pass,
             + 4 + act (test_dwconv2d_tm pins it exactly).
    SLOT FLOOR: LOAD, two rows a tap (the weight row and the x row: one
    accumulator, so neither is reused by the next MULT; R_CYCLIC and R0 / R1
    hold 6 rows, a k x k window needs k^2 weights), so MULT is busy at most
    50%; the program reaches 2 nkh nkw + 2 nkh + 4 a row, 62% of that
    floor's rate at 3x3 (29 words for 9 MACs), 82% at 5x5.
    Utilisation = MACs / (128 cycles) = the MULT-busy fraction times the
    lane fill channels / (128 CT).

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 y, CR5 bs0 = (h_in + ph - kh) pitch, CR6 (.L pitch
      = w_in CT, .H CT), CR7 (.L sw CT, .H kw CT - pitch), CR8 (.L kh pitch
      - CT, .H sh pitch), CR9 (.L -ph pitch, .H -pw CT), CR10 (.L the last
      pixel's xb, .H kh kw + 1), CR11 (.L pitch - CT, .H -ph pitch - 1),
      CR12 kw, CR15 (.L DS = every lane, .H act).
    The QF operand is CR0.L (FP32 ignores it). The program sets every LR it
    reads; R_ACC is seeded by .FIRST; nothing is multiplied before it is
    loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead).
========================================================================== -#}
{%- set DS = cr.mode ~ ".L" %}
{%- set MODE = cr.mode ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set P = cr.pct ~ ".L" %}
{%- set CT = cr.pct ~ ".H" %}
{%- set C1 = cr.steps ~ ".L" %}
{%- set KWCTMP = cr.steps ~ ".H" %}
{%- set KHPM1 = cr.vert ~ ".L" %}
{%- set SHP = cr.vert ~ ".H" %}
{%- set VR0 = cr.start ~ ".L" %}
{%- set XB0 = cr.start ~ ".H" %}
{%- set XBL = cr.xbl_wb ~ ".L" %}
{%- set WBLOCK = cr.xbl_wb ~ ".H" %}
{%- set PM1 = cr.pm ~ ".L" %}
{%- set VR0M1 = cr.pm ~ ".H" %}
{%- set KW = cr.kw %}
{%- set BS0 = cr.bs0 %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift -#}
{%- set lane = "LR1" %}    {#- setup scratch -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set c128 = "LR4" %}    {#- 128: R1 in Ra -#}
{%- set xl = "LR5" %}      {#- the segment's last x row -#}
{%- set xlast = "LR6" %}   {#- the pixel's last x row; right-clip scratch -#}
{%- set xj = "LR7" %}      {#- x jump to the next segment, negated: nkw CT - pitch -#}
{%- set wsk = "LR8" %}     {#- weight rows of the clipped taps of a kernel row -#}
{%- set yp = "LR9" %}      {#- y row -#}
{%- set xb = "LR10" %}     {#- the window's first column, in x rows: wlo CT -#}
{%- set vrow = "LR11" %}   {#- hlo pitch + ct: the window's first row of the tile -#}
{%- set slack = "LR12" %}  {#- (h_in - hlo - kh) pitch: negative = bottom clip -#}
{%- set vlr = "LR13" %}    {#- the last segment's first row - CT + pitch -#}
{%- set wot = "LR14" %}    {#- the pass's weight block (its bias row) -#}
{%- set otc = "LR15" %}    {#- the pass's channel tile + 1 -#}

{%- macro body(c) %}
{%- if c == 0 %}
{%- set store = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- elif c == 1 %}
{%- set store = "ACTIVATE.QUANTIZE relu " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- else %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y ~ " " ~ yp %}
{%- endif %}
tap_{{c}}:
    INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;;
    ADD {{xp}} {{xp}} {{CT}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{xp}} {{xl}} tap_{{c}} ;;
    BLT.S {{xl}} {{xlast}} seg_{{c}} ;;
{#- ST: store the row; the next pixel's window column #}
    ADD {{xb}} {{xb}} {{C1}} ; SET {{wsk}} CR0 ;
    {{ store }} ;
    BGE.S {{xb}} {{XBL}} rs_{{c}} ;;
s1_{{c}}:
    ADD {{xp}} {{vrow}} CR0 ; ADD {{wp}} {{wot}} CR1 ; ADD {{yp}} {{yp}} {{CT}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{vrow}} CR0 s2_{{c}} ;;
    SUB {{lane}} {{zero}} {{vrow}} ;;
top_{{c}}:
    ADD {{wp}} {{wp}} {{KW}} ; ADD {{xp}} {{xp}} {{P}} ; SUB {{lane}} {{lane}} {{P}} ;
    BGT.S {{lane}} {{P}} top_{{c}} ;;
s2_{{c}}:
    ADD {{xj}} {{xb}} CR0 ; ADD {{xl}} {{xb}} {{KWCTMP}} ;
    BGE.S {{xb}} CR0 s3_{{c}} ;;
    SUB {{lane}} {{zero}} {{xb}} ; SET {{xj}} CR0 ;;
left_{{c}}:
    ADD {{wsk}} {{wsk}} CR1 ; SUB {{lane}} {{lane}} {{CT}} ;
    BGT.S {{lane}} {{CT}} left_{{c}} ;;
s3_{{c}}:
    ADD {{wp}} {{wp}} {{wsk}} ; ADD {{xp}} {{xp}} {{xj}} ; ADD {{lane}} {{xp}} {{PM1}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    BLE.S {{xl}} CR0 s4_{{c}} ;;
    ADD {{xlast}} {{xl}} CR0 ; SET {{xl}} CR0 ;;
right_{{c}}:
    ADD {{wsk}} {{wsk}} CR1 ; SUB {{xlast}} {{xlast}} {{CT}} ;
    BGT.S {{xlast}} {{CT}} right_{{c}} ;;
s4_{{c}}:
    ADD {{xlast}} {{vlr}} {{xl}} ; SUB {{xj}} {{xl}} {{xj}} ; ADD {{xl}} {{lane}} {{xl}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    B tap_{{c}} ;;
{#- the next kernel row: x pitch rows on, weights kw rows on #}
seg_{{c}}:
    SUB {{xp}} {{xp}} {{xj}} ; ADD {{xl}} {{xl}} {{P}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BEQ {{wsk}} CR0 tap_{{c}} ;;
    ADD {{wp}} {{wp}} {{wsk}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B tap_{{c}} ;;
{#- the next output row; past the last, the next channel tile #}
rs_{{c}}:
    ADD {{vrow}} {{vrow}} {{SHP}} ; SUB {{slack}} {{slack}} {{SHP}} ; SET {{xb}} {{XB0}} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ;
    BLT.S {{slack}} {{VR0}} pe_{{c}} ;;
bc_{{c}}:
    BGE.S {{slack}} CR0 s1_{{c}} ;;
    ADD {{vlr}} {{vlr}} {{slack}} ; B s1_{{c}} ;;
pe_{{c}}:
    SUB {{yp}} {{otc}} {{CT}} ; ADD {{wot}} {{wot}} {{WBLOCK}} ; INC {{otc}} 1 ;
    BGE.S {{otc}} {{CT}} done ;;
    ADD {{vrow}} {{otc}} {{VR0M1}} ; SET {{slack}} {{BS0}} ;
    LD.MULT R1 {{wot}} {{cr.wb}} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ; B bc_{{c}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{wot}} CR0 ;;
    INC {{c128}} 128 ; SET {{otc}} CR1 ; SUB {{yp}} {{zero}} {{CT}} ;
    LD.MULT R1 {{zero}} {{cr.wb}} ;;
    SET {{vrow}} {{VR0}} ; SET {{slack}} {{BS0}} ; SET {{xb}} {{XB0}} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ; SET {{wsk}} CR0 ; SET {{lane}} {{MODE}} ;;
    BEQ {{lane}} CR0 bc_0 ; DEC {{lane}} 1 ;;
    BEQ {{lane}} CR0 bc_1 ; DEC {{lane}} 1 ;;
    B bc_2 ;;
{%- for c in range(3) %}
{{ body(c) }}
{%- endfor %}
done:
    HALT ;;
