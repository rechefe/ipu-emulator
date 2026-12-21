{#- ==========================================================================
    conv2d_tm.asm -- pixel-major Conv2d, y[p, o] = act(b[o] + SUM_{i, dh, dw} w[o, i, dh, dw] * x[tap(p, dh, dw), i] (+ r[p, o])), FP32

    The robot-policy vision encoders' dense convolutions: ResNet-18 (ACT,
    Diffusion Policy, HPT: the 7x7 s2 stem, the 3x3 basic-block convs, the
    1x1 s2 downsample shortcuts), the EfficientNet-B3 stem (RT-1), the
    DreamerV3 / Octo conv stems (k 3 / 4, stride 2). Zero padding (ph, pw),
    any kh, kw (1..7), stride (sh, sw), cin, cout, h_in, w_in: one binary for
    every shape, activation and residual setting (no Jinja on a shape).
    BatchNorm folds into w and b on the host (pack.fold_batchnorm).

    LAYOUT (pixel-major, channels in the lanes: the token-major layout, so the
    output feeds layernorm_rows / gemm_tm / attention with no layout kernel)
      x   ["h_in", "w_in", "cin"]: row (h * w_in + w) * ct_in + it holds
          channels 128 it .. of pixel (h, w), ct_in = ceil(cin / 128), zero
          past cin. cin is 1..128, a multiple of 128, or (kw = 1) any
          other: the TAIL case (cin > 128, cin % 128 > 0, cin_ok), whose
          last tile per pixel holds cin % 128 channels (see TAIL).
      wb  ["cout", "cin * kh * kw + 1"]: torch's weight flattened, the bias
          as the last column (pack.pack_wb); stored by pack.py
          (conv2d_tm_weights) one block of WB = kh * kw * cin + 1 rows per
          output tile ot: the bias row, then row 1 + (dh * kw + dw) * cin + i
          = w[ot*128 + j, i, dh, dw] in lane j. Zero past cout.
      r   (residual) and y ["h_out", "w_out", "cout"]: row p * ct_out + ot.
          Lanes past cout hold act(0) = 0.

    MAPPING: one output row (p, ot) is accumulated in the one R_ACC: seeded
    with the bias (R1 = the tile's bias row, MULT.VE .FIRST) and the residual
    (R_CYCLIC slot 1, MULT.RC.VE x 1.0), then one MULT.RC.VE per (tap in
    range, input channel): the weight row (R_CYCLIC slot 0) times the scalar
    x[tap pixel, i] (lane i % 128 of R0 = the x row). Output tiles are the
    outer loop (a pass per ot: R1 holds its bias for the whole pass), then
    output rows, then pixels.

    WINDOW: a pixel's taps in range form nkh segments (kernel rows), each a
    contiguous run of nkw * ct_in x rows and nkw * cin weight rows; segment
    s + 1 starts pitch = w_in * ct_in x rows and kw * cin weight rows after
    segment s. Edges are clipped at run time (no padded copy, no wasted
    MULT): the top / left / right clips walk the skipped taps with small
    loops (1 + clipped taps words, edge pixels only), the bottom clip is
    folded into the row's last-segment bound (vlr) once a row.

    WORDS per output row (p, ot), nkh x nkw taps in range:
      setup  6: the store (ST), S1 (bias seed, vertical start, top clip
             test), S2 (residual load, horizontal start, left test), S3
             (weight prime, residual add, right test), S4 (segment bounds),
             S5 (first x row).
      inner  cin a tap: INC lane, INC wp, LD the NEXT weight row, MULT the
             current one, ACC.ADD, BLT.S (the lane bound min(cin, 128) - 2).
      x row  1 a tile: LD.MULT R0 the next x row (speculative at a segment
             end), back to inner while the segment has rows.
      seg    2 a segment but the last 1: the test, then the jump to the next
             kernel row (+1 when the pixel is clipped horizontally: the
             weight prefetch skipped the clipped taps' rows).
    TAIL (cin > 128 with cin % 128 > 0, kw = 1: EfficientNet's 1x1 convs at
    136 / 144 / 192 / 232 / 288 / 576 / 816 / 1392 channels): bodies 6-11
    (mode + 6). A tap's whole tiles run the inner loop above; the x-row word
    of a whole tile loops while the next is whole (xtm = the tap's tail row
    - 1, in wsk's LR: kw = 1 clips no tap), else falls into the tail loop
    (bound CR14.H = cin % 128 - 2). kw = 1 makes the tail tile end the
    segment, so its x-row word also holds the pixel-end test: one word less
    a kernel row than the whole-tile bodies. No padded MACs, one call.
    CYCLES = SUM over passes, rows, pixels of
               nkh nkw (cin + ct_in) + 2 nkh + 5
               + [khmin > 0] (1 + khmin) + [kwmin > 0] (1 + kwmin)
               + [kwr > 0] (1 + kwr) + [kwmin + kwr > 0] (nkh - 1)
             + per output row of a pass 3 + [bottom clipped], + 3 a pass,
             + 4 + mode (start, dispatch, HALT; the last pass skips 2)
             (kwr: right-clipped taps; test_conv2d_tm pins it exactly).
             TAIL: a pixel costs nkh (cin + ct_in) + nkh + 5 + [khmin > 0]
             (1 + khmin) (kw = 1: no horizontal clip), mode = act + 3
             residual + 6. A 1x1 conv: cin + ct_in + 6 a pixel and pass
             (144 -> 32: 152 against 160 as a 128 + 16 chained pair).
    Measured: 64 -> 64 3x3 6x6 + r 17 098 cycles, 8x8 32 244; 128 -> 128
    3x3 6x6 33 479; the 7x7 s2 stem (cin 3) 16x16 11 399. From the
    formula at ResNet-18 224: cin, cout >= 128 layers 97-99% utilised,
    64-channel layer1 48% (half the lanes), the cin = 3 stem 34% (half the
    lanes, and an x-row word per tap against 3 MACs). The stem is cheaper as
    a token-major GEMM over host im2col patches (pack.im2col: 147 features
    a pixel, cout = 64 in the lanes, the AGG tile): 12 + 133 a pixel, 55%.
    The 64-channel layers: conv2d_tm_c64 (two pixels a row, 74%).
    A stride-1 1x1 conv is a GEMM in this same layout: gemm_tm (pixels as
    tokens) costs 2 + seeds a pixel where this kernel spends 6 + 3 / w_out
    a pixel and pass, and its AGG tile puts a part-filled output tile's
    channels' dot products on the input lanes: EfficientNet-B3's projects
    192 -> 32 70 against 208 words a pixel (test_mbconv_pointwise_chain).
    SLOT FLOOR: MULT, one word per (tap in range, input channel) + the seeds
    (folded into setup words); LOAD, one weight row per MULT (one
    accumulator: a weight row serves one output row) + one x row per tile:
    nkh nkw (cin + ct_in) + 1 a row, the binding slot; the program spends
    2 nkh + 4 words more (0.8% at cin = 128, 3x3; 2% at cin = 64; 10% at
    the cin = 3 stem). Utilisation = MACs / (128 cycles) = the MULT-busy
    fraction times the output lane fill min(cout, 128 ct_out) / (128 ct_out):
    a 64-channel layer is 50% filled (see the kernel's family page notes).

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 r | no_r, CR5 y, CR6 bs0 = (h_in + ph - kh) pitch
      (row 0's bottom slack), CR7 (.L lane bound, .H pitch), CR8 (.L sw
      ct_in, .H kw ct_in - pitch), CR9 (.L kh pitch - 1, .H sh pitch), CR10
      (.L -ph pitch, .H -pw ct_in), CR11 (.L the last pixel's xb, .H
      ct_out), CR12 (.L WB, .H kw cin), CR13 (.L cin, .H ct_in), CR14 (.L
      pitch - 1, .H cin % 128 - 2: the tail bound), CR15 (.L DS = every
      lane, .H mode = act + 3 residual + 6 tail).
    The QF operand is CR0.L (FP32 ignores it). The program sets every LR it
    reads; R_ACC is seeded by .FIRST; nothing is multiplied before it is
    loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start (load one
    word ahead).
========================================================================== -#}
{%- set DS = cr.mode_r ~ ".L" if residual else cr.mode_nr ~ ".L" %}
{%- set MODE = cr.mode_r ~ ".H" if residual else cr.mode_nr ~ ".H" %}
{%- set QF = "CR0.L" %}
{%- set R = cr.r if residual else cr.no_r %}
{%- set LBL = cr.lbl_p ~ ".L" %}
{%- set P = cr.lbl_p ~ ".H" %}
{%- set C1 = cr.steps ~ ".L" %}
{%- set KWCTMP = cr.steps ~ ".H" %}
{%- set KHPM1 = cr.vert ~ ".L" %}
{%- set SHP = cr.vert ~ ".H" %}
{%- set VR0 = cr.start ~ ".L" %}
{%- set XB0 = cr.start ~ ".H" %}
{%- set XBL = cr.xbl_ct ~ ".L" %}
{%- set CTOUT = cr.xbl_ct ~ ".H" %}
{%- set WBLOCK = cr.wblk ~ ".L" %}
{%- set KWCIN = cr.wblk ~ ".H" %}
{%- set CIN = cr.cinct ~ ".L" %}
{%- set CTIN = cr.cinct ~ ".H" %}
{%- set PM1 = cr.pm1 ~ ".L" %}
{%- set TLB = cr.pm1 ~ ".H" %}
{%- set BS0 = cr.bs0 %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift -#}
{%- set lane = "LR1" %}    {#- element of R0 = x[tap pixel, i]; setup scratch -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set c128 = "LR4" %}    {#- 128: R1 in Ra, R_CYCLIC slot 1 -#}
{%- set xl = "LR5" %}      {#- the segment's last x row -#}
{%- set xlast = "LR6" %}   {#- the pixel's last x row; right-clip scratch -#}
{%- set xj = "LR7" %}      {#- x jump to the next segment, negated: nkw ct_in - pitch -#}
{%- set wsk = "LR8" %}     {#- weight rows of the clipped taps of a kernel row -#}
{%- set xtm = "LR8" %}     {#- tail bodies (kw = 1, no clipped taps): the tap's tail x row - 1 -#}
{%- set yp = "LR9" %}      {#- y / r row -#}
{%- set xb = "LR10" %}     {#- the window's first column, in x rows: wlo ct_in -#}
{%- set vrow = "LR11" %}   {#- the window's first image row, in x rows: hlo pitch -#}
{%- set slack = "LR12" %}  {#- (h_in - hlo - kh) pitch: negative = bottom clip -#}
{%- set vlr = "LR13" %}    {#- the last segment's first row - 1 + pitch -#}
{%- set wot = "LR14" %}    {#- the pass's weight block (its bias row) -#}
{%- set otc = "LR15" %}    {#- the pass's output tile + 1 -#}

{%- macro body(c, act, tail) %}
{%- if act == 0 %}
{%- set store = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- elif act == 1 %}
{%- set store = "ACTIVATE.QUANTIZE relu " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- else %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y ~ " " ~ yp %}
{%- endif %}
{%- set res = c % 6 >= 3 %}
inner_{{c}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{LBL}} inner_{{c}} ;;
{%- if tail %}
{#- a whole tile done: the next is whole until the tap's tail row #}
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{xp}} {{xtm}} inner_{{c}} ;;
tail_{{c}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{TLB}} tail_{{c}} ;;
{#- the tail tile ends the tap = the segment (kw = 1): the x-row word tests the pixel end #}
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{xl}} {{xlast}} seg_{{c}} ;;
{%- else %}
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{xp}} {{xl}} inner_{{c}} ;;
    BLT.S {{xl}} {{xlast}} seg_{{c}} ;;
{%- endif %}
{#- ST: store the row; the next pixel's window column #}
    ADD {{xb}} {{xb}} {{C1}} ; SET {{wsk}} CR0 ;
    {{ store }} ;
    BGE.S {{xb}} {{XBL}} rs_{{c}} ;;
s1_{{c}}:
    ADD {{xp}} {{vrow}} CR0 ; ADD {{wp}} {{wot}} CR1 ; ADD {{yp}} {{yp}} {{CTOUT}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{vrow}} CR0 s2_{{c}} ;;
    SUB {{lane}} {{zero}} {{vrow}} ;;
top_{{c}}:
    ADD {{wp}} {{wp}} {{KWCIN}} ; ADD {{xp}} {{xp}} {{P}} ; SUB {{lane}} {{lane}} {{P}} ;
    BGT.S {{lane}} {{P}} top_{{c}} ;;
s2_{{c}}:
    ADD {{xj}} {{xb}} CR0 ; ADD {{xl}} {{xb}} {{KWCTMP}} ;
{%- if res %}
    LD.MULT.CYCLIC {{yp}} {{R}} {{c128}} ;
{%- endif %}
    BGE.S {{xb}} CR0 s3_{{c}} ;;
    SUB {{lane}} {{zero}} {{xb}} ; SET {{xj}} CR0 ;;
left_{{c}}:
    ADD {{wsk}} {{wsk}} {{CIN}} ; SUB {{lane}} {{lane}} {{CTIN}} ;
    BGT.S {{lane}} {{CTIN}} left_{{c}} ;;
s3_{{c}}:
    ADD {{wp}} {{wp}} {{wsk}} ; ADD {{xp}} {{xp}} {{xj}} ; ADD {{lane}} {{xp}} {{PM1}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
{%- if res %}
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
{%- endif %}
    BLE.S {{xl}} CR0 s4_{{c}} ;;
    ADD {{xlast}} {{xl}} CR0 ; SET {{xl}} CR0 ;;
right_{{c}}:
    ADD {{wsk}} {{wsk}} {{CIN}} ; SUB {{xlast}} {{xlast}} {{CTIN}} ;
    BGT.S {{xlast}} {{CTIN}} right_{{c}} ;;
s4_{{c}}:
    ADD {{xlast}} {{vlr}} {{xl}} ; SUB {{xj}} {{xl}} {{xj}} ; ADD {{xl}} {{lane}} {{xl}} ;;
    SUB {{lane}} {{zero}} CR1 ;{% if tail %} SUB {{xtm}} {{xl}} CR1 ;{% endif %}
    LD.MULT R0 {{xp}} {{cr.x}} ;
    B inner_{{c}} ;;
{#- the next kernel row: x pitch rows on, weights kw cin rows on #}
seg_{{c}}:
    SUB {{xp}} {{xp}} {{xj}} ; ADD {{xl}} {{xl}} {{P}} ;
{%- if tail %}
    ADD {{xtm}} {{xtm}} {{P}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    B inner_{{c}} ;;
{%- else %}
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BEQ {{wsk}} CR0 inner_{{c}} ;;
    ADD {{wp}} {{wp}} {{wsk}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B inner_{{c}} ;;
{%- endif %}
{#- the next output row; past the last, the next pass #}
rs_{{c}}:
    ADD {{vrow}} {{vrow}} {{SHP}} ; SUB {{slack}} {{slack}} {{SHP}} ; SET {{xb}} {{XB0}} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ;
    BLT.S {{slack}} {{VR0}} pe_{{c}} ;;
bc_{{c}}:
    BGE.S {{slack}} CR0 s1_{{c}} ;;
    ADD {{vlr}} {{vlr}} {{slack}} ; B s1_{{c}} ;;
pe_{{c}}:
    SUB {{yp}} {{otc}} {{CTOUT}} ; ADD {{wot}} {{wot}} {{WBLOCK}} ; INC {{otc}} 1 ;
    BGE.S {{otc}} {{CTOUT}} done ;;
    SET {{vrow}} {{VR0}} ; SET {{slack}} {{BS0}} ;
    LD.MULT R1 {{wot}} {{cr.wb}} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ; B bc_{{c}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{wot}} CR0 ;;
    INC {{c128}} 128 ; SET {{otc}} CR1 ; SUB {{yp}} {{zero}} {{CTOUT}} ;
    LD.MULT R1 {{zero}} {{cr.wb}} ;;
    SET {{vrow}} {{VR0}} ; SET {{slack}} {{BS0}} ; SET {{xb}} {{XB0}} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ; SET {{wsk}} CR0 ; SET {{lane}} {{MODE}} ;;
{%- for c in range(11) %}
    BEQ {{lane}} CR0 bc_{{c}} ; DEC {{lane}} 1 ;;
{%- endfor %}
    B bc_11 ;;
{%- for c in range(12) %}
{{ body(c, c % 3, c >= 6) }}
{%- endfor %}
done:
    HALT ;;
