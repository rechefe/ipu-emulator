{#- ==========================================================================
    conv2d_tm_agg.asm -- pixel-major Conv2d in the dot orientation, cout <= 128, y[p, o] = act(b[o] + SUM_{t, dh, dw} w[o, tile t, dh, dw] . x[tap(p, dh, dw), tile t] (+ r[p, o])), FP32

    conv2d_tm puts the output channels in the lanes: per (tap, input
    channel) one MULT.RC.VE whatever cout is, so a conv with few outputs (a
    16-channel tail tile, a 64-channel RefineNet conv) leaves lanes empty.
    Here the input channels are in the lanes (conv1x1_tm_c64's orientation):
    per (tap in range, input tile t, output o) one MULT.RC.VV of the x tile
    (R0) by the weight row W[o, t, dh, dw] (R_CYCLIC slot 0) and AGG.SUM
    into lane o of R_ACC. A tap costs ct (r + 1) words (r = cout MACs and an
    x-row load a tile) against conv2d_tm's cin + ct: it wins when ct cout <
    cin. One pixel accumulates at a time, so every pixel clips its own window
    (no zero padding, no wasted MAC): the edge taps are skipped exactly as in
    conv2d_tm (this program is conv2d_tm.asm with the inner loop over the
    outputs instead of the input channels). The pair-sharing form (two
    pixels on one weight row, conv1x1_tm_c64) saves the x-row word (1 / (r +
    1)) but needs the edge taps of one pixel zeroed for the other: not worth
    it at r >= 16.

    LAYOUT
      x   ["h_in", "w_in", "cin"]: conv2d_tm's (row (h w_in + w) ct + t,
          zero past cin); any cin (the last tile part-filled is fine: its
          weight rows are zero past cin).
      wb  ["cout", "cin kh kw + 1"]: conv2d_tm's logical tensor; stored
          (pack.py) row 0 the bias (lanes o, and 64 + o when y_p64), row 1 +
          ((dh kw + dw) ct + t) r + o = w[o, 128 t .., dh, dw] in the lanes.
      r   (residual), y ["h_out", "w_out", "cout"]: y_p64 = 0 one pixel a row
          (conv2d_tm's: lanes past cout 0); y_p64 = 1 (cout <= 64) P64,
          conv2d_tm_c64's (row h w2 + w // 2, lanes 64 (w % 2) + o; an odd
          width's pad pixel holds act(b)).

    MAPPING: R_ACC is seeded with the bias (R1, MULT.VE .FIRST) and the
    residual (R_CYCLIC slot 1), then per (tap in range, tile): r inner words
    (INC lane, INC wp, LD the NEXT weight row into slot 0, MULT.RC.VV slot 0
    x R0, AGG.SUM lane, BLT.S) and the x-row word (LD.MULT R0 the next x row,
    reset the lane). WINDOW, clipping, segments and row steps: conv2d_tm's
    (its header), weight rows counted ct r a tap instead of cin. P64: the
    pair's first pixel (part A) seeds and loads the residual, the second (B)
    accumulates into lanes 64 + o and stores; A's store word goes to B, B's
    to A (an odd width's last A stores in the row step's first word).

    CYCLES = SUM over pixels of
               nkh nkw ct (r + 1) + 2 nkh + 5
               + [khmin > 0] (1 + khmin) + [kwmin > 0] (1 + kwmin)
               + [kwr > 0] (1 + kwr) + [kwmin + kwr > 0] (nkh - 1)
             + per output row 3 + [bottom clipped], + 5 + mode
             (mode = act + 3 residual + 6 y_p64; test_conv2d_tm_agg pins it).
    That is conv2d_tm's count with cin + ct_in a tap replaced by ct (r + 1)
    and one output tile, so the saving is (cin - ct cout) a tap in range:
    DreamerV3's 96 -> 144 3x3 at 32 x 32 as conv2d_tm 96 -> 128 + this
    96 -> 16: 1,737,294 -> 1,030,418 (1.69x); Depth Anything V2-S (518 px)
    layer2/3/4_rn, 3x3 96 / 192 / 384 -> 64 at 74 / 37 / 19: 8.27M (conv2d_tm,
    192 as the 128 + 64 split chain) -> 5.36M (test_the_real_shapes).
    SLOT FLOOR: LOAD, one weight row a MAC + one x row a tile; MULT is busy
    r / (r + 1) of the tap words. Utilisation = cin / (128 ct) of that.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 wb, CR4 r | no_r, CR5 y, CR6 bs0 = (h_in + ph - kh) pitch,
      CR7 (.L r - 2, .H pitch), CR8 (.L sw ct, .H kw ct - pitch), CR9 (.L kh
      pitch - 1, .H sh pitch), CR10 (.L -ph pitch, .H -pw ct), CR11 (.L the
      last pixel's xb, .H r + 62), CR12 (.L 63, .H kw ct r), CR13 (.L ct r,
      .H ct), CR14 (.L pitch - 1), CR15 (.L DS = every lane, .H mode).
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
{%- set XBL = cr.xbl ~ ".L" %}
{%- set LBB = cr.xbl ~ ".H" %}
{%- set C63 = cr.wkr ~ ".L" %}
{%- set KWT = cr.wkr ~ ".H" %}
{%- set WTAP = cr.tap ~ ".L" %}
{%- set CTIN = cr.tap ~ ".H" %}
{%- set PM1 = cr.pm1 ~ ".L" %}
{%- set BS0 = cr.bs0 %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0 (the weight row), mask shift -#}
{%- set lane = "LR1" %}    {#- the AGG lane = the output channel (+ 64 in part B); setup scratch -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set c128 = "LR4" %}    {#- 128: R1 in Ra, R_CYCLIC slot 1 -#}
{%- set xl = "LR5" %}      {#- the segment's last x row -#}
{%- set xlast = "LR6" %}   {#- the pixel's last x row; right-clip scratch -#}
{%- set xj = "LR7" %}      {#- x jump to the next segment, negated: nkw ct - pitch -#}
{%- set wsk = "LR8" %}     {#- weight rows of the clipped taps of a kernel row -#}
{%- set yp = "LR9" %}      {#- y / r row -#}
{%- set xb = "LR10" %}     {#- the window's first column, in x rows: wlo ct -#}
{%- set vrow = "LR11" %}   {#- the window's first image row, in x rows: hlo pitch -#}
{%- set slack = "LR12" %}  {#- (h_in - hlo - kh) pitch: negative = bottom clip -#}
{%- set vlr = "LR13" %}    {#- the last segment's first row - 1 + pitch -#}

{#- part: "P" one pixel a row; "A" / "B" the P64 pair's first / second pixel #}
{%- macro body(c, act, res, part) %}
{%- if act == 0 %}
{%- set store = "ACTIVATE.QUANTIZE identity " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- elif act == 1 %}
{%- set store = "ACTIVATE.QUANTIZE relu " ~ DS ~ " " ~ QF ~ " " ~ cr.y ~ " " ~ yp %}
{%- else %}
{%- set store = "ACTIVATE.EXACT silu " ~ DS ~ " " ~ cr.y ~ " " ~ yp %}
{%- endif %}
{%- set k = c ~ part %}
{%- set first = c ~ ("A" if part != "P" else "P") %}
{%- set nxt = c ~ {"P": "P", "A": "B", "B": "A"}[part] %}
{%- set reset = ("ADD " ~ lane ~ " " ~ zero ~ " " ~ C63) if part == "B" else ("SUB " ~ lane ~ " " ~ zero ~ " CR1") %}
{%- set bound = LBB if part == "B" else LBL %}
{%- set seeds = res and part != "B" %}
{#- S1: the window's first row; parts P / A seed R_ACC and step the y row #}
s1_{{k}}:
    ADD {{xp}} {{vrow}} CR0 ; SET {{wp}} CR1 ;{% if part != "B" %} INC {{yp}} 1 ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;{% endif %}
    BGE.S {{vrow}} CR0 s2_{{k}} ;;
    SUB {{lane}} {{zero}} {{vrow}} ;;
top_{{k}}:
    ADD {{wp}} {{wp}} {{KWT}} ; ADD {{xp}} {{xp}} {{P}} ; SUB {{lane}} {{lane}} {{P}} ;
    BGT.S {{lane}} {{P}} top_{{k}} ;;
s2_{{k}}:
    ADD {{xj}} {{xb}} CR0 ; ADD {{xl}} {{xb}} {{KWCTMP}} ;
{%- if seeds %}
    LD.MULT.CYCLIC {{yp}} {{R}} {{c128}} ;
{%- endif %}
    BGE.S {{xb}} CR0 s3_{{k}} ;;
    SUB {{lane}} {{zero}} {{xb}} ; SET {{xj}} CR0 ;;
left_{{k}}:
    ADD {{wsk}} {{wsk}} {{WTAP}} ; SUB {{lane}} {{lane}} {{CTIN}} ;
    BGT.S {{lane}} {{CTIN}} left_{{k}} ;;
s3_{{k}}:
    ADD {{wp}} {{wp}} {{wsk}} ; ADD {{xp}} {{xp}} {{xj}} ; ADD {{lane}} {{xp}} {{PM1}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
{%- if seeds %}
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
{%- endif %}
    BLE.S {{xl}} CR0 s4_{{k}} ;;
    ADD {{xlast}} {{xl}} CR0 ; SET {{xl}} CR0 ;;
right_{{k}}:
    ADD {{wsk}} {{wsk}} {{WTAP}} ; SUB {{xlast}} {{xlast}} {{CTIN}} ;
    BGT.S {{xlast}} {{CTIN}} right_{{k}} ;;
s4_{{k}}:
    ADD {{xlast}} {{vlr}} {{xl}} ; SUB {{xj}} {{xl}} {{xj}} ; ADD {{xl}} {{lane}} {{xl}} ;;
    {{ reset }} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    B inner_{{k}} ;;
{#- the next kernel row: x pitch rows on, weights kw ct r rows on #}
seg_{{k}}:
    SUB {{xp}} {{xp}} {{xj}} ; ADD {{xl}} {{xl}} {{P}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BEQ {{wsk}} CR0 inner_{{k}} ;;
    ADD {{wp}} {{wp}} {{wsk}} ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    B inner_{{k}} ;;
{#- r outputs of one (tap, tile): x tile (R0) . weight row (slot 0) into lane o #}
inner_{{k}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.wb}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    BLT.S {{lane}} {{bound}} inner_{{k}} ;;
    INC {{xp}} 1 ; {{ reset }} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{xp}} {{xl}} inner_{{k}} ;;
    BLT.S {{xl}} {{xlast}} seg_{{k}} ;;
{#- ST: the next pixel's window column; P and B store; not past the row's last pixel: the next part #}
    ADD {{xb}} {{xb}} {{C1}} ; SET {{wsk}} CR0 ;
{%- if part != "A" %}
    {{ store }} ;
{%- endif %}
    BLT.S {{xb}} {{XBL}} s1_{{nxt}} ;;
{#- the next output row (an A here: an odd width's last pixel, stored now); past the last, done #}
    ADD {{vrow}} {{vrow}} {{SHP}} ; SUB {{slack}} {{slack}} {{SHP}} ; SET {{xb}} {{XB0}}{% if part == "A" %} ;
    {{ store }}{% endif %} ;;
    ADD {{vlr}} {{vrow}} {{KHPM1}} ;
    BLT.S {{slack}} {{VR0}} done ;;
{%- if part != "B" %}
bc_{{k}}:
{%- endif %}
    BGE.S {{slack}} CR0 s1_{{first}} ;;
    ADD {{vlr}} {{vlr}} {{slack}} ; B s1_{{first}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{lane}} {{MODE}} ;;
    INC {{c128}} 128 ; SUB {{yp}} {{zero}} CR1 ; SET {{vrow}} {{VR0}} ;
    LD.MULT R1 {{zero}} {{cr.wb}} ;;
    SET {{slack}} {{BS0}} ; SET {{xb}} {{XB0}} ; SET {{wsk}} CR0 ;;
{%- for c in range(11) %}
    ADD {{vlr}} {{vrow}} {{KHPM1}} ; DEC {{lane}} 1 ;
    BEQ {{lane}} CR0 bc_{{c}}{{ "P" if c < 6 else "A" }} ;;
{%- endfor %}
    ADD {{vlr}} {{vrow}} {{KHPM1}} ; B bc_11A ;;
{%- for c in range(12) %}
{%- if c < 6 %}
{{ body(c, c % 3, c % 6 >= 3, "P") }}
{%- else %}
{{ body(c, c % 3, c % 6 >= 3, "A") }}
{{ body(c, c % 3, c % 6 >= 3, "B") }}
{%- endif %}
{%- endfor %}
done:
    HALT ;;
