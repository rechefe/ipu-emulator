{#- ==========================================================================
    maxpool2d_tm.asm -- y[oh, ow, c] = max over the in-range taps of
    x[2 oh - 1 + dh, 2 ow - 1 + dw, c] (dh, dw < 3): torch MaxPool2d(3, 2, 1)
    on a pixel-major image, FP32

    The ResNet-18 stem pool (Diffusion Policy's vision encoder; RT-1's
    EfficientNet-B3 has no such pool),
    between the stem (gemm_tm on im2col patches: one pixel a row, 64
    channels in lanes 0-63) and layer1 (conv2d_tm_c64, which reads P64).
    LAYOUT: x ["h_in", "w_in", "channels"], row h * w_in + w, zero past
      channels (lanes 64.. zero when channels <= 64). y (pack "pixels64"):
      channels <= 64 (g = 2) P64, row oh * groups + ow // 2, lanes
      64 (ow % 2) + c (an odd w_out leaves each row's last upper half a pad
      pixel: it holds the max of some in-range taps, nothing reads it);
      64 < channels <= 128 (g = 1) one pixel a row, row oh * w_out + ow.
    X_P64 = 1 (channels <= 64, w_in >= 2): x is P64 (conv2d_tm_c3's stem
      output), row h * ceil(w_in / 2) + w // 2, lanes 64 (w % 2) + c. The
      same 18 words a group walk P64 rows: taps a, m, e sit in a row's
      upper half (low window rc_idx 64, high 0), b, d in its lower half (low
      0, high 448); a clipped tap becomes an in-range tap of the same half
      (the pad pixel's, any in-range row). The prologue's fourth word
      branches to its own fifth: the cycles are the same.
    PADDING: a clipped tap is replaced by an in-range tap of the same window
      (the clamped row / column), so the max is over the in-range taps only
      and every group costs the same words.
    THE REPACK RIDES THE POOL (g = 2): one accumulator row holds output
      pixels 2c (lanes 0-63) and 2c + 1 (lanes 64-127). A tap row sits in
      R_CYCLIC slot 0 (lanes 0-63 the pixel, 64.. zero). The low pixel's tap
      is MULT.RC.VE at rc_idx 0 under R_MASK slot 1 (lanes 0-63); the high
      pixel's at rc_idx 448 = -64 (the window's lanes 64.. are slot 0's
      elements 0..63) under slot 2 (lanes 64-127). The DS's mask_type is
      -inf, so a masked half leaves the running ACC.MAX as it is. Column
      4c + 1 is a tap of both pixels: one load, two MULTs.
    ORDER (g = 2), a group: image rows A B C (2 oh - 1 .. 2 oh + 1, clamped);
      per row the columns a b m (low) then m d e (high), a..e = 4c - 1 ..
      4c + 3 (clamped): 18 words, 15 loads (a row loaded one word ahead of
      its MULT; MULT reads R_CYCLIC at cycle start, so the next tap loads
      into the same slot in the word that reads it). The next group's a is
      this one's e. g = 1: per row l m r = 2 ow - 1 .. 2 ow + 1, 9 words.
    SLOT FLOOR: one MULT a tap of each output pixel (an input row holds one
      pixel, so a MULT serves one pixel's half): 9 a pixel, met; LOAD 15 a
      group of 18 words. The program adds 4 words an output row (the last
      group's column clamp + the row step; 2 for the last row), and one
      more when the row has 2 groups or more (the clamp word is passed
      again on the way out).
      CYCLES = 4 + h_out (groups (9 g) + 4 + [groups > 1])
               + [h_in odd and h_in > 1]
      (groups = ceil(w_out / g)), pinned by test_maxpool2d_tm.py.
      ResNet-18 @ 224 (112 x 112 x 64): 28508 (9.09 a pixel); Diffusion
      Policy crop 76 (38 x 38 x 64): 3519, crop 84 (42 x 42 x 64): 4267.
    ABI: CR2 x  CR3 y  CR4 lanes (R_MASK image)  CR5 rc0 = min(1, h_in - 1)
      w_in  CR6 2 w_in  CR7 2 (h_out - 1) w_in  CR8 h_in w_in  CR9 (.L
      groups - 1, .H groups)  CR10 (.L m0, .H d0)  CR11 (.L e0, .H the last
      group's m)  CR12 (.L last d, .H last e)  CR13 g - 1  CR14 (.L x_p64, .H 64)  CR15 (.L
      ds(128) mask -inf, .H QF).
    The last group of a row prefetches row rA + e (in x); the next row's
    first word reloads it.
    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set LIM = cr.lims ~ ".L" %}
{%- set NG = cr.lims ~ ".H" %}
{%- set M0 = cr.cols0 ~ ".L" %}
{%- set D0 = cr.cols0 ~ ".H" %}
{%- set E0 = cr.colsm ~ ".L" %}
{%- set ML = cr.colsm ~ ".H" %}
{%- set DL = cr.colsl ~ ".L" %}
{%- set EL = cr.colsl ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, low window, mask shift -#}
{%- set N = "LR1" %}      {#- 448: the high window -#}
{%- set p = "LR2" %}      {#- the x row loaded -#}
{%- set q = "LR3" %}      {#- the y row stored -#}
{%- set c = "LR4" %}      {#- groups done in the row -#}
{%- set rA = "LR5" %}     {#- image rows A, B, C times w_in -#}
{%- set rB = "LR6" %}
{%- set rC = "LR7" %}
{%- set a = "LR8" %}      {#- the tap columns -#}
{%- set b = "LR9" %}
{%- set m = "LR10" %}
{%- set d = "LR11" %}
{%- set e = "LR12" %}
{%- set U = "LR13" %}     {#- 64: a P64 row's upper half, low window (x_p64) -#}
{%- set P64 = cr.p64 ~ ".L" %}

{%- macro lo(first=False) -%}
MULT.RC.VE {{Z}} CR1 1 {{Z}} {{DS}} {{QF}} ; {{ "ACC.MAX.FIRST" if first else "ACC.MAX" }}
{%- endmacro %}
{%- macro hi() -%}
MULT.RC.VE {{N}} CR1 2 {{Z}} {{DS}} {{QF}} ; ACC.MAX
{%- endmacro %}
{%- macro lo_at(rc, first=False) -%}
MULT.RC.VE {{rc}} CR1 1 {{Z}} {{DS}} {{QF}} ; {{ "ACC.MAX.FIRST" if first else "ACC.MAX" }}
{%- endmacro %}
{%- macro hi_at(rc) -%}
MULT.RC.VE {{rc}} CR1 2 {{Z}} {{DS}} {{QF}} ; ACC.MAX
{%- endmacro %}
{%- macro one(first=False) -%}
MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; {{ "ACC.MAX.FIRST" if first else "ACC.MAX" }}
{%- endmacro %}
{%- macro ld(row, col) -%}
ADD {{p}} {{row}} {{col}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}}
{%- endmacro %}

{%- macro rowend(t) %}
{#- the next output row: rows step 2, columns restart (a = 0 is the left clip) #}
    SET {{rA}} {{rC}} ; ADD {{rB}} {{rB}} {{cr.w2x}} ; ADD {{rC}} {{rC}} {{cr.w2x}} ;
    BEQ {{rB}} {{cr.rbl}} done ;;
    SET {{c}} CR0 ; SET {{a}} CR0 ; SET {{m}} {{M0}} ;
    BEQ {{rC}} {{cr.hw}} bot_{{t}} ;;
r3_{{t}}:
    SET {{b}} CR0 ; SET {{d}} {{D0}} ; SET {{e}} {{E0}} ;
    LD.MULT.CYCLIC {{rA}} {{cr.x}} {{Z}} ;
    B top_{{t}} ;;
bot_{{t}}:
    SET {{rC}} {{rB}} ; B r3_{{t}} ;;
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{N}} CR0 ; SET {{rA}} CR0 ; LD.MASK {{Z}} {{cr.lanes}} ;;
    INC {{N}} 224 ; SUB {{q}} {{Z}} CR1 ; SET {{rB}} CR0 ; LD.MULT.CYCLIC {{Z}} {{cr.x}} {{Z}} ;;
    ADD {{N}} {{N}} {{N}} ; SET {{rC}} {{cr.rc0}} ; SET {{c}} CR0 ;;
    SET {{a}} CR0 ; SET {{b}} CR0 ; SET {{m}} {{M0}} ; BNE {{P64}} CR0 p64 ;;
    SET {{d}} {{D0}} ; SET {{e}} {{E0}} ; BEQ {{cr.mode}} CR0 top_1 ;;
{#- g = 2: pixels 2c (low lanes) and 2c + 1 (high lanes) #}
top_2:
    INC {{q}} 1 ; {{ ld(rA, b) }} ; {{ lo(True) }} ;;
    {{ ld(rA, m) }} ; {{ lo() }} ;;
    {{ lo() }} ;;
    {{ ld(rA, d) }} ; {{ hi() }} ;;
    {{ ld(rA, e) }} ; {{ hi() }} ;;
    {{ ld(rB, a) }} ; {{ hi() }} ;;
    {{ ld(rB, b) }} ; {{ lo() }} ;;
    {{ ld(rB, m) }} ; {{ lo() }} ;;
    {{ lo() }} ;;
    {{ ld(rB, d) }} ; {{ hi() }} ;;
    {{ ld(rB, e) }} ; {{ hi() }} ;;
    {{ ld(rC, a) }} ; {{ hi() }} ;;
    {{ ld(rC, b) }} ; {{ lo() }} ;;
    INC {{b}} 4 ; {{ ld(rC, m) }} ; {{ lo() }} ;;
    INC {{c}} 1 ; {{ lo() }} ;;
    {{ ld(rC, d) }} ; {{ hi() }} ;;
    INC {{m}} 4 ; INC {{d}} 4 ; {{ ld(rC, e) }} ; {{ hi() }} ;;
    SET {{a}} {{e}} ; INC {{e}} 4 ; {{ ld(rA, e) }} ; {{ hi() }} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{q}} ;
    BLT.S {{c}} {{LIM}} top_2 ;;
    SET {{m}} {{ML}} ; SET {{d}} {{DL}} ; SET {{e}} {{EL}} ;
    BLT.S {{c}} {{NG}} top_2 ;;
{{- rowend(2) }}
{#- g = 1: one output pixel a row #}
top_1:
    INC {{q}} 1 ; {{ ld(rA, b) }} ; {{ one(True) }} ;;
    {{ ld(rA, m) }} ; {{ one() }} ;;
    {{ ld(rB, a) }} ; {{ one() }} ;;
    {{ ld(rB, b) }} ; {{ one() }} ;;
    INC {{c}} 1 ; {{ ld(rB, m) }} ; {{ one() }} ;;
    {{ ld(rC, a) }} ; {{ one() }} ;;
    {{ ld(rC, b) }} ; {{ one() }} ;;
    INC {{b}} 2 ; {{ ld(rC, m) }} ; {{ one() }} ;;
    SET {{a}} {{m}} ; INC {{m}} 2 ; {{ ld(rA, m) }} ; {{ one() }} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{q}} ;
    BLT.S {{c}} {{LIM}} top_1 ;;
    SET {{m}} {{ML}} ;
    BLT.S {{c}} {{NG}} top_1 ;;
{{- rowend(1) }}
{#- x_p64 (g = 2): the same words over P64 rows. A tap's pixel sits in its
    row's lower (b, d) or upper (a, m, e) half: the low window reads the
    upper half at rc_idx 64, the high window the lower half at 448 #}
p64:
    SET {{d}} {{D0}} ; SET {{e}} {{E0}} ; SET {{U}} {{cr.p64}}.H ; B top_3 ;;
top_3:
    INC {{q}} 1 ; {{ ld(rA, b) }} ; {{ lo_at(U, True) }} ;;
    {{ ld(rA, m) }} ; {{ lo_at(Z) }} ;;
    {{ lo_at(U) }} ;;
    {{ ld(rA, d) }} ; {{ hi_at(Z) }} ;;
    {{ ld(rA, e) }} ; {{ hi_at(N) }} ;;
    {{ ld(rB, a) }} ; {{ hi_at(Z) }} ;;
    {{ ld(rB, b) }} ; {{ lo_at(U) }} ;;
    {{ ld(rB, m) }} ; {{ lo_at(Z) }} ;;
    {{ lo_at(U) }} ;;
    {{ ld(rB, d) }} ; {{ hi_at(Z) }} ;;
    {{ ld(rB, e) }} ; {{ hi_at(N) }} ;;
    {{ ld(rC, a) }} ; {{ hi_at(Z) }} ;;
    {{ ld(rC, b) }} ; {{ lo_at(U) }} ;;
    INC {{b}} 2 ; {{ ld(rC, m) }} ; {{ lo_at(Z) }} ;;
    INC {{c}} 1 ; {{ lo_at(U) }} ;;
    {{ ld(rC, d) }} ; {{ hi_at(Z) }} ;;
    INC {{m}} 2 ; INC {{d}} 2 ; {{ ld(rC, e) }} ; {{ hi_at(N) }} ;;
    SET {{a}} {{e}} ; INC {{e}} 2 ; {{ ld(rA, e) }} ; {{ hi_at(Z) }} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{q}} ;
    BLT.S {{c}} {{LIM}} top_3 ;;
    SET {{m}} {{ML}} ; SET {{d}} {{DL}} ; SET {{e}} {{EL}} ;
    BLT.S {{c}} {{NG}} top_3 ;;
{{- rowend(3) }}
done:
    HALT ;;
