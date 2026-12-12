{#- ==========================================================================
    maxpool2d_tm_ct.asm -- max pooling on a pixel-major image of any channel
    count, FP32: k = 3 torch MaxPool2d(3, 2, 1), y[oh, ow, c] = max over the
    in-range taps of x[2 oh - 1 + dh, 2 ow - 1 + dw, c] (dh, dw < 3); k = 2
    MaxPool2d(2, 2), y[oh, ow, c] = max of x[2 oh + dh, 2 ow + dw, c] (dh,
    dw < 2, floor: an odd side's last row / column is dropped).

    maxpool2d_tm's sibling for channels > 128 and the 2x2 pool (DreamerV3's
    encoder: stride-1 k5 conv then a 2x2 max-pool, at 96..288 channels).
    LAYOUT (conv2d_tm's for cin > 128): ct = ceil(channels / 128) rows a
      pixel; x row (h w_in + w) ct + t, y row (oh w_out + ow) ct + t, tile t
      in lanes 0..127, zero past channels.
    ORDER: per output row, per tile t, the row's pixels: k = 3 the taps
      (rA, rB, rC) x (a, b, m), a row loaded one word ahead of its MULT (MULT
      reads R_CYCLIC at cycle start), 9 words a pixel, the next pixel's a =
      this one's m; k = 2 (rA, rC) x (b, m), 4 words a pixel. Column
      registers count rows (column x ct + t), so a tile is t added once.
    PADDING (k = 3): a clipped tap is replaced by an in-range tap of the same
      window (row clamp at the row step, column clamp in the last pixel's
      m: maxpool2d_tm's g = 1 scheme), so every pixel costs 9 words.
    SLOT FLOOR: one MULT a tap, k^2 a pixel tile, met. The program adds per
      tile 3 words (tile step) and, k = 3, 1 + [w_out > 1] (the last pixel's
      column clamp, passed again on the way out); per row 3 words.
      CYCLES = 2 + h_out (ct (k^2 w_out + 3 + [k = 3] (1 + [w_out > 1])) + 3)
               + [k = 3 and h_in odd and h_in > 1]
      pinned by test_maxpool2d_tm_ct.py. DreamerV3 encoder pools (k = 2):
      64x64x96 4290, 32x32x144 2194, 16x16x192 586, 8x8x192 166 (7236).
    maxpool2d_tm is kept as it is (P64 output, P64 input, every CR used):
      a tile loop there would cost words on its one-pixel-a-row path.
    ABI: CR2 x  CR3 y  CR4 lanes  CR5 rc0 (row C: k = 3 min(1, h_in - 1)
      pitch; k = 2 pitch, its second row)  CR6 2 pitch  CR7 2 (h_out - 1) pitch
      CR8 h_in pitch  CR9 (.L w_out - 1, .H w_out)  CR10 (.L m0, .H the last
      pixel's m)  CR11 (.L ct, .H 2 ct)  CR12 (w_out - 1) ct  CR13 k - 2
      CR15 (.L ds(128) mask -inf, .H QF).   pitch = w_in ct.
    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; ACTIVATE reads the accumulator after the word's ACC.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set LIM = cr.lims ~ ".L" %}
{%- set NW = cr.lims ~ ".H" %}
{%- set M0 = cr.cols ~ ".L" %}
{%- set ML = cr.cols ~ ".H" %}
{%- set CT = cr.cts ~ ".L" %}
{%- set CT2 = cr.cts ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, window 0, mask shift -#}
{%- set p = "LR2" %}      {#- the x row loaded -#}
{%- set q = "LR3" %}      {#- the y row stored -#}
{%- set c = "LR4" %}      {#- pixels done in the row's tile -#}
{%- set rA = "LR5" %}     {#- image rows, times pitch -#}
{%- set rB = "LR6" %}
{%- set rC = "LR7" %}
{%- set a = "LR8" %}      {#- tap columns, times ct, plus t -#}
{%- set b = "LR9" %}
{%- set m = "LR10" %}
{%- set t = "LR11" %}     {#- the tile -#}
{%- set s = "LR12" %}     {#- q before the tile's first pixel -#}

{%- macro one(first=False) -%}
MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; {{ "ACC.MAX.FIRST" if first else "ACC.MAX" }}
{%- endmacro %}
{%- macro ld(row, col) -%}
ADD {{p}} {{row}} {{col}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}}
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{rA}} CR0 ; SET {{rB}} CR0 ; LD.MASK {{Z}} {{cr.lanes}} ;;
    SET {{rC}} {{cr.rc0}} ; SET {{t}} CR0 ; SUB {{s}} {{Z}} {{CT}} ;;
    SET {{c}} CR0 ; SET {{a}} CR0 ; SET {{b}} CR0 ;;
    SET {{m}} {{M0}} ; SET {{q}} {{s}} ; {{ ld(rA, t) }} ; BEQ {{cr.mode}} CR0 top_2 ;;
{#- k = 3 #}
top_3:
    ADD {{q}} {{q}} {{CT}} ; {{ ld(rA, b) }} ; {{ one(True) }} ;;
    {{ ld(rA, m) }} ; {{ one() }} ;;
    {{ ld(rB, a) }} ; {{ one() }} ;;
    {{ ld(rB, b) }} ; {{ one() }} ;;
    INC {{c}} 1 ; {{ ld(rB, m) }} ; {{ one() }} ;;
    {{ ld(rC, a) }} ; {{ one() }} ;;
    {{ ld(rC, b) }} ; {{ one() }} ;;
    ADD {{b}} {{b}} {{CT2}} ; {{ ld(rC, m) }} ; {{ one() }} ;;
    SET {{a}} {{m}} ; ADD {{m}} {{m}} {{CT2}} ; {{ ld(rA, m) }} ; {{ one() }} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{q}} ;
    BLT.S {{c}} {{LIM}} top_3 ;;
    ADD {{m}} {{t}} {{ML}} ;
    BLT.S {{c}} {{NW}} top_3 ;;
    INC {{t}} 1 ; INC {{s}} 1 ; SET {{c}} CR0 ; B tile_3 ;;
row_3:
    SET {{rA}} {{rC}} ; ADD {{rB}} {{rB}} {{cr.w2x}} ; ADD {{rC}} {{rC}} {{cr.w2x}} ;
    BEQ {{rB}} {{cr.rbl}} done ;;
    SET {{t}} CR0 ; ADD {{s}} {{s}} {{cr.qstep}} ; SET {{c}} CR0 ;
    BEQ {{rC}} {{cr.hw}} bot_3 ;;
tile_3:
    SET {{a}} {{t}} ; SET {{b}} {{t}} ; ADD {{m}} {{t}} {{M0}} ;
    BEQ {{t}} {{CT}} row_3 ;;
    SET {{q}} {{s}} ; {{ ld(rA, t) }} ; B top_3 ;;
bot_3:
    SET {{rC}} {{rB}} ; B tile_3 ;;
{#- k = 2: no clipping (floor) #}
top_2:
    ADD {{q}} {{q}} {{CT}} ; {{ ld(rA, m) }} ; {{ one(True) }} ;;
    {{ ld(rC, b) }} ; {{ one() }} ;;
    INC {{c}} 1 ; ADD {{b}} {{b}} {{CT2}} ; {{ ld(rC, m) }} ; {{ one() }} ;;
    ADD {{m}} {{m}} {{CT2}} ; {{ ld(rA, b) }} ; {{ one() }} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{q}} ;
    BLT.S {{c}} {{NW}} top_2 ;;
    INC {{t}} 1 ; INC {{s}} 1 ; SET {{c}} CR0 ; B tile_2 ;;
row_2:
    ADD {{rA}} {{rA}} {{cr.w2x}} ; ADD {{rC}} {{rC}} {{cr.w2x}} ; SET {{t}} CR0 ;
    BEQ {{rA}} {{cr.rbl}} done ;;
    ADD {{s}} {{s}} {{cr.qstep}} ;;
tile_2:
    SET {{b}} {{t}} ; ADD {{m}} {{t}} {{M0}} ;
    BEQ {{t}} {{CT}} row_2 ;;
    SET {{q}} {{s}} ; {{ ld(rA, t) }} ; B top_2 ;;
done:
    HALT ;;
