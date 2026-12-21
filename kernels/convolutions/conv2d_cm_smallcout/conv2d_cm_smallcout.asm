{#- ==========================================================================
    conv2d_cm_smallcout.asm -- channel-major Conv2d for few output channels, y[o, q] = b[o] (or y_in[o, q]) + SUM_{c, dh, dw} w[o, c, dh, dw] * xp[c, q + dh * pitch + dw], FP32

    The image-output convolutions whose cout (1..8) leaves conv2d_tm's
    channel lanes empty: DreamerV3's decoder output conv 96 -> 3, k 5, 64x64
    (stride 1, 'same'), PerAct's 3x3x3 64 -> 1 trans_decoder (one call per
    output depth and depth tap, acc = true adds into the previous call's y).
    PIXELS are in the lanes: an output row is 128 consecutive pixels of one
    output channel. One binary for every shape: k = 3 / 5 / 7 picks an
    unrolled body at run time (CR12), every count is a CR.

    LAYOUT (channel-major, padded pitch: pitch = w + p + extra, p = (k-1)/2)
      x   [cin, h, w], stored (pack conv2d_cm_x) one block of ps rows per
          channel plus one zero block: element (i, j) of channel c at
          (i + p) * pitch + j + p of the flattened block, zero elsewhere (the
          p zero columns between image rows are both pads).
      wb  [cout, cin * k * k + 1] (torch's weight flattened, then the bias),
          stored (pack conv2d_cm_weights) one row a unit (o, dh, c), o, dh,
          c-fastest: w[o, c, dh, dw] in lane (dh * pitch) % 128 + dw, the
          bias in lane 127 of the unit (o, 0, 0); one zero row after.
      y, y_in [cout, nb * 128]: pixel (i, j) of channel o at i * pitch + j;
          lanes j >= w of a pitch (and past h * pitch) hold the same sum
          over the zero-padded plane (the reference reproduces them).

    MAPPING: R_ACC = one output row (o, block b), seeded with the bias
    (MULT.EE R1 lane 127 x 1.0) or y_in (acc), then a UNIT per (kernel row
    dh, input channel c): k words, one MULT.RC.VE a tap: R_CYCLIC from
    element pairbase + off + dw times Ra[the same LR] (pairbase is 128 or
    384, so Ra index 128 + off + dw = R1 lane off + dw: the weight). The
    unit's window xp[c, 128 b + dh pitch ...] is two x rows (xdh = b + dh
    pitch // 128, off = dh pitch % 128 needs off + k - 1 <= 127: off_ok);
    each unit prefetches the next channel's two rows into the other half
    of R_CYCLIC (words 0, 1) and the next weight row into R1 (last word).
    Per dh 1 word (+ 3 + carry when another kernel row follows), per
    output row 4 + acc words of seed and first window and 3 of store.
    CYCLES = 5 + (k > 3) + cout nb (4 + acc + k (cin k + 1) + 3 (k - 1)
             + ((k - 1) (pitch % 128)) // 128 + 3) + cout - 1
    MULT busy = k^2 cin of each output row's words. Dreamer 96 -> 3 k 5
    64x64 (pitch 66): 240 182 cycles, 95.9% (conv2d_tm: 9.63M, 2.4%);
    PerAct 64 -> 1 k 3 100x100 (pitch 101, acc): 46 931 a call, 95.9%.

    ABI: CR2 x, CR3 wb, CR4 y, CR5 y_in | no_y_in, CR6 cin - 1, CR7 ps - 1,
    CR8 (.L pitch % 128, .H pitch // 128), CR9 nb, CR10 cout nb - 1, CR11
    k cin, CR12 (k - 3) / 2, CR13 acc. CR15.L = the default DS, QF CR0.L.
    The program sets every LR it reads; R_ACC is seeded by .FIRST.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set YIN = cr.y_in if acc else cr.no_y_in %}
{%- set PO = cr.pstep ~ ".L" %}
{%- set PR = cr.pstep ~ ".H" %}
{%- set zero = "LR0" %}
{%- set rc = "LR1" %}      {#- R_CYCLIC element = Ra weight element of the tap -#}
{%- set s = "LR2" %}       {#- R_CYCLIC slot of the last x row loaded -#}
{%- set xr = "LR3" %}      {#- x row of the prefetch -#}
{%- set wp = "LR4" %}      {#- weight row of the unit -#}
{%- set wbnd = "LR5" %}    {#- the kernel row's last unit's weight row -#}
{%- set c128 = "LR6" %}
{%- set xdh = "LR7" %}     {#- channel 0's first x row of the kernel row -#}
{%- set off = "LR8" %}     {#- (dh pitch) % 128 -#}
{%- set ys = "LR9" %}      {#- y row, pre-offset -1 -#}
{%- set xb = "LR10" %}     {#- block b -#}
{%- set wend = "LR11" %}   {#- the output channel's weight rows end -#}
{%- set bl = "LR12" %}     {#- 255: R1 lane 127, the bias -#}
{%- set t = "LR13" %}
{%- set MUL = "MULT.RC.VE " ~ rc ~ " " ~ rc ~ " 0 " ~ zero ~ " " ~ DS ~ " " ~ QF %}

{%- macro body(kk) %}
body_{{kk}}:
    INC {{rc}} {{127 + kk}} ;;
ob_{{kk}}:
    SET {{xdh}} {{xb}} ; ADD {{wend}} {{wp}} {{cr.kcin}} ;
    LD.MULT R1 {{wp}} {{cr.wb}} ; BEQ {{cr.acc}} CR0 bias_{{kk}} ;;
    ADD {{t}} {{ys}} CR1 ; LD.MULT.CYCLIC {{t}} {{YIN}} {{s}} ;;
    MULT.RC.VE {{s}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ; B pair_{{kk}} ;;
bias_{{kk}}:
    MULT.EE {{bl}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
pair_{{kk}}:
    ADD {{rc}} {{rc}} {{c128}} ; INC.MODP2 {{s}} {{c128}} 9 ; ADD {{wbnd}} {{wp}} {{cr.cinm1}} ;
    LD.MULT.CYCLIC {{xdh}} {{cr.x}} {{s}} ;;
    ADD {{rc}} {{rc}} {{c128}} ; INC.MODP2 {{s}} {{c128}} 9 ; ADD {{xr}} {{xdh}} CR1 ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{s}} ;;
unit_{{kk}}:
    INC {{rc}} {{257 - kk}} ; INC.MODP2 {{s}} {{c128}} 9 ; ADD {{xr}} {{xr}} {{cr.psm1}} ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{s}} ; {{MUL}} ; ACC.ADD ;;
    INC {{rc}} 1 ; INC.MODP2 {{s}} {{c128}} 9 ; INC {{xr}} 1 ;
    LD.MULT.CYCLIC {{xr}} {{cr.x}} {{s}} ; {{MUL}} ; ACC.ADD ;;
{%- for _ in range(kk - 3) %}
    INC {{rc}} 1 ; {{MUL}} ; ACC.ADD ;;
{%- endfor %}
    INC {{rc}} 1 ; INC {{wp}} 1 ; LD.MULT R1 {{wp}} {{cr.wb}} ; {{MUL}} ; ACC.ADD ;
    BLT.S {{wp}} {{wbnd}} unit_{{kk}} ;;
    ADD {{off}} {{off}} {{PO}} ; ADD {{xdh}} {{xdh}} {{PR}} ; ADD {{rc}} {{rc}} {{PO}} ;
    BGE.S {{wp}} {{wend}} end_{{kk}} ;;
    BLT.S {{off}} {{c128}} pair_{{kk}} ;;
    SUB {{off}} {{off}} {{c128}} ; SUB {{rc}} {{rc}} {{c128}} ; INC {{xdh}} 1 ; B pair_{{kk}} ;;
end_{{kk}}:
    INC {{ys}} 1 ; INC {{xb}} 1 ; SUB {{rc}} {{rc}} {{off}} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{ys}} ;;
    SET {{off}} CR0 ; BGE.S {{ys}} {{cr.ylast}} done ;;
    SUB {{wp}} {{wp}} {{cr.kcin}} ; BLT.S {{xb}} {{cr.nb}} ob_{{kk}} ;;
    ADD {{wp}} {{wp}} {{cr.kcin}} ; SET {{xb}} CR0 ; B ob_{{kk}} ;;
{%- endmacro %}
    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{bl}} CR0 ;;
    INC {{c128}} 128 ; INC {{bl}} 255 ; SET {{s}} CR0 ;;
    SET {{xb}} CR0 ; SET {{wp}} CR0 ; SET {{off}} CR0 ;;
    SUB {{ys}} {{zero}} CR1 ; SET {{rc}} CR0 ; BEQ {{cr.kc}} CR0 body_3 ;;
    BEQ {{cr.kc}} CR1 body_5 ;;
{{ body(7) }}
{{ body(5) }}
{{ body(3) }}
done:
    HALT ;;
