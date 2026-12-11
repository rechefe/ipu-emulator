{#- ==========================================================================
    pwconv2d_cm.asm -- channel-major pointwise (1x1) Conv2d, y[o, q] = act(m[q] b[o] + SUM_c w[o, c] x[c, q] (+ r[o, q])), FP32

    The small-channel MBConv 1x1 convolutions (EfficientNet-B0 / B3 expand
    and project at 16..48 channels, 48 x 48 .. 150 x 150: NoMaD, RT-1).
    Pixel-major (conv2d_tm, gemm_tm) puts the channels in the lanes, so cout
    24 fills 19% of them; here the PIXELS are in the lanes: every MAC is 128
    pixels whatever cin and cout are. One binary for every shape, act and
    residual setting (all CRs; the bodies are picked at run time).

    LAYOUT cm plane (pack.py "cm_plane"; conv2d_cm_smallcout's x layout)
      x, y, r ["c", "h", "w"]: channel c is nb rows, pixel (i, j) at element
          (i + pad) pitch + pad + j of its block, pitch = w + pad, nb =
          ceil(((h + 2 pad) pitch + pad) / 128); every other element ZERO.
          The pad ring is what a stride-1 k = 2 pad + 1 depthwise reads, and
          y keeps it zero (the bias is masked, act(0) = 0), so y feeds the
          next cm kernel with no repack.
      wb  ["cout", "cin + 1"] (torch's [cout, cin] weight, then the bias),
          stored (pack.py "cm_pw_weights") two rows an output channel:
          element c of the pair = w[o, c], element cin = b[o]; one zero row.
      m   scratch, nb + 1 rows: 1.0 at the image pixels, 0 elsewhere; row
          nb = row 0 (the last row's prefetch is the next channel's first).

    MAPPING: output channel o's weights sit in R0 / R1 (Ra element c, the
    bias at element cin) for its nb rows. A row (o, b) is
    seeded with m[b] times the bias (MULT.RC.VE .FIRST), then the residual
    row r[o, b] times 1.0, then one MULT.RC.VE per input channel: R_CYCLIC
    slot 0 = x[c, b] times Ra[c]. ONE R_CYCLIC slot does it all: a MULT
    reads the slot at cycle start, so the word that multiplies row k loads
    row k + 1 into the same slot. The last MAC word stores act(R_ACC) and
    loads the next row's mask.
    BIG cin (> 255, bodies 8-15): the weights are CH = ceil(cin / 255)
    chunks of 255 channels, one R0 / R1 pair each (chunk 0's element 255 =
    the bias): a row walks the chunks, two words reloading R0 / R1 between
    them (the x row for the next MAC already waits in the slot), and two at
    the row's end reload chunk 0.

    WORDS per row: A (seed, x[0]) [+ A2 the residual], cin - 1 loop words,
    Z (last MAC, store, next mask); per output channel T1, T2 (the weights).
    CYCLES = 5 + mode + cout (2 + nb (cin + 1 + res)), mode = act + 4 res;
    big cin: 6 + mode + cout nb (cin + 1 + res + 2 CH - [nl = 1]), mode =
    act + 4 res + 8, nl = cin - 255 (CH - 1) the last chunk's channels
    (test_pwconv2d_cm pins both). SLOT FLOOR: MULT and LOAD are both busy
    every row word (cin + 1 + res MULTs and loads a row: one accumulator, so
    an x row serves one output row); the program spends 2 words an output
    channel more (big cin: 2 CH a row, 0.7% at cin 576). Utilisation = MACs
    / (128 cycles) = cin / (cin + 1 + res) times the plane fill h w / (128
    nb) (48 x 48 pad 1: 90%; 150 x 150: 97.7%; 24 x 24: 75%).

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]): CR2 x, CR3 wb, CR4
    y, CR5 m, CR6 r | no_r, CR7 min(cin, 255) (the bias element), CR8 nb,
    CR9 nl - 3 (the (last chunk's) loop bound),
    CR10 nb - 1, CR11 cout nb - 1, CR12 mode (act 0 identity, 1 silu, 2
    relu, 3 relu6; + 4 with the residual, + 8 big cin), CR13 (.L CH - 1, .H
    the chunk whose successor is a 1-channel last chunk, or 32767), CR14 (.L 2
    CH, .H 253: the full chunk's loop bound). CR15.L = the default DS, QF CR0.L.
    The program sets every LR it reads; R_ACC is seeded by .FIRST; nothing
    is multiplied before it is loaded.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set R = cr.r if res else cr.no_r %}
{%- set MODE = cr.mode_r if res else cr.mode_nr %}
{%- set zero = "LR0" %}
{%- set mp = "LR1" %}      {#- mask row = block b -#}
{%- set bi = "LR2" %}      {#- Ra element of the bias (= min(cin, 255)) -#}
{%- set wp = "LR3" %}      {#- weight row pair of o -#}
{%- set yp = "LR4" %}      {#- y row, pre-offset -1 -#}
{%- set d = "LR5" %}       {#- dispatch counter -#}
{%- set xp = "LR6" %}      {#- x row c nb + b -#}
{%- set wi = "LR7" %}      {#- Ra element of the MAC (= c) -#}
{%- set t = "LR8" %}
{%- set ck = "LR9" %}      {#- big cin: the chunk -#}
{%- set wq = "LR10" %}     {#- big cin: the chunk's weight row pair -#}
{%- set FNS = ["identity", "silu", "relu", "relu6"] %}

{%- macro store(a) %}
{%- if a == 1 -%}
ACTIVATE.EXACT silu {{DS}} {{cr.y}} {{yp}}
{%- else -%}
ACTIVATE.QUANTIZE {{FNS[a]}} {{DS}} {{QF}} {{cr.y}} {{yp}}
{%- endif -%}
{%- endmacro %}

{%- macro body(a, r) %}
{%- set n = a + 4 * r %}
row_{{n}}:
{%- if r %}
    ADD {{t}} {{yp}} CR1 ; LD.MULT.CYCLIC {{t}} {{R}} {{zero}} ;
    MULT.RC.VE {{zero}} {{bi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{xp}} {{mp}} ; SUB {{wi}} {{zero}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ; BEQ {{cr.bidx}} CR1 z_{{n}} ;;
{%- else %}
    SET {{xp}} {{mp}} ; SUB {{wi}} {{zero}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{bi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ; BEQ {{cr.bidx}} CR1 z_{{n}} ;;
{%- endif %}
loop_{{n}}:
    ADD {{xp}} {{xp}} {{cr.nb}} ; INC {{wi}} 1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{wi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ; BLT.S {{wi}} {{cr.lb}} loop_{{n}} ;;
z_{{n}}:
    INC {{wi}} 1 ; INC {{mp}} 1 ; INC {{yp}} 1 ; LD.MULT.CYCLIC {{mp}} {{cr.m}} {{zero}} ;
    MULT.RC.VE {{zero}} {{wi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ; {{ store(a) }} ;
    BLT.S {{mp}} {{cr.nbm1}} row_{{n}} ;;
o_{{n}}:
    SET {{mp}} CR0 ; INC {{wp}} 2 ; LD.MULT R0 {{wp}} {{cr.wb}} ; BGE.S {{yp}} {{cr.ylast}} done ;;
    ADD {{t}} {{wp}} CR1 ; LD.MULT R1 {{t}} {{cr.wb}} ; B row_{{n}} ;;
{%- endmacro %}
{%- macro bigbody(a, r) %}
{%- set n = a + 4 * r + 8 %}
pre_{{n}}:
    SUB {{wp}} {{zero}} CR14.L ;;
o_{{n}}:
    SET {{mp}} CR0 ; ADD {{wp}} {{wp}} CR14.L ; LD.MULT R0 {{wp}} {{cr.wb}} ; BGE.S {{yp}} {{cr.ylast}} done ;;
    SET {{wq}} {{wp}} ; ADD {{t}} {{wp}} CR1 ; LD.MULT R1 {{t}} {{cr.wb}} ;;
row_{{n}}:
{%- if r %}
    ADD {{t}} {{yp}} CR1 ; LD.MULT.CYCLIC {{t}} {{R}} {{zero}} ;
    MULT.RC.VE {{zero}} {{bi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{xp}} {{mp}} ; SUB {{wi}} {{zero}} CR1 ; SET {{ck}} CR0 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;;
{%- else %}
    SET {{xp}} {{mp}} ; SUB {{wi}} {{zero}} CR1 ; SET {{ck}} CR0 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{bi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
{%- endif %}
full_{{n}}:
    ADD {{xp}} {{xp}} {{cr.nb}} ; INC {{wi}} 1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{wi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ; BLT.S {{wi}} CR14.H full_{{n}} ;;
    INC {{ck}} 1 ; INC {{wq}} 2 ; SUB {{wi}} {{zero}} CR1 ; LD.MULT R0 {{wq}} {{cr.wb}} ; BEQ {{ck}} CR13.H z_{{n}} ;;
    ADD {{t}} {{wq}} CR1 ; LD.MULT R1 {{t}} {{cr.wb}} ; BLT.S {{ck}} CR13.L full_{{n}} ;;
last_{{n}}:
    ADD {{xp}} {{xp}} {{cr.nb}} ; INC {{wi}} 1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{wi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ; BLT.S {{wi}} {{cr.lb}} last_{{n}} ;;
z_{{n}}:
    INC {{wi}} 1 ; INC {{mp}} 1 ; INC {{yp}} 1 ; LD.MULT.CYCLIC {{mp}} {{cr.m}} {{zero}} ;
    MULT.RC.VE {{zero}} {{wi}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ; {{ store(a) }} ;
    BLT.S {{mp}} {{cr.nbm1}} rs_{{n}} ;;
    SET {{mp}} CR0 ; ADD {{wp}} {{wp}} CR14.L ; LD.MULT R0 {{wp}} {{cr.wb}} ; BGE.S {{yp}} {{cr.ylast}} done ;;
    SET {{wq}} {{wp}} ; ADD {{t}} {{wp}} CR1 ; LD.MULT R1 {{t}} {{cr.wb}} ; B row_{{n}} ;;
rs_{{n}}:
    SET {{wq}} {{wp}} ; LD.MULT R0 {{wp}} {{cr.wb}} ;;
    ADD {{t}} {{wp}} CR1 ; LD.MULT R1 {{t}} {{cr.wb}} ; B row_{{n}} ;;
{%- endmacro %}
    SET {{zero}} CR0 ; SET {{mp}} CR0 ; SET {{bi}} {{cr.bidx}} ;;
    SUB {{wp}} {{zero}} CR1 ; SUB {{yp}} {{zero}} CR1 ; SET {{d}} CR0 ;
    LD.MULT.CYCLIC {{mp}} {{cr.m}} {{zero}} ;;
{%- for n in range(16) %}
    INC {{d}} 1 ;{% if n == 0 %} SUB {{wp}} {{wp}} CR1 ;{% endif %} BEQ {{MODE}} {{d}} {{ "o_" if n < 8 else "pre_" }}{{n}} ;;
{%- endfor %}
{%- for r in range(2) %}
{%- for a in range(4) %}
{{ body(a, r) }}
{%- endfor %}
{%- endfor %}
{%- for r in range(2) %}
{%- for a in range(4) %}
{{ bigbody(a, r) }}
{%- endfor %}
{%- endfor %}
done:
    HALT ;;
