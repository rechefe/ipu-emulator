{#- ==========================================================================
    conv_transpose1d_tm_blocked.asm -- time-major ConvTranspose1d(k 4, stride 2, pad 1), y[2m] = b + W1 x[m] + W3 x[m-1], y[2m+1] = b + W2 x[m] + W0 x[m+1], each weight row fetched once, FP32

    conv_transpose1d_tm's operation, layouts and MAC word (its header has them)
    in conv1d_tm_blocked's loop order: parity p > output tile ot > tap > output
    step m > x tile > MAC word. A tap's cin <= 2048 weight rows stay in 3 banks
    for its steps, then are left; the sums of one (p, ot) wait in ps, a row a
    step: the bias first, a tap's terms added a step at a time, copied to y
    after the second tap.

    TAPS (p, x step, steps): (0, m - 1, 1 ..), (0, m, all), (1, m, all), (1,
    m + 1, .. t_in - 2): one copy of the run each. A step takes cin + ct_in + 1
    words, one more than conv_transpose1d_tm's a tap.
    CYCLES: cycles.py, pinned by the kernel's test.

    ABI: CR2 x, CR3 w, CR4 b, CR5 y, CR6 ps, CR7 (.L ct_in - 1, .H the last x
    tile's lanes - 3), CR8 (.L cin - 1, .H ct_in), CR9 (.L t_in - 1, .H t_in -
    2), CR10 (.L ct_out, .H 2 ct_out), CR15 (.L DS, .H 126). The QF operand is
    CR0.L (FP32 ignores it).

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set C126 = "CR15.H" %}
{%- set CTL = cr.h_tiles ~ ".L" %}
{%- set LBL = cr.h_tiles ~ ".H" %}
{%- set CM1 = cr.h_in ~ ".L" %}
{%- set CTIN = cr.h_in ~ ".H" %}
{%- set TM1 = cr.h_time ~ ".L" %}
{%- set TM2 = cr.h_time ~ ".H" %}
{%- set CTOUT = cr.h_out ~ ".L" %}
{%- set YSTEP = cr.h_out ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, R0 in Ra -#}
{%- set lane = "LR1" %}    {#- element of the x tile; the copy: y row -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set tc = "LR4" %}      {#- x tiles begun -#}
{%- set c128 = "LR5" %}    {#- 128: R1 in Ra -#}
{%- set ws = "LR6" %}      {#- the tap's first weight row -#}
{%- set t = "LR7" %}       {#- output step = ps row -#}
{%- set bo = "LR8" %}      {#- output tile = bias row -#}

{#- one tap over its output steps t + 1 .. hi, x from row xp #}
{%- macro run(name, hi) %}
w1_{{name}}:
    INC {{t}} 1 ; SUB {{lane}} {{zero}} CR1 ; SET {{wp}} {{ws}} ;
    LD.MULT R1 {{t}} {{cr.ps}} ;;
    SET {{tc}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{CTL}} CR0 last_{{name}} ;;
full_{{name}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{C126}} full_{{name}} ;;
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{tc}} {{CTL}} full_{{name}} ;;
last_{{name}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{LBL}} last_{{name}} ;;
    INC {{lane}} 1 ; INC {{xp}} 1 ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.ps}} {{t}} ;
    BLT.S {{t}} {{hi}} w1_{{name}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{ws}} CR0 ;;
    INC {{c128}} 128 ; SET {{bo}} CR0 ;;
{%- for p in (0, 1) %}
tile_{{p}}:
    SUB {{t}} {{zero}} CR1 ; SUB {{wp}} {{ws}} CR1 ;
    LD.MULT R1 {{bo}} {{cr.b}} ;;
fill_{{p}}:
    INC {{t}} 1 ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.ps}} {{t}} ;
    BLT.S {{t}} {{TM1}} fill_{{p}} ;;
{%- for kk in (0, 1) %}
{%- set clipped = p == kk %}    {#- m - 1 or m + 1: no step at t_in = 1 #}
    ADD {{ws}} {{wp}} CR1 ; SET {{xp}} {{ CTIN if p and kk else "CR0" }} ;
    {{ "SET " ~ t ~ " CR0" if p + kk == 0 else "SUB " ~ t ~ " " ~ zero ~ " CR1" }} ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}}
{%- if clipped %} ;
    BEQ {{TM1}} CR0 none_{{p}} {%- endif %} ;;
{{ run(p ~ "_" ~ kk, TM2 if p and kk else TM1) }}
{%- if clipped %}
    B some_{{p}} ;;
none_{{p}}:
    ADD {{wp}} {{ws}} {{CM1}} ;;
some_{{p}}:
{%- endif %}
{%- endfor %}
{#- the sums, ps -> y rows (2 m + p) ct_out + ot #}
    SET {{t}} CR0 ; SUB {{lane}} {{bo}} {{ CTOUT if p else YSTEP }} ; INC {{bo}} 1 ;
    LD.MULT R1 {{t}} {{cr.ps}} ;;
copy_{{p}}:
    INC {{t}} 1 ; ADD {{lane}} {{lane}} {{YSTEP}} ;
    LD.MULT R1 {{t}} {{cr.ps}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{lane}} ;
    BLT.S {{t}} {{TM1}} copy_{{p}} ;;
    ADD {{ws}} {{wp}} CR1 ; BLT.S {{bo}} {{CTOUT}} tile_{{p}} ;;
    {{ "HALT" if p else "SET " ~ bo ~ " CR0" }} ;;
{%- endfor %}
