{#- ==========================================================================
    conv1d_tm_blocked.asm -- time-major Conv1d, y[t, o] = b[o] + SUM_{i, kk} w[o, i, kk] * x[t*stride + kk - pad, i], each weight row fetched once, FP32

    conv1d_tm's operation, layouts and MAC word (its header has them) in
    another loop order. conv1d_tm walks every weight row for one output step,
    then again for the next: weights past the banks stream from DRAM once a
    step (DP3's 2048 -> 2048, k 5, T 4: 163,840 rows 4 times, slower than its
    arithmetic).

    LOOP NEST: output tile ot > tap kk > stretch (at most 16 x tiles, so 2048
    weight rows; a tap of cin > 2048 is two) > output step t > x tile > MAC
    word. A stretch is walked once an output step in 3 banks, then left: W is
    fetched once. The sums of one output tile wait in ps, a row a step (1
    bank); they start as the bias and are copied to y after the last tap.

    EDGE TAPS: tap kk of step t reads x row t*stride + kk - pad, so the steps
    it has in range are one run t_lo .. t_hi (none: the tap is skipped). From a
    tap to the next, its first step's x row and its last's go up by one: past
    stride (t_lo > 0), t_lo steps down; past t_in - 1, t_hi does.

    A STEP of a stretch (nb MAC words over cb x tiles), nb + cb + 1 words:
      W1  ps row to R1; W2  x tile 0 to R0, R_ACC = R1
      full / rel / last  the MAC words, a word an x tile reload
      LM  the last MAC word: stores R_ACC to ps, loads the stretch's first
          weight row for the next step
    LOAD is busy in every word, at one word a (step, tap) over conv1d_tm.
    CYCLES: cycles.py, pinned by the kernel's test.

    ABI: CR2 x, CR3 w, CR4 b, CR5 y, CR6 ps, CR7 (.L the last stretch's x
    tiles - 1, .H its last tile's lanes - 3), CR8 (x row steps to the next
    output step, .L from a full stretch, .H from the last), CR9 (.L cin, .H
    ct_in), CR10 (.L k - 1, .H stride ct_in), CR11 (.L (t_in - 1) ct_in, .H
    t_out - 1), CR12 (.L tap 0's t_lo, .H its x row), CR13 (.L tap 0's last
    x row, .H ct_out), CR14.L 15, CR15 (.L DS, .H two stretches a tap). The
    QF operand is CR0.L (FP32 ignores it).

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set TWO = "CR15.H" %}
{%- set CTL = cr.h_tiles ~ ".L" %}
{%- set LBL = cr.h_tiles ~ ".H" %}
{%- set CIN = cr.h_in ~ ".L" %}
{%- set CTIN = cr.h_in ~ ".H" %}
{%- set KM1 = cr.h_tap ~ ".L" %}
{%- set SCT = cr.h_tap ~ ".H" %}
{%- set XLAST = cr.h_time ~ ".L" %}
{%- set TOM1 = cr.h_time ~ ".H" %}
{%- set CTOUT = cr.h_hi ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, R0 in Ra -#}
{%- set lane = "LR1" %}    {#- element of the x tile; the copy: y row -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set tc = "LR4" %}      {#- x tiles begun -#}
{%- set c128 = "LR5" %}    {#- 128: R1 in Ra -#}
{%- set ws = "LR6" %}      {#- the stretch's first weight row -#}
{%- set t = "LR7" %}       {#- output step = ps row -#}
{%- set hi = "LR8" %}      {#- the tap's last output step -#}
{%- set lo = "LR9" %}      {#- its first -#}
{%- set xlo = "LR10" %}    {#- the x row of step lo -#}
{%- set xhi = "LR11" %}    {#- the x row of step hi -#}
{%- set kk = "LR12" %}     {#- tap -#}
{%- set bo = "LR13" %}     {#- output tile = bias row -#}
{%- set c126 = "LR14" %}
{%- set c125 = "LR15" %}

{#- one stretch over the tap's output steps #}
{%- macro run(name, tiles, bound, dx, branch) %}
w1_{{name}}:
    INC {{t}} 1 ; SUB {{lane}} {{zero}} CR1 ; SET {{wp}} {{ws}} ;
    LD.MULT R1 {{t}} {{cr.ps}} ;;
    SET {{tc}} CR1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST {{ "; BEQ " ~ tiles ~ " CR0 last_" ~ name if branch else "" }} ;;
full_{{name}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{c126}} full_{{name}} ;;
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{tc}} {{tiles}} full_{{name}} ;;
last_{{name}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{lane}} {{bound}} last_{{name}} ;;
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{dx}} ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;
    MULT.RC.VE {{zero}} {{lane}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.ps}} {{t}} ;
    BLT.S {{t}} {{hi}} w1_{{name}} ;;
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SET {{ws}} CR0 ;;
    SET {{c125}} {{c126}} ; SET {{bo}} CR0 ;;
    DEC {{c125}} 1 ;;
tile:
    SUB {{t}} {{zero}} CR1 ; SET {{kk}} CR0 ; SET {{hi}} {{TOM1}} ;
    LD.MULT R1 {{bo}} {{cr.b}} ;;
    SET {{lo}} {{cr.h_lo}}.L ; SET {{xlo}} {{cr.h_lo}}.H ; SET {{xhi}} {{cr.h_hi}}.L ;;
fill:
    INC {{t}} 1 ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.ps}} {{t}} ;
    BLT.S {{t}} {{TOM1}} fill ;;
tap:
    SUB {{t}} {{lo}} CR1 ; SET {{xp}} {{xlo}} ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;
    BLT.S {{hi}} {{lo}} skip ;;
    BEQ {{TWO}} CR0 w1_end ;;
{{ run("part", cr.h_15 ~ ".L", c125, cr.h_step ~ ".L", false) }}
    ADD {{ws}} {{wp}} CR1 ; SET {{xp}} {{xlo}} ; SUB {{t}} {{lo}} CR1 ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;;
    INC {{xp}} 16 ;;
{{ run("end", CTL, LBL, cr.h_step ~ ".H", true) }}
    ADD {{ws}} {{wp}} CR1 ;
    B next_tap ;;
skip:
    ADD {{ws}} {{ws}} {{CIN}} ;;
next_tap:
    INC {{kk}} 1 ; ADD {{xlo}} {{xlo}} {{CTIN}} ; ADD {{xhi}} {{xhi}} {{CTIN}} ;
    BGE.S {{kk}} {{KM1}} copy ;;
    BLT.S {{xlo}} {{SCT}} last_step ;;
    BEQ {{lo}} CR0 last_step ;;
    DEC {{lo}} 1 ; SUB {{xlo}} {{xlo}} {{SCT}} ;;
last_step:
    BLE.S {{xhi}} {{XLAST}} tap ;;
    DEC {{hi}} 1 ; SUB {{xhi}} {{xhi}} {{SCT}} ;
    B tap ;;
{#- the output tile's rows, ps -> y #}
copy:
    SET {{t}} CR0 ; SUB {{lane}} {{bo}} {{CTOUT}} ; INC {{bo}} 1 ;
    LD.MULT R1 {{t}} {{cr.ps}} ;;
copy_row:
    INC {{t}} 1 ; ADD {{lane}} {{lane}} {{CTOUT}} ;
    LD.MULT R1 {{t}} {{cr.ps}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{lane}} ;
    BLT.S {{t}} {{TOM1}} copy_row ;;
    BLT.S {{bo}} {{CTOUT}} tile ;;
    HALT ;;
