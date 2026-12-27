{#- ==========================================================================
    permute_rows.asm -- y = rows of x that four nested loops step through, FP32

    LAYOUT: any; the rows are copied whole. y is written in order: for i0, i1,
      i2, i3 (i3 fastest) the RW rows of x from START + i0 S0 + i1 S1 + i2 S2 +
      i3 S3.
    LOOP: a block's first word loads its first row; then one word a row: the
      row loaded a word earlier times 1.0, stored in the same word (ACTIVATE
      reads R_ACC forwarded), the next row loaded. The block's last row is its
      own word: it loads nothing, so x is never read past its rows, and steps
      to the next block. Each outer loop is one word: its step, less what the
      loop inside it walked.
    START: x is walked from its first row (a table starts at its buffer's first
      bank): the START rows before the first block are loaded and not used.
    CYCLES: 4 + START + N0 (1 + N1 (1 + N2 (1 + N3 (RW + 1)))) (set-up 3, HALT),
      pinned by test_permute_rows.py.
    ABI: CR2 x  CR3 y  CR4 = RW - 1 (.L) | N3 - 1 (.H)  CR5 = N2 - 1 | N1 - 1
      CR6 = N0 - 1 | S3 - RW + 1  CR7 = S2 - N3 S3 | S1 - N2 S2 (mod 2^16)
      CR8 = S0 - N1 S1 | START  CR15 ds(128) | QF.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, mask shift -#}
{%- set p = "LR1" %}      {#- the row of x loaded last (or next) -#}
{%- set q = "LR2" %}      {#- the y row stored -#}
{%- set i = "LR3" %}      {#- rows done in the block -#}
{%- set i3 = "LR4" %}     {#- the loops' counters, the innermost first -#}
{%- set i2 = "LR5" %}
{%- set i1 = "LR6" %}
{%- set i0 = "LR7" %}
{%- macro copy() -%}
MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{q}}
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{p}} CR0 ; SET {{i3}} CR0 ;;
    SUB {{q}} {{Z}} CR1 ; SET {{i2}} CR0 ; SET {{i1}} CR0 ;;
    SET {{i0}} CR0 ; SET {{i}} CR1 ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ; BEQ {{cr.back0}}.H CR0 block ;;
skip:
    INC {{p}} 1 ; INC {{i}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ; BLT.S {{i}} {{cr.back0}}.H skip ;;
block:
    SET {{i}} CR1 ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ; BEQ {{cr.last}}.L CR0 last_row ;;
row:
    INC {{q}} 1 ; ADD {{p}} {{p}} CR1 ; INC {{i}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    {{ copy() }} ;
    BLT.S {{i}} {{cr.last}}.L row ;;
last_row:
    INC {{q}} 1 ; ADD {{p}} {{p}} {{cr.top}}.H ; INC {{i3}} 1 ;
    {{ copy() }} ;
    BLT.S {{i3}} {{cr.last}}.H block ;;
{%- for inner, own, step, count in (
    (i3, i2, cr.back ~ ".L", cr.outer ~ ".L"), (i2, i1, cr.back ~ ".H", cr.outer ~ ".H"),
    (i1, i0, cr.back0 ~ ".L", cr.top ~ ".L")) %}
    ADD {{p}} {{p}} {{step}} ; SET {{inner}} CR0 ; INC {{own}} 1 ; BLT.S {{own}} {{count}} block ;;
{%- endfor %}
    HALT ;;
