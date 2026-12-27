{#- ==========================================================================
    concat_groups.asm -- y = groups x (rows_a rows of a, rows_b rows of b), FP32

    LAYOUT: any; the rows are copied whole. a row g * RA + i -> y row
      g (RA + RB) + i; b row g * RB + i -> y row g (RA + RB) + RA + i.
    LOOP: one word a row: the row loaded a word earlier times 1.0, stored in
      the same word (ACTIVATE reads R_ACC forwarded), the next row loaded. The
      last row of a block is its own word: it loads the other table's next
      row. One word a block sets its counter (and skips the body of a block of
      one row).
    CYCLES: 3 + groups (RA + RB + 2) (set-up 2, HALT), pinned by
      test_concat_groups.py.
    ABI: CR2 a  CR3 b  CR4 y  CR5 groups - 1  CR6 = RA - 1 (.L) | RB - 1 (.H)
      CR15 ds(128) | QF. The last group loads row groups * RA of a (one past).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, mask shift -#}
{%- set pa = "LR1" %}     {#- the row of a loaded last -#}
{%- set pb = "LR2" %}     {#- the row of b loaded last (or next) -#}
{%- set q = "LR3" %}      {#- the y row stored -#}
{%- set i = "LR4" %}      {#- rows done in the block -#}
{%- set g = "LR5" %}      {#- groups done -#}
{%- macro copy() -%}
MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{q}}
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{pa}} CR0 ; SET {{pb}} CR0 ; LD.MULT.CYCLIC {{Z}} {{cr.a}} {{Z}} ;;
    SUB {{q}} {{Z}} CR1 ; SET {{g}} CR0 ;;
{%- for own, base, other, next, count, name in (
    (pa, cr.a, pb, cr.b, cr.last ~ ".L", "a"), (pb, cr.b, pa, cr.a, cr.last ~ ".H", "b")) %}
{{name}}_block:
    SET {{i}} CR1 ; BEQ {{count}} CR0 {{name}}_last ;;
{{name}}_row:
    INC {{q}} 1 ; ADD {{own}} {{own}} CR1 ; INC {{i}} 1 ;
    LD.MULT.CYCLIC {{own}} {{base}} {{Z}} ;
    {{ copy() }} ;
    BLT.S {{i}} {{count}} {{name}}_row ;;
{{name}}_last:
    INC {{q}} 1 ; ADD {{own}} {{own}} CR1 ; {{ "INC " ~ g ~ " 1 ;" if name == "b" }}
    LD.MULT.CYCLIC {{other}} {{next}} {{Z}} ;
    {{ copy() }}{{ " ;\n    BLT.S " ~ g ~ " " ~ cr.gm1 ~ " a_block" if name == "b" }} ;;
{%- endfor %}
    HALT ;;
