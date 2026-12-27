{#- ==========================================================================
    regroup_rows.asm -- several short vectors a row <-> one vector a row, FP32

    LAYOUT: vector n (W = width lanes) is slot n % G of the full row n // G, at
      lane (n % G) W; or row n alone, 0 past W. The last full row may hold
      fewer (its own copy of the loop).
    SPLIT (join = false): a word a vector: the full row's window at its lane,
      times 1.0, stored with ds(W) (0 past W); a word a row loads the next.
    JOIN: a vector's row times its slot's window (R1: ones in the slot's lanes),
      read from W lanes further back, summed into R_ACC: two words a vector
      (two loads), one a row to load slot 0's window and one to store. The
      lanes further back than the row are R_CYCLIC's last 128, zeroed first.
    CYCLES, pinned by test_regroup_rows.py: split 2 + count + full;
      join 2 + 2 (count + full).
    ABI: CR2 x  CR3 y  CR4 window  CR5 = W | (G - 2) W (split), G (join)
      CR6 = full - 2 | the last row's (G' - 2) W (split), G' (join)
      CR7 ds(W) | 384  CR15 ds(128) | QF. join loads one row past x (never used).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, mask shift -#}
{%- set p = "LR1" %}      {#- the x row loaded -#}
{%- set q = "LR2" %}      {#- the y row stored -#}
{%- set at = "LR3" %}     {#- the window's first lane in R_CYCLIC -#}
{%- set s = "LR4" %}      {#- 1 + the slot (join) -#}
{%- if not join %}
    SET {{Z}} CR0 ; SET {{p}} CR0 ; LD.MULT.CYCLIC {{p}} {{cr.x_full}} {{Z}} ;;
    SUB {{q}} {{Z}} CR1 ; SUB {{at}} {{Z}} {{cr.split_step}}.L ; BLT.S {{cr.split_tail}}.L CR0 tail ;;
{%- macro row(name, bound) %}
{{name}}:
    INC {{q}} 1 ; ADD {{at}} {{at}} {{cr.split_step}}.L ;
    MULT.RC.VE {{at}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{cr.ds_w}}.L {{cr.y_rows}} {{q}} ; BLT.S {{at}} {{bound}} {{name}} ;;
{%- endmacro %}
{{- row("whole", cr.split_step ~ ".H") }}
    INC {{p}} 1 ; SUB {{at}} {{Z}} {{cr.split_step}}.L ; LD.MULT.CYCLIC {{p}} {{cr.x_full}} {{Z}} ;
    BLT.S {{p}} {{cr.split_tail}}.L whole ;;
{{- row("tail", cr.split_tail ~ ".H") }}
{%- else %}
    SET {{Z}} CR0 ; SET {{p}} CR0 ; SET {{q}} CR0 ; LD.MULT.CYCLIC {{p}} {{cr.x_rows}} {{Z}} ;;
    ADD {{at}} {{Z}} {{cr.ds_w}}.H ; LD.MULT.CYCLIC {{Z}} {{cr.window}} {{at}} ; BLT.S {{cr.join_tail}}.L CR0 tail ;;
{%- macro row(name, bound, next) %}
{{name}}:
    SET {{s}} CR1 ; SET {{at}} CR0 ; LD.MULT R1 {{s}} {{cr.window}} ;;
    INC {{p}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.x_rows}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ; BEQ {{bound}} CR1 {{name}}_store ;;
{{name}}_slot:
    INC {{s}} 1 ; SUB {{at}} {{at}} {{cr.join_step}}.L ; LD.MULT R1 {{s}} {{cr.window}} ;;
    INC {{p}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.x_rows}} {{Z}} ;
    MULT.RC.VV {{at}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ; BLT.S {{s}} {{bound}} {{name}}_slot ;;
{{name}}_store:
{%- endmacro %}
{{- row("whole", cr.join_step ~ ".H") }}
    ACTIVATE.EXACT identity {{DS}} {{cr.y_full}} {{q}} ;;
    INC {{q}} 1 ; BLT.S {{q}} {{cr.join_tail}}.L whole ;;
{{- row("tail", cr.join_tail ~ ".H") }}
    ACTIVATE.EXACT identity {{DS}} {{cr.y_full}} {{q}} ;;
{%- endif %}
    HALT ;;
