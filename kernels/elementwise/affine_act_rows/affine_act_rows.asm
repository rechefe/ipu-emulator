{#- ==========================================================================
    affine_act_rows.asm -- out[b, t, f] = act(s[b, f] * x[b, t, f] + c[b, f]) on token-major rows, FP32

    LAYOUT: x, out ["batch * tokens", "features"], row (b tokens + t) T + j
      (T = ceil(features / 128) tiles), 0 past features; s, c ["batch",
      "features"], row b T + j. IN PLACE: bind out's CR to x's table (every x
      row is read before its out row is written, never again).
    ORDER: group, tile j, tokens inner, so s_j (R1) and c_j (R0) stay for a tile:
      shift:    W1  x_t * s_j   ACC.ADD.FIRST, load x_{t+1}
                W2  c_j * 1.0   ACC.ADD, store act
      no shift: W   x_t * s_j   ACC.ADD.FIRST, store act, load x_{t+1}
    THE LAST TILE is a copy of the loop whose store has the tail's DS: the lanes
      past features are written 0, where act(0) is not (sigmoid, softplus, exp2).
    SLOT FLOOR: no vector add, so 2 MULTs a row with a shift, 1 without: met.
      CYCLES = 2 + B (2 + T (1 + w tokens)), w = 2 with a shift, else 1 (setup
      and HALT; a group's first and last word; s_j's load a tile), pinned by
      test_affine_act_rows.py.
    ABI: CR2 x  CR3 s  CR4 c  CR5 out  CR6 T  CR7 back = 1 - (tokens - 1) T
      CR8 tokens - 1  CR9 T - 1  CR10 hop = (tokens - 1) T  CR11 B T
      CR12 ds(tail) (.L)  CR15 ds(128) | QF. A group's end reads the row after
      its last tile's back, then the next group's first: past x by one row.
========================================================================== -#}
{%- set FN = ["identity", "relu", "relu6", "sigmoid", "tanh", "gelu", "softplus", "elu", "exp2",
              "reciprocal", "rsqrt", "silu", "window", "mish", "gelu_tanh"][act] %}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, mask shift, R0 -#}
{%- set p = "LR1" %}      {#- the x row loaded next -#}
{%- set q = "LR2" %}      {#- the out row stored -#}
{%- set k = "LR3" %}      {#- the s / c row: b T + j -#}
{%- set lane = "LR4" %}   {#- tokens done in the tile -#}
{%- set j = "LR5" %}      {#- tiles begun in the group -#}

{%- macro store(ds, branch, load_c=false) %}
{%- if shift %} ;;
    {% if load_c %}LD.MULT R0 {{k}} {{cr.c}} ; {% endif %}MULT.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
{%- else %} ;
{%- endif %}
    ACTIVATE.EXACT {{FN}} {{ds}} {{cr.out}} {{q}}{{branch}} ;;
{%- endmacro %}

{%- macro tile(name, ds, next) %}
{{name}}:
    SET {{lane}} {{ "CR0" if shift else "CR1" }} ; INC {{j}} 1 ; LD.MULT R1 {{k}} {{cr.s}} ; BEQ {{cr.nm1}} CR0 {{name}}_last ;;
{{name}}_body:
    INC {{lane}} 1 ; SET {{q}} {{p}} ; ADD {{p}} {{p}} {{cr.tiles}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST
{{- store(ds, " ; BLT.S " ~ lane ~ " " ~ cr.nm1 ~ " " ~ name ~ "_body") }}
{{name}}_last:
    INC {{k}} 1 ; SET {{q}} {{p}} ; ADD {{p}} {{p}} {{cr.back}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST
{{- store(ds, next, load_c=true) }}
{%- endmacro %}

    SET {{Z}} CR0 ; SET {{p}} CR0 ; SET {{k}} CR0 ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;;
group:
    SET {{j}} CR0 ; {% if shift %}LD.MULT R0 {{k}} {{cr.c}} ; {% endif %}BEQ {{cr.tm1}} CR0 tail ;;
{{- tile("full", DS, " ; BLT.S " ~ j ~ " " ~ cr.tm1 ~ " full") }}
{{- tile("tail", cr.tail ~ ".L", "") }}
    ADD {{p}} {{p}} {{cr.hop}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ; BNE {{k}} {{cr.kend}} group ;;
    HALT ;;
