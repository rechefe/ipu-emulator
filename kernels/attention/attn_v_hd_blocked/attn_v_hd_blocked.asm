{#- ==========================================================================
    attn_v_hd_blocked.asm -- token-major attention output, O[i, D h + c] = rv[h, i] * SUM_keys e[h, i, keys] * V^T[(D g + c), keys], one O tile's heads staged at a time, FP32

    attn_v_hd's operation, layouts and pass 1 (its header has them), for heads
    that fill whole O tiles: D 8 .. 128 a power of two, or 256 (two virtual
    heads of 128). attn_v_hd stages every (head, query) before it re-packs the
    first token row, so a query's staging rows lie lq apart over all the heads
    and all of them must stay in the banks: 12 heads by 1024 queries are 13 of
    the 16.

    LOOP NEST: O tile j (m = 128 / w virtual heads, w = min(D, 128)) > pass 1
    over its heads (lane dot products to st rows 1 + s lq + i, s the head of
    the tile) > pass 2 over the queries (the m staging rows, each times its
    head's rv[h, i], into O row i to + j). st holds one tile's heads, m lq + 1
    rows, for every tile.

    Pass 2, per query 2 m + 1 words: R_CYCLIC slot 0 holds zeros (st row 0)
    and a staging row sits in slot 128, so the read at 128 - w s puts head s's
    lanes in place with zeros below (the lanes past w are zero). rv row and
    staging row load in two words, the MULT runs over the next head's rv load:
    2 words a head, where attn_v_hd takes 3.
    CYCLES: cycles.py, pinned by the kernel's test.

    ABI: e CR2, v CR3, o CR4, st CR5, rv CR6, CR7 = (T - 1 | lq), CR8 = (w - 1
    | w - 4), CR9 = (T | w T), CR10 = (2 T | group), CR11 = (1 - w T | 1 - (w -
    1) T), CR12 = 2 np T, CR13 = heads 2 np T, CR14 = (nbh | O tiles), CR15 =
    (ds(128) | 127). The QF operand is CR0.L (FP32 ignores it).
========================================================================== -#}
{%- set two = head_dim == 256 %}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set C127 = "CR15.H" %}
{%- set TM1 = cr.h_t ~ ".L" %}
{%- set LQ = cr.h_t ~ ".H" %}
{%- set WM1 = cr.h_w ~ ".L" %}
{%- set WM4 = cr.h_w ~ ".H" %}
{%- set T = cr.h_v ~ ".L" %}
{%- set WT = cr.h_v ~ ".H" %}
{%- set T2 = cr.h_e ~ ".L" %}
{%- set GRP = cr.h_e ~ ".H" %}
{%- set sl = cr.h_step ~ ".L" %}
{%- set skt = cr.h_step ~ ".H" %}
{%- set NBH = cr.h_o ~ ".L" %}
{%- set TO = cr.h_o ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set KS = "LR1" %}       {#- 128 -#}
{%- set vp = "LR2" %}       {#- V^T row -#}
{%- set hb = "LR3" %}       {#- the head's first e row -#}
{%- set pos = "LR4" %}      {#- head of its KV group -#}
{%- set vpar = "LR5" %}     {#- 1: the second half of a 256 head is next -#}
{%- set tj = "LR6" %}       {#- O tile -#}
{%- set rvb = "LR7" %}      {#- rv row of the tile's first head -#}
{%- set lim = "LR8" %}      {#- 128 - w a staged head; pass 2: + 2 w, the last head's R_CYCLIC index + w -#}
{%- set ti = "LR9" %}       {#- query -#}
{%- set sp = "LR10" %}      {#- staging row -#}
{%- set ln = "LR11" %}
{%- set pk = "LR12" %}
{%- set pp = "LR13" %}
{%- set ost = "LR14" %}
{%- set kt = "LR15" %}
{#- pass 2 names #}
{%- set rca = "LR11" %}     {#- 128 - w s; one more before its MULT word -#}
{%- set rvp = "LR12" %}     {#- rv row -#}
{%- set rvl = "LR13" %}     {#- its lane -#}
{%- set ob = "LR14" %}      {#- O row -#}

{#- One tile of a unit: the e row into R0 (bubble), w MACs; the last word
    steps V^T by `step` and (last tile) stores the staging row. -#}
{%- macro tile(name, step, last, xb) %}
{{ name }}:
    INC {{ pk }} 2 ; {{ xb }}
    LD.MULT R0 {{ pk }} {{ cr.e }} ;;
    SUB {{ ln }} {{ ln }} {{ WM1 }} ; ADD {{ vp }} {{ vp }} {{ T }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ T }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
{{ name }}_c:
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ T }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ T }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;
    BLT.S {{ ln }} {{ WM4 }} {{ name }}_c ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ T }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ step }} ;{{ (" INC " ~ sp ~ " 1 ;") if last else "" }}
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }}
{%- if last %} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ sp }}{% endif %} {{ ("; " ~ "BLT.S " ~ kt ~ " " ~ TM1 ~ " " ~ name) if not last else "" }} ;;
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ KS }} CR0 ; SET {{ vp }} CR0 ;;
    INC {{ KS }} 128 ; SET {{ hb }} CR0 ; SET {{ pos }} CR0 ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;;
{#- st row 0: the zero row -#}
    SET {{ vpar }} CR0 ; SET {{ tj }} CR0 ; SET {{ rvb }} CR0 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ ZERO }} ;;
    SET {{ lim }} {{ KS }} ; SET {{ sp }} CR0 ;;

# -- pass 1, a virtual head's queries
head:
    ADD {{ pp }} {{ hb }} CR1 ; SET {{ ti }} CR0 ; SET {{ ost }} {{ T2 }} ;;
    SUB {{ pp }} {{ pp }} {{ T2 }} ; DEC {{ ost }} 1 ; SUB {{ lim }} {{ lim }} {{ WM1 }} ;;
token:
    ADD {{ pp }} {{ pp }} {{ ost }} ; SUB {{ ost }} {{ ZERO }} {{ ost }} ; SET {{ kt }} CR0 ;;
    SUB {{ pk }} {{ pp }} CR1 ; ADD {{ ln }} {{ ZERO }} {{ WM1 }} ; ADD {{ ost }} {{ ost }} {{ T2 }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    DEC {{ pk }} 1 ;
    BZ {{ TM1 }} tile_l ;;
{{ tile("tile_n", skt, false, "INC " ~ kt ~ " 1 ;") }}
{{ tile("tile_l", sl, true, "INC " ~ ti ~ " 1 ;") }}
    BLT.S {{ ti }} {{ LQ }} token ;;
# the next virtual head's V^T and e rows (the second half of a 256 head: V^T + 128 T)
{%- if two %}
    DEC {{ lim }} 1 ;
    BNZ {{ vpar }} second ;;
    ADD {{ vp }} {{ vp }} {{ WT }} ; SET {{ vpar }} CR1 ;
    B staged ;;
second:
    SUB {{ vp }} {{ vp }} {{ WT }} ; SET {{ vpar }} CR0 ; ADD {{ hb }} {{ hb }} {{ cr.hstride }} ;;
    INC {{ pos }} 1 ;;
    BLT.S {{ pos }} {{ GRP }} staged ;;
    ADD {{ vp }} {{ vp }} {{ WT }} ;;
{%- else %}
    DEC {{ lim }} 1 ; ADD {{ hb }} {{ hb }} {{ cr.hstride }} ; INC {{ pos }} 1 ;;
    BLT.S {{ pos }} {{ GRP }} staged ;;
{%- endif %}
    ADD {{ vp }} {{ vp }} {{ WT }} ; SET {{ pos }} CR0 ;;
{#- the tile is staged when its lanes are (lim 0) or the heads are out -#}
staged:
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    BZ {{ lim }} pack ;;
    BLT.S {{ hb }} {{ cr.hend }} head ;;

# -- pass 2, the tile's O rows
pack:
    SET {{ ti }} CR0 ; SUB {{ rvl }} {{ ZERO }} CR1 ; ADD {{ lim }} {{ lim }} {{ WM1 }} ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.st }} {{ ZERO }} ;;
    ADD {{ lim }} {{ lim }} {{ WM1 }} ; SUB {{ ob }} {{ tj }} {{ TO }} ; INC {{ tj }} 1 ;;
    INC {{ lim }} 2 ;;
query:
    SET {{ rvp }} {{ rvb }} ; INC {{ ti }} 1 ; INC.MODP2 {{ rvl }} CR1 7 ;
    LD.MULT R0 {{ rvp }} {{ cr.rv }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BNE {{ rvl }} {{ C127 }} first ;;
    INC {{ rvb }} 1 ; INC {{ rvp }} 1 ;
    LD.MULT R0 {{ rvp }} {{ cr.rv }} ;;
first:
    SET {{ sp }} {{ ti }} ; ADD {{ rca }} {{ KS }} CR1 ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ KS }} ;
    BLT.S {{ KS }} {{ lim }} last ;;
place:
    ADD {{ rvp }} {{ rvp }} {{ NBH }} ; DEC {{ rca }} 1 ;
    LD.MULT R0 {{ rvp }} {{ cr.rv }} ;
    MULT.RC.VE {{ rca }} {{ rvl }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ sp }} {{ sp }} {{ LQ }} ; SUB {{ rca }} {{ rca }} {{ WM1 }} ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ KS }} ;
    BLT.S {{ lim }} {{ rca }} place ;;
last:
    ADD {{ ob }} {{ ob }} {{ TO }} ; DEC {{ rca }} 1 ;
    MULT.RC.VE {{ rca }} {{ rvl }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;
    BLT.S {{ ti }} {{ LQ }} query ;;
{#- the last rv row read is the tile's last: the next tile's follows (or, after
    the first half of a 256 head, the same head's) -#}
    ADD {{ rvb }} {{ rvp }} CR1 ; SET {{ lim }} {{ KS }} ; SET {{ sp }} CR0 ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
{%- if two %}
    BZ {{ vpar }} more ;;
    SUB {{ rvb }} {{ rvb }} {{ NBH }} ;;
more:
{%- endif %}
    BLT.S {{ hb }} {{ cr.hend }} head ;;
    HALT ;;
