{#- ==========================================================================
    attn_v_hd.asm -- token-major attention output for an even head_dim D of 6 to 128, or 256: O[i, D h + c] = rv[h, i] * SUM_keys e[h, i, keys] * V^T[(D g + c), keys], lane dot products, FP32.

    The general-head_dim twin of attn_v_tm (the D = 64 query-pair kernel of
    SmolVLA), after attn_softmax_tm. MHA / GQA / MQA, one binary: every count
    is a CR, the two re-pack variants a run-time branch.

    Layout (rows of 128 lanes; T = ceil(lk / 128), np = ceil(lq / 2), w =
    min(D, 128) channels a block, ncb = D / w blocks a head):
    - e ["heads * np * T * 2", 128] attn_softmax_tm's numerators (pair-
      interleaved, query 2 p + m at ((h np + p) T + kt) 2 + m); rv ["heads *
      nbh", 128] its reciprocal sums (row h nbh + i // 128, lane i % 128).
    - v ["kv_heads * D", "lk"] CHANNEL-major V^T: row (D g + c) T + kt.
    - o ["lq", "heads * D"] TOKEN-major, heads contiguous at stride D (what
      o_proj reads): row i to + j, lanes past heads D 0.

    Virtual heads: a D = 256 head is two virtual heads of 128 channels (its
    O features are exactly two 128-wide heads); otherwise a virtual head is
    a head (w = D). Below, "head" means virtual head, hv of them.
    Pass 1 (lane dot products). Per (head, query) R_ACC lane c accumulates
    SUM_kt AGG(e row (h, i, kt) * V^T row (c, kt)): the e row in R0 (one
    bubble word a tile: every MAC word's LOAD slot streams V^T through
    R_CYCLIC slots 0 / 128), one MULT.RC.VV + AGG.SUM a channel, the c loop
    unrolled by 2; a word zeroes R_ACC first (lanes w..127 stay 0), the last
    MAC word stores the staging row st(v lq + i). (w + 1) T + 2 words a
    (head, query): one query at a time (two queries of D > 64 do not fit
    R_ACC, so V^T rows are not shared; the e load is that cost).
    Pass 2 (token-major re-pack with the softmax normalisation), per query,
    over the heads: head v's staging row covers features F = w v .. F + w -
    1 = lanes off .. of O row j = F // 128 (off = F - 128 j), maybe running
    into row j + 1. R_CYCLIC slots 0 / 256 hold zeros and the staging row
    sits in slot 128, so one shifted read (rc_idx = 128 - off) puts the
    head's lanes in place with zeros elsewhere: MULT.RC.VE * rv[h, i]
    (element i % 128 of R0 = rv row h nbh + i // 128), ACC.ADD. A head that
    reaches lane 128 stores the row and starts the next with the remainder
    (rc_idx 256 - off, ACC.ADD.FIRST). 3 words a head (rv load, staging
    load, shifted MULT), 2 more where an O row ends.

    Cycles (pinned by test_attn_v_hd.py) ~ hv lq ((w + 1) T + 3) + lq (3 hv
    + 2 to + 5) + small constants. Floor: w MACs per (head, query, tile).

    Key-tile ranges (kv_tiles): V^T may be laid out for Ts = kv_tiles >= T
    tiles (the whole sequence) while a call sums only its first T (lk keys):
    one call per query block of a structured mask (attn_scores_hd), the
    tiles past the block's last allowed key never touched. Ts - T is added
    to the step back at a unit's last tile; Ts = T is the dense layout (same
    words, same cycles).

    Batches (batch > 1, its own program: batch 1 pays nothing). e, rv and
    V^T number the heads through the batches (head b heads + h, KV head b
    kv_heads + g), so pass 1 runs over every batch's heads as over one's; O
    stacks the batches as token rows, row (b lq + i) to + j, as gemm_tm reads
    [B, L, C], so pass 2 runs a batch's heads (hv of them) for its lq
    queries, then steps the staging and rv rows to the next batch's: 2 words
    a batch.

    ABI: e CR2, v CR3, o CR4, st CR5, rv CR6, stlast = batch hv lq - 1 CR7 (hv
    = heads ncb virtual heads a batch), CR8 = (T - 1 | lq), CR9 = (w - 1 | w - 4),
    CR10 = (D Ts | Ts), CR11 = (2 T | group), CR12 = (w Ts | ncb), hstride =
    2 np T CR13, CR14 = (nbh | hv), CR15 = (ds(128) | Ts - T).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.L" %}
{%- set DTS = "CR15.H" %}
{%- set TM1 = cr.tl ~ ".L" %}
{%- set LQ = cr.tl ~ ".H" %}
{%- set WM1 = cr.wb ~ ".L" %}
{%- set WM4 = cr.wb ~ ".H" %}
{%- set DT = cr.dt ~ ".L" %}
{%- set TS = cr.dt ~ ".H" %}
{%- set T2 = cr.tg ~ ".L" %}
{%- set GRP = cr.tg ~ ".H" %}
{%- set WT = cr.wn ~ ".L" %}
{%- set NCB = cr.wn ~ ".H" %}
{%- set NBH = cr.nt ~ ".L" %}
{%- set TO = cr.nt ~ ".H" %}
{%- set HV = cr.nt ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set KS = "LR1" %}
{%- set ln = "LR2" %}
{%- set vp = "LR3" %}
{%- set pk = "LR4" %}
{%- set pp = "LR5" %}
{%- set ost = "LR6" %}
{%- set kt = "LR7" %}
{%- set ti = "LR8" %}
{%- set vpar = "LR9" %}
{%- set sl = "LR10" %}
{%- set sp = "LR12" %}
{%- set pos = "LR13" %}
{%- set hb = "LR14" %}
{%- set skt = "LR15" %}
{#- pass 2 names #}
{%- set C127 = "LR2" %}
{%- set ev = "LR3" %}
{%- set off = "LR4" %}
{%- set rca = "LR5" %}
{%- set rcb = "LR6" if batch == 1 else rca %}   {#- 256 - off, from rca = 128 - off -#}
{%- set tend = "LR6" %}                         {#- batch > 1: the batch's queries end (as ti: staging rows) -#}
{%- set rst = "LR7" %}
{%- set rtot = "LR9" %}
{%- set rvp = "LR10" %}
{%- set rvl = "LR11" %}
{%- set hc = "LR13" %}
{%- set ob = "LR14" %}
{%- set rvb = "LR15" %}

{#- One tile of a unit: the e row into R0 (bubble), w MACs; the last word
    steps V^T by `step` and (last tile) stores the staging row. -#}
{%- macro tile(name, step, last, xb) %}
{{ name }}:
    INC {{ pk }} 2 ; {{ xb }}
    LD.MULT R0 {{ pk }} {{ cr.e }} ;;
    SUB {{ ln }} {{ ln }} {{ WM1 }} ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
{{ name }}_c:
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;
    BLT.S {{ ln }} {{ WM4 }} {{ name }}_c ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }} ;;
    ADD {{ ln }} {{ ln }} CR1 ; ADD {{ vp }} {{ vp }} {{ step }} ;{{ (" INC " ~ sp ~ " 1 ;") if last else "" }}
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ln }} {{ DS }}
{%- if last %} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ sp }}{% endif %} {{ ("; " ~ "BLT.S " ~ kt ~ " " ~ TM1 ~ " " ~ name) if not last else "" }} ;;
{%- endmacro %}

# -- pass 1 over the virtual heads v (D = 256: two of 128 channels a head;
# else one): steps 1 - (w - 1) T to the next tile, 1 - w T back to the unit's
# first V^T row; the first V^T row; Ts - T more on the step back (V^T laid
# out for Ts tiles).
    SET {{ ZERO }} CR0 ; SET {{ KS }} CR0 ; SET {{ vp }} CR0 ;;
    INC {{ KS }} 128 ; SUB {{ sl }} {{ ZERO }} {{ WT }} ;;
    INC {{ sl }} 1 ;;
    ADD {{ skt }} {{ sl }} {{ TS }} ; SET {{ hb }} CR0 ; SUB {{ sp }} {{ ZERO }} CR1 ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;;
    SET {{ pos }} CR0 ; SET {{ vpar }} CR0 ; ADD {{ sl }} {{ sl }} {{ DTS }} ;;
head:
    ADD {{ pp }} {{ hb }} CR1 ; SET {{ ti }} CR0 ; SET {{ ost }} {{ T2 }} ;;
    SUB {{ pp }} {{ pp }} {{ T2 }} ; DEC {{ ost }} 1 ;;
token:
    ADD {{ pp }} {{ pp }} {{ ost }} ; SUB {{ ost }} {{ ZERO }} {{ ost }} ; SET {{ kt }} CR0 ;;
    SUB {{ pk }} {{ pp }} CR1 ; ADD {{ ln }} {{ ZERO }} {{ WM1 }} ; ADD {{ ost }} {{ ost }} {{ T2 }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    DEC {{ pk }} 1 ;
    BZ {{ TM1 }} tile_l ;;
{{ tile("tile_n", skt, false, "INC " ~ kt ~ " 1 ;") }}
{{ tile("tile_l", sl, true, "INC " ~ ti ~ " 1 ;") }}
    BLT.S {{ ti }} {{ LQ }} token ;;
# next virtual head: the second half of a 256 head (V^T + 128 T), else the
# next head (e base + hstride; back 128 T for 256; + D T at a KV group end).
    BEQ {{ NCB }} CR1 vh_next ;;
    BNZ {{ vpar }} vh_odd ;;
    ADD {{ vp }} {{ vp }} {{ WT }} ; SET {{ vpar }} CR1 ;
    B vh_load ;;
vh_odd:
    SUB {{ vp }} {{ vp }} {{ WT }} ; SET {{ vpar }} CR0 ;;
vh_next:
    ADD {{ hb }} {{ hb }} {{ cr.hstride }} ; INC {{ pos }} 1 ;;
    BLT.S {{ pos }} {{ GRP }} vh_load ;;
    ADD {{ vp }} {{ vp }} {{ DT }} ; SET {{ pos }} CR0 ;;
vh_load:
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    BLT.S {{ sp }} {{ cr.stlast }} head ;;

# -- pass 2: a zero row (st row stlast + 1) into R_CYCLIC slots 0 / 256: of
# R0[0], an e; slot 0 holds the row past V^T's last, maybe NaN.
    INC {{ sp }} 1 ; SET {{ rcb }} CR0 ;
    MULT.EE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ sp }} ;;
    INC {{ rcb }} 128 ; SET {{ C127 }} {{ KS }} ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ ZERO }} ;;
    INC {{ rcb }} 128 ; DEC {{ C127 }} 1 ; SET {{ ti }} CR0 ;;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ rcb }} ;
    SET {{ rvb }} CR0 ; SET {{ rvl }} CR0 ; SUB {{ ob }} {{ ZERO }} CR1 ;;
# rv steps over the virtual heads: + nbh each (one a head), or + nbh, + 0.
    SET {{ rtot }} {{ NBH }} ;{% if batch > 1 %} SET {{ tend }} {{ LQ }} ;{% endif %}
    BLT.S CR1 {{ NCB }} tok ;;
    ADD {{ rtot }} {{ rtot }} {{ NBH }} ;;
tok:
    SET {{ off }} CR0 ; SET {{ hc }} CR0 ; SET {{ rst }} {{ NBH }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SUB {{ rvp }} {{ rvb }} {{ NBH }} ; SUB {{ sp }} {{ ti }} {{ LQ }} ;;
vh:
    ADD {{ rvp }} {{ rvp }} {{ rst }} ; SUB {{ rst }} {{ rtot }} {{ rst }} ; SUB {{ rca }} {{ KS }} {{ off }} ;
    LD.MULT R0 {{ rvp }} {{ cr.rv }} ;
    BGE.S {{ hc }} {{ HV }} tok_end ;;
    ADD {{ sp }} {{ sp }} {{ LQ }} ; ADD {{ ev }} {{ off }} {{ WM1 }} ; INC {{ hc }} 1 ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ KS }} ;;
    ADD {{ off }} {{ ev }} CR1 ;
    MULT.RC.VE {{ rca }} {{ rvl }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ ev }} {{ C127 }} vh ;;
    SUB {{ off }} {{ off }} {{ KS }} ; INC {{ ob }} 1 ; ADD {{ rcb }} {{ rca }} {{ KS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;;
    MULT.RC.VE {{ rcb }} {{ rvl }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    B vh ;;
tok_end:
    BZ {{ off }} tok_next ;;
    INC {{ ob }} 1 ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;;
tok_next:
    INC {{ ti }} 1 ; INC.MODP2 {{ rvl }} CR1 7 ;;
    BNZ {{ rvl }} tok_more ;;
    INC {{ rvb }} 1 ;;
tok_more:
{%- if batch == 1 %}
    BLT.S {{ ti }} {{ LQ }} tok ;;
{%- else %}
    BLT.S {{ ti }} {{ tend }} tok ;;
# the next batch: its first staging row follows the last one read, its first rv
# row the last head's (rvp: one head past the last query's row, nbh - 1 into it).
    ADD {{ ti }} {{ sp }} CR1 ; SUB {{ rvb }} {{ rvp }} {{ NBH }} ; SET {{ rvl }} CR0 ;;
    ADD {{ tend }} {{ ti }} {{ LQ }} ; INC {{ rvb }} 1 ;
    BLT.S {{ sp }} {{ cr.stlast }} tok ;;
{%- endif %}
    HALT ;;
