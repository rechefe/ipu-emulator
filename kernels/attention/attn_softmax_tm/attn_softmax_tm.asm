{#- ==========================================================================
    attn_softmax_tm.asm -- row softmax of attention scores over the keys: p[u, :] = 2^(c (s[u, :] - max)) / SUM 2^(c (s[u, :] - max)), c = scale * log2(e), FP32.

    The softmax of attn_scores_tm's output, for attn_v_tm. One row u = (h, i)
    of lk keys is T = ceil(lk / 128) chunks; the rows come in query pairs
    (u = 2 q + m), pair-interleaved: chunk kt of row 2 q + m is XMEM row
    (q T + kt) 2 + m (attn_scores_tm's layout). Any lk, any number of rows,
    one binary: counts and the tail DS are CRs. c = exp2_scale (a float CR:
    pass scale * log2(e), 0.125 * log2(e) for head_dim 64) folds the
    attention scale into the exp, so the scores kernel needs no scale pass.

    Per batch of up to 128 rows (64 pairs: one R_ACC lane per row), four
    passes, each walking the batch's rows in XMEM order (one load a word,
    one word ahead, R_CYCLIC slots 0 / 128 for the m = 0 / 1 rows):
      max   MULT s * 1.0, AGG.MAX(.FIRST on chunk 0) into lane u; the last
            chunk with DS(tail) (lanes past lk ignored)        -> maxv row
      exp   MULT s * c, ACC.ADD.FIRST; MULT.EE max[u] * c, ACC.SUB;
            ACTIVATE exp2, the last chunk with DS(tail): its lanes past lk
            are stored 0                                       -> p rows
      sum   MULT p * 1.0, AGG.SUM(.FIRST)                       -> rv = 1 / sum
      norm  MULT.RC.VE p * rv[u], ACTIVATE                      -> p rows
    5 MULT words a chunk (the exp needs two: there is no 3-operand
    multiply-add), at the MULT floor in every pass. A row whose keys are all
    masked (-1e30, finite) softmaxes to uniform, as torch's finfo.min fill
    does. Cycles (pinned by test_attn_softmax_tm.py): 10 * pairs * T + 3 +
    batches * (15, or 11 when T = 1) + pairs // 64, batches = ceil(pairs /
    64): 5 words a (row, tile).

    ABI: s CR2, p CR3, maxv CR4, rv CR5, exp2_scale CR6, CR7 = (T - 1 | T -
    2), pairs CR8, brows = 128 T CR9, CR10 = (ds(tail) | ds(min(lk, 128))),
    cap = 64 CR11, CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set CC = cr.exp2_scale %}
{%- set TM1 = cr.tt ~ ".L" %}
{%- set TM2 = cr.tt ~ ".H" %}
{%- set DST = cr.dst ~ ".L" %}
{%- set DS0 = cr.dst ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set S128 = "LR1" %}
{%- set rp = "LR2" %}
{%- set wp = "LR3" %}
{%- set s0 = "LR4" %}
{%- set s1 = "LR5" %}
{%- set kt = "LR6" %}
{%- set lims = "LR7" %}
{%- set b0 = "LR8" %}
{%- set rem = "LR9" %}
{%- set nbp = "LR10" %}

{#- One reduction word: row m of a pair (slot 0 / 128), AGG `agg` with DS `ds`. -#}
{%- macro red(m, tab, agg, ds, lr, cond) %}
    ADD {{ rp }} {{ rp }} CR1 ; {{ lr }}
    LD.MULT.CYCLIC {{ rp }} {{ tab }} {{ ZERO if m else S128 }} ;
    MULT.RC.VE {{ S128 if m else ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ;
    {{ agg }} {{ s1 if m else s0 }} {{ ds }} {{ ("; " ~ cond) if cond else "" }} ;;
{%- endmacro %}

{#- A reduction pass (max or sum) over the batch: first / middle / last chunk. -#}
{%- macro reduce(name, tab, op, dslast) %}
{{- prime(tab, "BZ " ~ TM1 ~ " " ~ name ~ "_one") }}
{{ name }}_f:
{{ red(0, tab, op ~ ".FIRST", DS, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ;", "") }}
{{ red(1, tab, op ~ ".FIRST", DS, "", "BZ " ~ TM2 ~ " " ~ name ~ "_l") }}
{{ name }}_m:
{{ red(0, tab, op, DS, "INC " ~ kt ~ " 1 ;", "") }}
{{ red(1, tab, op, DS, "", "BLT.S " ~ kt ~ " " ~ TM2 ~ " " ~ name ~ "_m") }}
{{ name }}_l:
{{ red(0, tab, op, dslast, "SET " ~ kt ~ " CR0 ;", "") }}
{{ red(1, tab, op, dslast, "INC " ~ s0 ~ " 2 ;", "BLT.S " ~ s1 ~ " " ~ lims ~ " " ~ name ~ "_f") }}
    B {{ name }}_done ;;
{{ name }}_one:
{{ red(0, tab, op ~ ".FIRST", DS0, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ;", "") }}
{{ red(1, tab, op ~ ".FIRST", DS0, "INC " ~ s0 ~ " 2 ;", "BLT.S " ~ s1 ~ " " ~ lims ~ " " ~ name ~ "_one") }}
{{ name }}_done:
{%- endmacro %}

{#- One exp row: X (s * c, load the next row), Y (- max[u] * c, exp2, store). -#}
{%- macro ex(m, ds, lrx, lry, cond) %}
    ADD {{ rp }} {{ rp }} CR1 ; {{ lrx }}
    LD.MULT.CYCLIC {{ rp }} {{ cr.s }} {{ ZERO if m else S128 }} ;
    MULT.RC.VE {{ S128 if m else ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ wp }} {{ wp }} CR1 ; {{ lry }}
    MULT.EE {{ s1 if m else s0 }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{ ds }} {{ cr.p }} {{ wp }} {{ ("; " ~ cond) if cond else "" }} ;;
{%- endmacro %}

{#- One normalize word. -#}
{%- macro nm(m, lr, cond) %}
    ADD {{ rp }} {{ rp }} CR1 ; ADD {{ wp }} {{ wp }} CR1 ; {{ lr }}
    LD.MULT.CYCLIC {{ rp }} {{ cr.p }} {{ ZERO if m else S128 }} ;
    MULT.RC.VE {{ S128 if m else ZERO }} {{ s1 if m else s0 }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.p }} {{ wp }} {{ ("; " ~ cond) if cond else "" }} ;;
{%- endmacro %}

{#- The batch's first row into slot 0, the row pointer at it, s0 = 0. -#}
{%- macro prime(tab, cond="") %}
    ADD {{ rp }} {{ b0 }} CR0 ; SET {{ s0 }} CR0 ; SET {{ kt }} CR0 ;
    LD.MULT.CYCLIC {{ rp }} {{ tab }} {{ ZERO }} {{ ("; " ~ cond) if cond else "" }} ;;
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ S128 }} CR0 ; SET {{ b0 }} CR0 ;;
    INC {{ S128 }} 128 ; SET {{ rem }} {{ cr.pairs }} ;;

batch:
    SET {{ nbp }} {{ rem }} ;
    BLT.S {{ rem }} {{ cr.cap }} batch_size ;;
    SET {{ nbp }} {{ cr.cap }} ;;
batch_size:
    ADD {{ lims }} {{ nbp }} {{ nbp }} ;;
    DEC {{ lims }} 1 ;;
{{ reduce("mx", cr.s, "AGG.MAX", DST) }}
    ACTIVATE.EXACT identity {{ DS }} {{ cr.maxv }} {{ ZERO }} ;
{{- prime(cr.s) }}
    LD.MULT R0 {{ ZERO }} {{ cr.maxv }} ; SUB {{ wp }} {{ b0 }} CR1 ;
    BZ {{ TM1 }} ex_l ;;
ex_m:
{{ ex(0, DS, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ; INC " ~ kt ~ " 1 ;", "", "") }}
{{ ex(1, DS, "", "", "BLT.S " ~ kt ~ " " ~ TM1 ~ " ex_m") }}
{{ ex(0, DST, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ; SET " ~ kt ~ " CR0 ;", "", "") }}
{{ ex(1, DST, "INC " ~ s0 ~ " 2 ;", "", "BLT.S " ~ s1 ~ " " ~ lims ~ " ex_m") }}
    B ex_done ;;
ex_l:
{{ ex(0, DST, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ;", "", "") }}
{{ ex(1, DST, "INC " ~ s0 ~ " 2 ;", "", "BLT.S " ~ s1 ~ " " ~ lims ~ " ex_l") }}
ex_done:
{{ reduce("sm", cr.p, "AGG.SUM", DS) }}
    ACTIVATE.EXACT reciprocal {{ DS }} {{ cr.rv }} {{ ZERO }} ;
{{- prime(cr.p) }}
    LD.MULT R0 {{ ZERO }} {{ cr.rv }} ; SUB {{ wp }} {{ b0 }} CR1 ;
    BZ {{ TM1 }} nm_l ;;
nm_m:
{{ nm(0, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ;", "") }}
{{ nm(1, "INC " ~ kt ~ " 1 ;", "BLT.S " ~ kt ~ " " ~ TM2 ~ " nm_m") }}
{{ nm(0, "SET " ~ kt ~ " CR0 ;", "") }}
{{ nm(1, "INC " ~ s0 ~ " 2 ;", "BLT.S " ~ s1 ~ " " ~ lims ~ " nm_m") }}
    B nm_done ;;
nm_l:
{{ nm(0, "ADD " ~ s1 ~ " " ~ s0 ~ " CR1 ;", "") }}
{{ nm(1, "INC " ~ s0 ~ " 2 ;", "BLT.S " ~ s1 ~ " " ~ lims ~ " nm_l") }}
nm_done:
    ADD {{ b0 }} {{ b0 }} {{ cr.brows }} ; SUB {{ rem }} {{ rem }} {{ nbp }} ;;
    BLT.S {{ ZERO }} {{ rem }} batch ;;
    HALT ;;
