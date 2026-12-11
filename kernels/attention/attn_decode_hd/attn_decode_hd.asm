{#- ==========================================================================
    attn_decode_hd.asm -- one-query (decode) attention over a K/V cache, all heads, head_dim D in {16, 32, 48, 64, 72, 96, 128, 256}: o[D h + c] = SUM_s softmax_s(scale q_h . k_g[:, s]) v_g[c, s], g = h // group, FP32.

    attn_scores_hd + attn_softmax_tm + attn_v_hd fused for lq = 1: one call,
    no score / e round trip between kernels, no query-pair padding, no
    per-call constants three times. MHA / GQA / MQA, one binary: every
    count is a CR. The keys allowed are the first lk of the cache (decode
    is causal over every cached key): the last key tile's reductions and
    exp2 stores use DS(tail), so cache lanes past lk never count.

    Layout (rows of 128 lanes; T = ceil(lk / 128), Ts = kv_tiles >= T the
    cache's capacity in tiles, w = min(D, 128), ncb = D / w):
    - q ["1", "128 * tq"] token-major, heads at stride D (gemm_tm's row; a
      fused [q|k|v] row works with q_tiles): a head may straddle 2 tiles.
    - k, v ["kv_heads * D", "128 * Ts"] channel-major K^T / V^T, keys in
      lanes: row (D g + c) Ts + kt (gemm_tm cm_out / cm_row's cache).
    - o ["1", "heads * D"] token-major, heads at stride D (o_proj's input).
    - sc scratch: rows 0 .. T - 1 the head's scores, then its e in place;
      row T + h its max, then 1 / its sum. st: one staging row a virtual
      head (w channels in lanes 0 .. w - 1, zeros above), then a zero row.

    One head per key row. Packing several heads' keys into one 128-lane row
    for short lk is blocked twice: the cache layout holds one (g, c) a row
    (1 load a word = lk useful lanes a MAC word, whatever the ISA), and the
    ISA has no partitioned MULT.RC.VE scalar / segmented AGG.SUM
    (gap_queue "ISA proposals").

    Per head: Q row tiles j0, j0 + 1 into R0 / R1 (the scalar of channel c
    is element off + c); scores: per key tile D MAC words (K^T rows Ts apart
    through R_CYCLIC slots 0 / 128, c loop unrolled by 2) storing the score
    row; max: AGG.MAX over the tiles (DS(tail) last) -> row T + h -> R0;
    exp: 2 words a tile, s * c then - max * c, ACTIVATE exp2 in place
    (scale folded into c = exp2_scale = scale log2(e)); sum: AGG.SUM ->
    reciprocal -> row T + h; P V: per block of w channels a zeroing word,
    per tile the e row into R0 (bubble, not on tile 0) and w lane dot
    products MULT.RC.VV + AGG.SUM into lane c, the last word stores the
    staging row. Then attn_v_hd's re-pack: each staging row shifted to
    lanes D h + c - 128 j through R_CYCLIC (zeros in slots 0 / 256),
    times 1 / sum (element 0 of R0), o rows stored as they fill.

    Cycles (pinned by test_attn_decode_hd.py): per head 3 + T D + (T = 1: 6
    | 4 T + 1) + P V (T = 1: ncb (w + 1) + ncb - 1 | ncb T (w + 1) + ncb) +
    tail 3 (+ 1 a KV group, + 2 a 128-lane crossing of the head offsets);
    re-pack 3 a virtual head + 2 an o row + ~10; 4 to start. Floor: 2 T D
    MAC words a head at lk / (128 T) lane use.

    ABI: q CR2, k CR3, v CR4, o CR5, sc CR6, st CR7, exp2_scale CR8, CR9 =
    (T - 1 | max(0, T - 2)), CR10 = (D - 1 | group), CR11 = (D Ts | Ts),
    CR12 = (w - 1 | w - 4), CR13 = (w Ts | (ncb - 1) w Ts), CR14 = (hv |
    heads), CR15 = (ds(128) | ds(tail)).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.L" %}
{%- set DST = "CR15.H" %}
{%- set CC = cr.exp2_scale %}
{%- set TM1 = cr.tt ~ ".L" %}
{%- set TM2 = cr.tt ~ ".H" %}
{%- set DM1 = cr.dg ~ ".L" %}
{%- set GRP = cr.dg ~ ".H" %}
{%- set DT = cr.dt ~ ".L" %}
{%- set TS = cr.dt ~ ".H" %}
{%- set WM1 = cr.wb ~ ".L" %}
{%- set WM4 = cr.wb ~ ".H" %}
{%- set WT = cr.wn ~ ".L" %}
{%- set WT2 = cr.wn ~ ".H" %}
{%- set HV = cr.nh ~ ".L" %}
{%- set HEADS = cr.nh ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set KS = "LR1" %}
{%- set ix = "LR2" %}
{%- set kp = "LR3" %}
{%- set off = "LR4" %}
{%- set qp = "LR5" %}
{%- set bnd = "LR6" %}
{%- set kt = "LR7" %}
{%- set rp = "LR8" %}
{%- set wp = "LR9" %}
{%- set hc = "LR10" %}
{%- set pos = "LR11" %}
{%- set kb = "LR12" %}
{%- set sp = "LR13" %}
{%- set vb = "LR14" %}
{%- set vl = "LR15" %}
{#- the reductions' load / MULT slots (toggled 0 <-> 128) #}
{%- set la = ix %}
{%- set lb = bnd %}
{#- re-pack names #}
{%- set C127 = "LR2" %}
{%- set ev = "LR3" %}
{%- set roff = "LR4" %}
{%- set rca = "LR5" %}
{%- set rcb = "LR6" %}
{%- set rst = "LR7" %}
{%- set rtot = "LR8" %}
{%- set rvp = "LR9" %}
{%- set rhc = "LR10" %}
{%- set ob = "LR11" %}

{#- One score row (D MACs, scalar = element ix of R0|R1), stored at sc row wp. -#}
{%- macro srow(name, last) %}
{{ name }}:
    SUB {{ ix }} {{ ix }} {{ DM1 }} ; ADD {{ kp }} {{ kp }} {{ TS }} ;{{ "" if last else " INC " ~ kt ~ " 1 ;" }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ KS }} ;
    MULT.RC.VE {{ ZERO }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;{{ " SET " ~ kt ~ " CR0 ;" if last else "" }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
{{ name }}_c:
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ KS }} ;
    MULT.RC.VE {{ ZERO }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ ix }} {{ bnd }} {{ name }}_c ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ KS }} ;
    MULT.RC.VE {{ ZERO }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kb }} {{ "CR0" if last else kt }} ; INC {{ wp }} 1 ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;
    MULT.RC.VE {{ KS }} {{ ix }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.sc }} {{ wp }}{{ "" if last else " ; BLT.S " ~ kt ~ " " ~ TM1 ~ " " ~ name }} ;;
{%- endmacro %}

{#- One P V tile: [the e row into R0], w lane dot products into lanes 0 .. w - 1;
    the last word prefetches the next tile's first V^T row (vb + kt) or vb. -#}
{%- macro tile(name, last, ds, cond, bubble) %}
{{ name }}:
{%- if bubble %}
    LD.MULT R0 {{ kt }} {{ cr.sc }} ;;
{%- endif %}
    SUB {{ ix }} {{ ix }} {{ WM1 }} ; ADD {{ kp }} {{ kp }} {{ TS }} ;{{ "" if last else " INC " ~ kt ~ " 1 ;" }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ix }} {{ ds }} ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;{{ " SET " ~ kt ~ " CR0 ;" if last else "" }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ix }} {{ ds }} ;;
{{ name }}_c:
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ix }} {{ ds }} ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ix }} {{ ds }} ;
    BLT.S {{ ix }} {{ WM4 }} {{ name }}_c ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ kp }} {{ TS }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ KS }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ix }} {{ ds }} ;;
    ADD {{ ix }} {{ ix }} CR1 ; ADD {{ kp }} {{ vb }} {{ "CR0" if last else kt }} ;{{ " INC " ~ sp ~ " 1 ;" if last else "" }}
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VV {{ KS }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ix }} {{ ds }}
{%- if last %} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ sp }}{% endif %} ; {{ cond }} ;;
{%- endmacro %}

# -- prologue
    SET {{ ZERO }} CR0 ; SET {{ KS }} CR0 ; SET {{ kt }} CR0 ;;
    INC {{ KS }} 128 ; SET {{ qp }} CR0 ; SUB {{ sp }} {{ ZERO }} CR1 ;;
    SET {{ pos }} CR0 ; SET {{ kb }} CR0 ; SET {{ off }} CR0 ;;
    SET {{ hc }} CR0 ;;

# -- per head: K^T row kb, Q tiles j0 / j0 + 1, the c-loop bound off + D - 4.
head:
    ADD {{ kp }} {{ kb }} CR0 ; ADD {{ ix }} {{ off }} {{ DM1 }} ; ADD {{ bnd }} {{ off }} {{ DM1 }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.k }} {{ ZERO }} ;;
    ADD {{ rp }} {{ qp }} CR1 ; DEC {{ bnd }} 3 ; SUB {{ wp }} {{ ZERO }} CR1 ;
    LD.MULT R0 {{ qp }} {{ cr.q }} ;;
    ADD {{ vb }} {{ kb }} CR0 ; ADD {{ vl }} {{ kb }} {{ WT2 }} ;
    LD.MULT R1 {{ rp }} {{ cr.q }} ;
    BZ {{ TM1 }} s_l ;;
{{ srow("s_n", false) }}
{{ srow("s_l", true) }}
# -- softmax. The max goes to sc row wp = T + h (wp = T - 1 + hc), R0 element 0.
    INC {{ hc }} 1 ; SET {{ la }} {{ KS }} ; SET {{ lb }} CR0 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.sc }} {{ ZERO }} ;
    BNZ {{ TM1 }} mx_f ;;
# one key tile
    ADD {{ wp }} {{ wp }} {{ hc }} ; ADD {{ off }} {{ off }} {{ DM1 }} ;
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.MAX.FIRST {{ ZERO }} {{ DST }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.sc }} {{ wp }} ;;
    INC {{ off }} 1 ; INC {{ pos }} 1 ;
    LD.MULT R0 {{ wp }} {{ cr.sc }} ;
    MULT.RC.VE {{ ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SET {{ wp }} CR0 ;
    MULT.EE {{ ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{ DST }} {{ cr.sc }} {{ wp }} ;;
    ADD {{ wp }} {{ wp }} {{ hc }} ; ADD {{ kp }} {{ kb }} CR0 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.sc }} {{ ZERO }} ;;
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ ZERO }} {{ DS }} ;
    ACTIVATE.EXACT reciprocal {{ DS }} {{ cr.sc }} {{ wp }} ;;

# -- P V, per block of w channels: zero R_ACC, e row 0 into R0.
pv:
    ADD {{ ix }} {{ ZERO }} {{ WM1 }} ;
    LD.MULT R0 {{ ZERO }} {{ cr.sc }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BNZ {{ TM1 }} pv_f ;;
{{ tile("pv_one", true, DST, "BLT.S " ~ vb ~ " " ~ vl ~ " pv_next", false) }}

# -- next head: KV group, Q tile and offset (off + D was added in the softmax).
tail:
    BLT.S {{ pos }} {{ GRP }} tile_step ;;
    ADD {{ kb }} {{ kb }} {{ DT }} ; SET {{ pos }} CR0 ;;
tile_step:
    BLT.S {{ off }} {{ KS }} heads_left ;;
    SUB {{ off }} {{ off }} {{ KS }} ; INC {{ qp }} 1 ;
    B tile_step ;;
heads_left:
    BLT.S {{ hc }} {{ HEADS }} head ;;

# -- re-pack (attn_v_hd pass 2, one query): zero row st hv into R_CYCLIC slots 0 / 256.
    INC {{ sp }} 1 ; SET {{ rcb }} CR0 ; SET {{ rtot }} CR1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ sp }} ;;
    INC {{ rcb }} 128 ; SET {{ C127 }} {{ KS }} ; SET {{ rvp }} {{ TM1 }} ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ ZERO }} ;;
    INC {{ rcb }} 128 ; DEC {{ C127 }} 1 ; SUB {{ ob }} {{ ZERO }} CR1 ;
    BNZ {{ WT2 }} rp_go ;;
    INC {{ rtot }} 1 ;;
rp_go:
    SET {{ roff }} CR0 ; SET {{ rhc }} CR0 ; SET {{ rst }} CR1 ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ rcb }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SUB {{ sp }} {{ ZERO }} CR1 ;;
# rv rows T + h: + 1 a virtual head, or + 1, + 0 (D = 256).
vh:
    ADD {{ rvp }} {{ rvp }} {{ rst }} ; SUB {{ rst }} {{ rtot }} {{ rst }} ; SUB {{ rca }} {{ KS }} {{ roff }} ;
    LD.MULT R0 {{ rvp }} {{ cr.sc }} ;
    BGE.S {{ rhc }} {{ HV }} rp_end ;;
    INC {{ sp }} 1 ; ADD {{ ev }} {{ roff }} {{ WM1 }} ; INC {{ rhc }} 1 ;
    LD.MULT.CYCLIC {{ sp }} {{ cr.st }} {{ KS }} ;;
    ADD {{ roff }} {{ ev }} CR1 ;
    MULT.RC.VE {{ rca }} {{ ZERO }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    BLT.S {{ ev }} {{ C127 }} vh ;;
    SUB {{ roff }} {{ roff }} {{ KS }} ; INC {{ ob }} 1 ; ADD {{ rcb }} {{ rca }} {{ KS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;;
    MULT.RC.VE {{ rcb }} {{ ZERO }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    B vh ;;
rp_end:
    BZ {{ roff }} done ;;
    INC {{ ob }} 1 ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;;
done:
    HALT ;;

# -- softmax over T >= 2 key tiles (slots toggled 0 <-> 128: load into la, MULT lb).
mx_f:
    SET {{ rp }} CR1 ; ADD {{ off }} {{ off }} {{ DM1 }} ;
    LD.MULT.CYCLIC {{ rp }} {{ cr.sc }} {{ la }} ;
    MULT.RC.VE {{ lb }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.MAX.FIRST {{ ZERO }} {{ DS }} ;
    BZ {{ TM2 }} mx_l ;;
mx_m:
    SUB {{ la }} {{ KS }} {{ la }} ; SUB {{ lb }} {{ KS }} {{ lb }} ; INC {{ rp }} 1 ;
    LD.MULT.CYCLIC {{ rp }} {{ cr.sc }} {{ la }} ;
    MULT.RC.VE {{ lb }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.MAX {{ ZERO }} {{ DS }} ;
    BLT.S {{ rp }} {{ TM2 }} mx_m ;;
mx_l:
    SUB {{ lb }} {{ KS }} {{ lb }} ; ADD {{ wp }} {{ wp }} {{ hc }} ; INC {{ pos }} 1 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.sc }} {{ ZERO }} ;
    MULT.RC.VE {{ lb }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.MAX {{ ZERO }} {{ DST }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.sc }} {{ wp }} ;;
    SET {{ la }} {{ KS }} ; SET {{ lb }} CR0 ; INC {{ off }} 1 ;
    LD.MULT R0 {{ wp }} {{ cr.sc }} ;
    MULT.RC.VE {{ ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SET {{ rp }} CR1 ; SET {{ wp }} CR0 ;
    LD.MULT.CYCLIC {{ rp }} {{ cr.sc }} {{ la }} ;
    MULT.EE {{ ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{ DS }} {{ cr.sc }} {{ wp }} ;
    BZ {{ TM2 }} ex_l ;;
ex_m:
    SUB {{ la }} {{ KS }} {{ la }} ; SUB {{ lb }} {{ KS }} {{ lb }} ; INC {{ wp }} 1 ;
    MULT.RC.VE {{ lb }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC {{ rp }} 1 ;
    LD.MULT.CYCLIC {{ rp }} {{ cr.sc }} {{ la }} ;
    MULT.EE {{ ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{ DS }} {{ cr.sc }} {{ wp }} ;
    BLT.S {{ rp }} {{ TM2 }} ex_m ;;
ex_l:
    SUB {{ lb }} {{ KS }} {{ lb }} ; INC {{ wp }} 1 ;
    MULT.RC.VE {{ lb }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SET {{ lb }} CR0 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.sc }} {{ ZERO }} ;
    MULT.EE {{ ZERO }} {{ CC }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{ DST }} {{ cr.sc }} {{ wp }} ;;
    SET {{ rp }} CR1 ; SET {{ la }} {{ KS }} ; ADD {{ wp }} {{ wp }} {{ hc }} ;
    LD.MULT.CYCLIC {{ rp }} {{ cr.sc }} {{ la }} ;
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ ZERO }} {{ DS }} ;
    BZ {{ TM2 }} sm_l ;;
sm_m:
    SUB {{ la }} {{ KS }} {{ la }} ; SUB {{ lb }} {{ KS }} {{ lb }} ; INC {{ rp }} 1 ;
    LD.MULT.CYCLIC {{ rp }} {{ cr.sc }} {{ la }} ;
    MULT.RC.VE {{ lb }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ZERO }} {{ DS }} ;
    BLT.S {{ rp }} {{ TM2 }} sm_m ;;
sm_l:
    SUB {{ lb }} {{ KS }} {{ lb }} ; ADD {{ kp }} {{ kb }} CR0 ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ lb }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ ZERO }} {{ DS }} ;
    ACTIVATE.EXACT reciprocal {{ DS }} {{ cr.sc }} {{ wp }} ;
    B pv ;;

# -- P V over T >= 2 tiles: tile 0 (R0 loaded by pv), middle tiles, the last.
{{ tile("pv_f", false, DS, "BGE.S " ~ kt ~ " " ~ TM1 ~ " pv_l", false) }}
{{ tile("pv_m", false, DS, "BLT.S " ~ kt ~ " " ~ TM1 ~ " pv_m", true) }}
{{ tile("pv_l", true, DST, "BLT.S " ~ vb ~ " " ~ vl ~ " pv_next", true) }}
    B tail ;;
# the second 128-channel block of a D = 256 head: V^T + 128 Ts.
pv_next:
    ADD {{ vb }} {{ vb }} {{ WT }} ; ADD {{ kp }} {{ vb }} {{ WT }} ;
    LD.MULT.CYCLIC {{ kp }} {{ cr.v }} {{ ZERO }} ;
    B pv ;;
