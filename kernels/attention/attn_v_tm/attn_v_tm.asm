{#- ==========================================================================
    attn_v_tm.asm -- token-major attention output: O[i, 64 h + c] = rv[h, i] * SUM_keys e[h, i, keys] * V^T[(h // group, c), keys], lane dot products, FP32.

    The P.V of SmolVLA / SigLIP attention (head_dim 64, MHA or GQA), after
    attn_softmax_tm. One binary for every shape: every count is a CR.

    Layout (rows of 128 lanes; T = ceil(lk / 128), np = ceil(lq / 2)):
    - e ["heads * np * T * 2", 128] attn_softmax_tm's pair-interleaved
      softmax numerators: row ((h * np + q) * T + kt) * 2 + m, query 2 q + m;
      rv ["heads * nbh", 128] its reciprocal row sums (nbh = ceil(np / 64)).
    - v ["kv_heads * 64", "lk"] CHANNEL-major V^T (keys in the lanes): row
      (64 g + c) * T + kt, zero past lk: gemm_tm's cm_out output (v_proj).
    - o ["lq", "64 * heads"] TOKEN-major, what o_proj reads: row i * to + j
      (to = ceil(heads / 2)) holds heads 2 j, 2 j + 1; lanes past 64 heads 0.

    Pass 1 (P.V, lane dot products over the keys). A query PAIR (2 q, 2 q +
    1) of one head shares every V^T row: per (pair, kt) R_CYCLIC holds the two
    P rows (slots 0 / 128, or 256 / 384 on odd (pair, kt) steps: the next
    step's rows are prefetched into the other half), R0 / R1 stream V^T rows
    (channel c, tile kt; one load serves two MACs), and
      MULT.RC.VV P_m * V^T_c ; AGG.SUM into R_ACC lane 64 m + c
    builds [O(2q, h) | O(2q+1, h)] in R_ACC over the T tiles: 128 MULT words
    a (pair, kt), LOAD at one V^T row per 2 words plus 2 P rows, so the
    MULT floor holds (an MHA head pair would need 130 loads per 128 MACs).
    The c loop is unrolled by 2; the last 4 words of a tile prefetch the next
    step and store R_ACC to the staging row st(h, q) (the last tile's store
    is the result). One bubble word a pair zeroes R_ACC and reloads V^T row
    0 of the group; 2 a KV group.
    Pass 2 (token-major re-pack and the softmax normalisation). O row (2 q +
    m, j) = [st(2 j, q) half m * rv(2 j, 2 q + m) | st(2 j + 1, q) half m *
    rv(2 j + 1, 2 q + m)]: R_CYCLIC slots 0 / 128 hold the two staging rows,
    R0 / R1 the rv rows of heads 2 j / 2 j + 1 for the current block of 64
    query pairs (attn_softmax_tm's rv layout: row h * nbh + q // 64, lane
    2 (q % 64) + m, so both heads change rows at the same q), and
    MULT.RC.VE at rc_idx 64 m (+ 64) times element 2 (q % 64) + m (+ 128)
    under R_MASK slot 1 (lanes 0..63) / 2 (lanes 64..127), ACC.ADD.FIRST +
    ACC.ADD, ACTIVATE: 2 words an O row (1 a unit), ~9 words a block; the
    lone head of odd heads 1 word an O row (lanes 64.. masked to 0).

    Cycles (pinned by test_attn_v_tm.py): heads * np * (128 T + 1) + 2
    kv_heads + 8 + pass 2 (per head pair 4 (lq // 2) + ~6, the lone head 2
    (lq // 2) + ~3). Per (unit, tile) 64 MAC words: the MULT floor; lane use
    lk / (128 T).

    Key-tile ranges (kv_tiles): V^T may be laid out for Ts = kv_tiles >= T
    tiles (the whole sequence) while a call sums only its first T (lk keys):
    one call per query block of a structured mask (attn_scores_tm), the
    tiles past the block's last allowed key never touched. V^T channels are
    Ts rows apart; the step back at a pair's end stays T. Ts = T is the
    dense layout (same words, same cycles).

    ABI: e CR2, v CR3, o CR4, st CR5, lanes CR6 (the R_MASK image), CR7 =
    (T | Ts), CR8 = (64 Ts | kv_heads - 1), CR9 = (63 Ts - 1 | nbh), rv CR10,
    CR11 = (group * np | heads % 2), CR12 = (2 to | to), CR13 = (lq // 2 |
    np), CR14 = (heads // 2 | lq % 2), CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set TT = cr.tb ~ ".L" %}
{%- set TS = cr.tb ~ ".H" %}
{%- set C64T = cr.ck ~ ".L" %}
{%- set VS1 = cr.vs ~ ".L" %}
{%- set NBH = cr.vs ~ ".H" %}
{%- set KVM1 = cr.ck ~ ".H" %}
{%- set CPG = cr.gh ~ ".L" %}
{%- set HODD = cr.gh ~ ".H" %}
{%- set TO2 = cr.ot ~ ".L" %}
{%- set TO = cr.ot ~ ".H" %}
{%- set NPF = cr.qn ~ ".L" %}
{%- set NP = cr.qn ~ ".H" %}
{%- set NPR = cr.jo ~ ".L" %}
{%- set LODD = cr.jo ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set C128 = "LR1" %}
{%- set C256 = "LR2" %}
{%- set C384 = "LR3" %}
{%- set lo = "LR4" %}
{%- set hi = "LR5" %}
{%- set vp = "LR6" %}
{%- set pa = "LR7" %}
{%- set st = "LR8" %}
{%- set kt = "LR9" %}
{%- set send = "LR10" %}
{%- set g = "LR11" %}
{%- set H64 = "LR12" %}
{%- set B61 = "LR13" %}   {#- the c-loop bound 61 (pass 1) #}
{#- pass 2 names #}
{%- set C64 = "LR2" %}
{%- set x = "LR3" %}
{%- set sa = "LR4" %}
{%- set sbp = "LR5" %}
{%- set oa = "LR6" %}
{%- set ob = "LR7" %}
{%- set pc = "LR8" %}
{%- set jj = "LR9" %}
{%- set rva = "LR10" %}
{%- set rvb = "LR11" %}
{%- set qd = "LR12" %}   {#- query pairs left in the head #}
{%- set tq = "LR13" %}
{%- set tf = "LR14" %}
{%- set y = "LR15" %}

{#- One (pair, kt) step: P rows in R_CYCLIC slots ra / rb, the next step's
    prefetched into na / nb; the last word stores and branches (cond). -#}
{%- macro step(name, ra, rb, na, nb, cond) %}
{{ name }}:
    INC.MODP2 {{ lo }} CR1 6 ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT R1 {{ vp }} {{ cr.v }} ;
    MULT.RC.VV {{ ra }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ lo }} {{ DS }} ;;
    ADD {{ hi }} {{ lo }} {{ H64 }} ;
    MULT.RC.VV {{ rb }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ hi }} {{ DS }} ;;
    INC.MODP2 {{ lo }} CR1 6 ; ADD {{ vp }} {{ vp }} {{ TS }} ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    MULT.RC.VV {{ ra }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ lo }} {{ DS }} ;;
    ADD {{ hi }} {{ lo }} {{ H64 }} ;
    MULT.RC.VV {{ rb }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ hi }} {{ DS }} ;
    BLT.S {{ lo }} {{ B61 }} {{ name }} ;;
    INC.MODP2 {{ lo }} CR1 6 ; ADD {{ vp }} {{ vp }} {{ TS }} ; INC {{ kt }} 1 ;
    LD.MULT R1 {{ vp }} {{ cr.v }} ;
    MULT.RC.VV {{ ra }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ lo }} {{ DS }} ;;
    ADD {{ hi }} {{ lo }} {{ H64 }} ; ADD {{ pa }} {{ pa }} CR1 ;
    LD.MULT.CYCLIC {{ pa }} {{ cr.e }} {{ na }} ;
    MULT.RC.VV {{ rb }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ hi }} {{ DS }} ;;
    INC.MODP2 {{ lo }} CR1 6 ; SUB {{ vp }} {{ vp }} {{ VS1 }} ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    MULT.RC.VV {{ ra }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ lo }} {{ DS }} ;;
    ADD {{ hi }} {{ lo }} {{ H64 }} ; ADD {{ pa }} {{ pa }} CR1 ;
    LD.MULT.CYCLIC {{ pa }} {{ cr.e }} {{ nb }} ;
    MULT.RC.VV {{ rb }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ hi }} {{ DS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.st }} {{ st }} ; {{ cond }} ;;
{%- endmacro %}

{#- After a pair's last tile: zero R_ACC, V^T row 0 of the group; next pair
    at `nxt`, else the group end (V^T of the next group). -#}
{%- macro pair_end(nxt) %}
    SUB {{ vp }} {{ vp }} {{ TT }} ; INC {{ st }} 1 ; SET {{ kt }} CR0 ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    BLT.S {{ st }} {{ send }} {{ nxt }} ;;
    ADD {{ vp }} {{ vp }} {{ C64T }} ; ADD {{ send }} {{ send }} {{ CPG }} ; INC {{ g }} 1 ;
    BGE.S {{ g }} {{ KVM1 }} repack ;;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;
    B {{ nxt }} ;;
{%- endmacro %}

# -- pass 1 prologue: P rows 0, 1 -> slots 0, 128, V^T row 0 -> R0, R_ACC = 0.
    SET {{ ZERO }} CR0 ; SET {{ C128 }} CR0 ; SET {{ pa }} CR0 ;;
    INC {{ C128 }} 128 ; SET {{ C256 }} CR0 ; SET {{ vp }} CR0 ;
    LD.MULT.CYCLIC {{ pa }} {{ cr.e }} {{ ZERO }} ;;
    INC {{ pa }} 1 ; INC {{ C256 }} 128 ; SET {{ send }} {{ CPG }} ;
    LD.MULT R0 {{ vp }} {{ cr.v }} ;;
    INC {{ C256 }} 128 ; SET {{ B61 }} CR0 ; SET {{ st }} CR0 ;
    LD.MULT.CYCLIC {{ pa }} {{ cr.e }} {{ C128 }} ;;
    ADD {{ C384 }} {{ C256 }} {{ C128 }} ; SUB {{ lo }} {{ ZERO }} CR1 ; DEC {{ send }} 1 ;
    MULT.RC.VE {{ ZERO }} CR0 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    SET {{ kt }} CR0 ; SET {{ g }} CR0 ; SET {{ H64 }} CR0 ;;
    INC {{ H64 }} 64 ; INC {{ B61 }} 61 ;;
{{ step("even", ZERO, C128, C256, C384, "BGE.S " ~ kt ~ " " ~ TT ~ " even_end") }}
{{ step("odd", C256, C384, ZERO, C128, "BLT.S " ~ kt ~ " " ~ TT ~ " even") }}
{{ pair_end("even") }}
even_end:
{{ pair_end("odd") }}

{#- Pass 2 block loop of one head pair (pair) or the lone head: per block of
    <= 64 query pairs the rv rows of its heads into R0 (and R1), then `body`
    over its full query pairs, then (the last block, odd lq) `tail`. -#}
{%- macro blocks(name, pair) %}
{{ name }}_blk:
    SET {{ tq }} {{ qd }} ; ADD {{ rvb }} {{ rva }} {{ NBH }} ;
    LD.MULT R0 {{ rva }} {{ cr.rv }} ;;
{%- if pair %}
    LD.MULT R1 {{ rvb }} {{ cr.rv }} ;
{%- endif %}
    BLT.S {{ qd }} {{ C64 }} {{ name }}_b1 ;;
    SET {{ tq }} {{ C64 }} ;;
{{ name }}_b1:
    SUB {{ qd }} {{ qd }} {{ tq }} ; SET {{ pc }} CR0 ; SET {{ tf }} {{ tq }} ;;
    BNZ {{ qd }} {{ name }}_b2 ;;
    BZ {{ LODD }} {{ name }}_b2 ;;
    DEC {{ tf }} 1 ;;
{{ name }}_b2:
    BZ {{ tf }} {{ name }}_after ;;
{{ name }}_q:
{%- if pair %}
    INC.MODP2 {{ x }} CR1 7 ; INC {{ pc }} 1 ;
    MULT.RC.VE {{ ZERO }} {{ x }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ y }} {{ x }} {{ C128 }} ; ADD {{ oa }} {{ oa }} {{ TO2 }} ;
    MULT.RC.VE {{ C64 }} {{ y }} 2 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ oa }} ;;
    INC.MODP2 {{ x }} CR1 7 ; ADD {{ sa }} {{ sa }} CR1 ;
    LD.MULT.CYCLIC {{ sa }} {{ cr.st }} {{ ZERO }} ;
    MULT.RC.VE {{ C64 }} {{ x }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ y }} {{ x }} {{ C128 }} ; ADD {{ ob }} {{ ob }} {{ TO2 }} ; ADD {{ sbp }} {{ sbp }} CR1 ;
    LD.MULT.CYCLIC {{ sbp }} {{ cr.st }} {{ C128 }} ;
    MULT.RC.VE {{ C128 }} {{ y }} 2 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;
    BLT.S {{ pc }} {{ tf }} {{ name }}_q ;;
{%- else %}
    INC.MODP2 {{ x }} CR1 7 ; INC {{ pc }} 1 ; ADD {{ oa }} {{ oa }} {{ TO2 }} ;
    MULT.RC.VE {{ ZERO }} {{ x }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ oa }} ;;
    INC.MODP2 {{ x }} CR1 7 ; ADD {{ ob }} {{ ob }} {{ TO2 }} ; ADD {{ sa }} {{ sa }} CR1 ;
    LD.MULT.CYCLIC {{ sa }} {{ cr.st }} {{ ZERO }} ;
    MULT.RC.VE {{ C64 }} {{ x }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ ob }} ;
    BLT.S {{ pc }} {{ tf }} {{ name }}_q ;;
{%- endif %}
{{ name }}_after:
    BNZ {{ qd }} {{ name }}_nxt ;;
    BZ {{ LODD }} {{ name }}_end ;;
{%- if pair %}
    INC.MODP2 {{ x }} CR1 7 ; ADD {{ oa }} {{ oa }} {{ TO2 }} ; ADD {{ sa }} {{ sa }} CR1 ;
    MULT.RC.VE {{ ZERO }} {{ x }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    ADD {{ y }} {{ x }} {{ C128 }} ; ADD {{ sbp }} {{ sbp }} CR1 ;
    MULT.RC.VE {{ C64 }} {{ y }} 2 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ oa }} ;
    B {{ name }}_end ;;
{%- else %}
    INC.MODP2 {{ x }} CR1 7 ; ADD {{ oa }} {{ oa }} {{ TO2 }} ;
    MULT.RC.VE {{ ZERO }} {{ x }} 1 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ oa }} ;
    B {{ name }}_end ;;
{%- endif %}
{{ name }}_nxt:
    INC {{ rva }} 1 ;
    B {{ name }}_blk ;;
{%- endmacro %}

# -- pass 2: O rows from the staging rows, scaled by rv, per head pair j and query pair q.
repack:
    SET {{ C64 }} CR0 ; SET {{ jj }} CR0 ; SET {{ oa }} CR0 ;
    LD.MASK {{ ZERO }} {{ cr.lanes }} ;;
    INC {{ C64 }} 64 ; SET {{ sa }} CR0 ; SET {{ sbp }} {{ NP }} ;
    LD.MULT.CYCLIC {{ sa }} {{ cr.st }} {{ ZERO }} ;;
    SUB {{ oa }} {{ oa }} {{ TO2 }} ; SET {{ rva }} CR0 ;
    LD.MULT.CYCLIC {{ sbp }} {{ cr.st }} {{ C128 }} ;
    BZ {{ NPR }} lone ;;
j_top:
    ADD {{ ob }} {{ oa }} {{ TO }} ; SET {{ qd }} {{ NP }} ; SUB {{ x }} {{ ZERO }} CR1 ;;
{{ blocks("pr", true) }}
pr_end:
    INC {{ jj }} 1 ; ADD {{ sa }} {{ sbp }} CR0 ; ADD {{ rva }} {{ rva }} {{ NBH }} ;;
    SUB {{ oa }} {{ jj }} {{ TO2 }} ; ADD {{ sbp }} {{ sa }} {{ NP }} ; INC {{ rva }} 1 ;
    BGE.S {{ jj }} {{ NPR }} j_done ;;
    LD.MULT.CYCLIC {{ sa }} {{ cr.st }} {{ ZERO }} ;;
    LD.MULT.CYCLIC {{ sbp }} {{ cr.st }} {{ C128 }} ;
    B j_top ;;
j_done:
    BNZ {{ HODD }} lone ;;
    HALT ;;
# the lone last head (odd heads): lanes 64.. masked to 0, one word an O row.
lone:
    ADD {{ ob }} {{ oa }} {{ TO }} ; SET {{ qd }} {{ NP }} ; SUB {{ x }} {{ ZERO }} CR1 ;
    LD.MULT.CYCLIC {{ sa }} {{ cr.st }} {{ ZERO }} ;;
{{ blocks("ln", false) }}
ln_end:
    HALT ;;
