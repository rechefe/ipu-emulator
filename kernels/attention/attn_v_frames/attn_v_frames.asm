{#- ==========================================================================
    attn_v_frames.asm -- per-pixel attention output over T <= 4 frames, one head of 512, token-major frame-major V / O: O[t P + p, c] = SUM_s Y[t, p, s] V[s P + p, c], FP32.

    The partner of attn_scores_frames after softmax_groups_tm (group 4):
    Cosmos CV8x8x8's CausalTemporalAttnBlock.

    Layout (rows of 128 lanes; P pixels a frame, a multiple of 32):
    - y ["T P / 32", 128]: query (t, p) at row t P / 32 + p // 32, key s at
      lane 4 (p % 32) + s (0 at a key the query does not see).
    - v, o ["T P", 512] token-major frame-major: row (t P + p) 4 + j.

    Program. Per query frame t: k = t + 1 (causal) or T keys a query, the
    path of that k (one straight-line tile body each, k <= 4). Per (query,
    O tile j): k words, word s one MULT.RC.VE of R_CYCLIC slot 0 (key s's V
    tile j) by R0[4 (p % 32) + s] (LR L_s), ACC.ADD (.FIRST at s = 0), each
    word loading the next V row into slot 0 (MULT reads R_CYCLIC at cycle
    start: key s + 1's tile, P tokens on, or after the last key the next
    tile / pixel); the last stores the O row. A word a query steps the lanes
    (INC.MODP2: they wrap at a row of 32 queries; 2 words at k = 4), a word
    a row loads its y row into R0.

    Cycles (pinned by test_attn_v_frames.py) = 3 + SUM over t (3 + [not
    causal] + k + P (4 k + 1 + [k = 4]) + P / 32 + 3) + 1 (k dispatch
    words). Floor: 4 MAC words a (query,
    seen key).

    ABI: y CR2, v CR3, o CR4, p4 = 4 P CR5, rr = P / 32 CR6, CR7 = (124 |
    T), CR8 = (T - 1 | causal), CR9 = (2 | 3), bkn = (T - 1) 4 P - 1 CR10,
    CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set C124 = cr.cn ~ ".L" %}
{%- set NF = cr.cn ~ ".H" %}
{%- set NM1 = cr.fc ~ ".L" %}
{%- set CAUSAL = cr.fc ~ ".H" %}
{%- set C2 = cr.c23 ~ ".L" %}
{%- set C3 = cr.c23 ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set L = ["LR1", "LR2", "LR3", "LR4"] %}
{%- set vp = "LR5" %}
{%- set op = "LR6" %}
{%- set jc = "LR7" %}
{%- set yp = "LR8" %}
{%- set ye = "LR9" %}
{%- set bk = "LR10" %}
{%- set tt = "LR11" %}
{%- set kk = "LR12" %}
{%- set F4 = "LR13" %}
{%- set bkn = "LR14" %}

{#- The path of k keys a query: the tile body, the query step, the row step. -#}
{%- macro body(k) %}
body{{ k }}:
{%- for s in range(k) %}
{%- if s < k - 1 %}
    ADD {{ vp }} {{ vp }} {{ cr.p4 }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ L[s] }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; {{ "ACC.ADD.FIRST" if s == 0 else "ACC.ADD" }} ;;
{%- else %}
    ADD {{ vp }} {{ vp }} {{ bk }} ; INC.MODP2 {{ jc }} CR1 2 ; INC {{ op }} 1 ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;
    MULT.RC.VE {{ ZERO }} {{ L[s] }} 0 {{ ZERO }} {{ DS }} {{ QF }} ; {{ "ACC.ADD.FIRST" if s == 0 else "ACC.ADD" }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.o }} {{ op }} ;
    BLT.S {{ jc }} {{ C3 }} body{{ k }} ;;
{%- endif %}
{%- endfor %}
{%- if k == 4 %}
    INC.MODP2 {{ L[3] }} {{ F4 }} 7 ;;
{%- endif %}
    INC.MODP2 {{ L[0] }} {{ F4 }} 7 ; INC.MODP2 {{ L[1] }} {{ F4 }} 7 ; INC.MODP2 {{ L[2] }} {{ F4 }} 7 ;
    BLT.S {{ L[0] }} {{ C124 }} body{{ k }} ;;
    INC {{ yp }} 1 ;
    LD.MULT R0 {{ yp }} {{ cr.y }} ;
    BLT.S {{ yp }} {{ ye }} body{{ k }} ;;
    B tend ;;
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ tt }} CR0 ; SET {{ F4 }} CR0 ;;
    INC {{ F4 }} 4 ; SUB {{ op }} {{ ZERO }} CR1 ; SET {{ bk }} CR1 ;;
    SET {{ yp }} CR0 ; SUB {{ ye }} {{ ZERO }} CR1 ; SUB {{ bkn }} {{ ZERO }} {{ cr.bkn }} ;
    LD.MULT R0 {{ ZERO }} {{ cr.y }} ;;
# -- per query frame t: lanes 0..3, V row 0, this frame's last y row, the path.
tstart:
    SET {{ L[0] }} CR0 ; SET {{ L[1] }} CR1 ; SET {{ vp }} CR0 ;;
    ADD {{ L[2] }} {{ L[1] }} CR1 ; ADD {{ ye }} {{ ye }} {{ cr.rr }} ; SET {{ kk }} {{ tt }} ;
    LD.MULT.CYCLIC {{ vp }} {{ cr.v }} {{ ZERO }} ;;
    ADD {{ L[3] }} {{ L[2] }} CR1 ; SET {{ jc }} CR0 ;
    BNZ {{ CAUSAL }} dispatch ;;
    SET {{ kk }} {{ NM1 }} ; SET {{ bk }} {{ bkn }} ;;
dispatch:
    BZ {{ kk }} body1 ;;
    BEQ {{ kk }} CR1 body2 ;;
    BEQ {{ kk }} {{ C2 }} body3 ;;
    B body4 ;;
{{ body(1) }}
{{ body(2) }}
{{ body(3) }}
{{ body(4) }}
tend:
    INC {{ tt }} 1 ; SUB {{ bk }} {{ bk }} {{ cr.p4 }} ;;
    BLT.S {{ tt }} {{ NF }} tstart ;;
    HALT ;;
