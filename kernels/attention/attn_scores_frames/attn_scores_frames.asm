{#- ==========================================================================
    attn_scores_frames.asm -- per-pixel attention scores over T <= 4 frames, one head of 512, token-major frame-major Q / K: S[t, p, s] = SUM_c Q[t P + p, c] K[s P + p, c] (s <= t causal), FP32.

    Cosmos CV8x8x8's CausalTemporalAttnBlock: every latent pixel attends
    over its own T = 3 frames, causally. A 3-key softmax per query fits no
    keys-in-lanes kernel (3 of 128 lanes); here the 4 keys of a query share
    one group of 4 lanes and 32 queries share a row: softmax_groups_tm
    (group 4) normalises them, attn_v_frames applies them.

    Layout (rows of 128 lanes; P pixels a frame, a multiple of 32):
    - q, k ["T P", 512] token-major frame-major: row (t P + p) 4 + j.
    - s ["T P / 32", 128]: query (t, p) at row t P / 32 + p // 32, key s at
      lane 4 (p % 32) + s; a key the query may not see (s > t causal, s >= T)
      is NEG, so softmax_groups_tm gives it 0.
    - ng (scratch, gen.py:frame_seeds): row t, 0 at the lanes query frame
      t sees, NEG = -1e30 elsewhere.

    Program. Per query frame t: K row 0 into R0. Per row of 32 queries:
    the seed row t into R_CYCLIC slot 0, then ng * 1 (ACC.ADD.FIRST). Per
    query: its 4 tiles into R_CYCLIC slots 0 / 128 / 256 / 384, then 4 words a
    seen key (attn_scores_dot's: MULT.RC.VV of slot j by the key's tile j in
    R0 / R1, AGG.SUM[.FIRST] into lane 4 (p % 32) + s, the 4th loading the
    next key's tile 0, P tokens on); the last key's 4th word stores the row
    and loads pixel p + 1's K row 0 instead (no row past k is read).

    Cycles (pinned by test_attn_scores_frames.py) = 4 + SUM over t (4 +
    [not causal] + P / 32 * 3 + P (4 + 4 k_t)) + 1, k_t = t + 1 (causal) or
    T. Floor: 4 MAC words a (query, seen key); the 4 Q words are bubbles.

    ABI: q CR2, k CR3, s CR4, ng CR5, kstep = 4 P - 3 CR6, p4 = 4 P CR7,
    CR8 = (T - 1 | causal), CR9 = (123 | T), CR15 = (ds(128) | qf).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set NM1 = cr.fc ~ ".L" %}
{%- set CAUSAL = cr.fc ~ ".H" %}
{%- set C123 = cr.cn ~ ".L" %}
{%- set NF = cr.cn ~ ".H" %}
{%- set ZERO = "LR0" %}
{%- set j = "LR1" %}
{%- set kp = "LR2" %}
{%- set qp = "LR3" %}
{%- set sp = "LR4" %}
{%- set S1 = "LR5" %}
{%- set S2 = "LR6" %}
{%- set S3 = "LR7" %}
{%- set jq = "LR8" %}
{%- set jb = "LR9" %}
{%- set kr = "LR10" %}
{%- set tt = "LR11" %}
{%- set kk = "LR12" %}

{#- One key: 4 MULT.RC.VV words into lane j. last: store the row and load
    pixel p + 1's K row 0 (the query's last key). -#}
{%- macro key(name, last) %}
{{ name }}:
    INC {{ j }} 1 ; INC {{ kp }} 1 ;
    LD.MULT R1 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM.FIRST {{ j }} {{ DS }} ;;
    INC {{ kp }} 1 ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ S1 }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;;
    INC {{ kp }} 1 ;
    LD.MULT R1 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ S2 }} R0 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;;
{%- if last %}
    INC {{ kr }} 4 ; INC {{ jq }} 4 ;
    LD.MULT R0 {{ kr }} {{ cr.k }} ;
    MULT.RC.VV {{ S3 }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.s }} {{ sp }} ;
    BLT.S {{ jq }} {{ C123 }} query ;;
{%- else %}
    ADD {{ kp }} {{ kp }} {{ cr.kstep }} ;
    LD.MULT R0 {{ kp }} {{ cr.k }} ;
    MULT.RC.VV {{ S3 }} R1 0 {{ ZERO }} {{ DS }} {{ QF }} ; AGG.SUM {{ j }} {{ DS }} ;
    BLT.S {{ j }} {{ jb }} {{ name }} ;;
{%- endif %}
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ S1 }} CR0 ; SET {{ tt }} CR0 ;;
    INC {{ S1 }} 128 ; SUB {{ qp }} {{ ZERO }} CR1 ; SUB {{ sp }} {{ ZERO }} CR1 ;;
    ADD {{ S2 }} {{ S1 }} {{ S1 }} ;;
    ADD {{ S3 }} {{ S2 }} {{ S1 }} ;;
# -- per query frame t: K row 0, the keys a query (kk = k - 1).
tstart:
    SET {{ kr }} CR0 ; SET {{ kk }} {{ tt }} ;;
    LD.MULT R0 {{ kr }} {{ cr.k }} ;
    BNZ {{ CAUSAL }} rstart ;;
    SET {{ kk }} {{ NM1 }} ;;
# -- per row of 32 queries: the seed (0 seen, NEG not).
rstart:
    INC {{ sp }} 1 ; SUB {{ jq }} {{ ZERO }} CR1 ;
    LD.MULT.CYCLIC {{ tt }} {{ cr.ng }} {{ ZERO }} ;;
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
# -- per query: 4 Q tiles; jb = the last non-final key's lane.
query:
    INC {{ qp }} 1 ; ADD {{ jb }} {{ jq }} {{ kk }} ; SET {{ kp }} {{ kr }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ ZERO }} ;;
    INC {{ qp }} 1 ; SET {{ j }} {{ jq }} ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ S1 }} ;;
    INC {{ qp }} 1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ S2 }} ;;
    INC {{ qp }} 1 ;
    LD.MULT.CYCLIC {{ qp }} {{ cr.q }} {{ S3 }} ;
    BZ {{ kk }} last ;;
{{ key("keys", false) }}
{{ key("last", true) }}
# -- after a row: the next row of this frame, else the next frame.
    BLT.S {{ kr }} {{ cr.p4 }} rstart ;;
    INC {{ tt }} 1 ;;
    BLT.S {{ tt }} {{ NF }} tstart ;;
    HALT ;;
