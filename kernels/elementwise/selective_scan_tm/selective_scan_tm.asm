{#- ==========================================================================
    selective_scan_tm.asm -- the Mamba selective scan (S6), token-major, FP32, softplus(dt) folded in, state carried in / out

    Per channel c and state n (N = d_state), token t = 0 .. T - 1:
      delta = softplus(dt[t, c])                      (dt_proj's bias added by its gemm_tm)
      h[n, c] = exp2(delta a2[n, c]) h[n, c] + delta x[t, c] B[t, n]
      y[t, c] = sum_n C[t, n] h[n, c] + D[c] x[t, c]
    a2 = A^T log2(e) (A = -exp(A_log) < 0), so exp2 always sees an input
    <= 0: the hardware ACTIVATE.QUANTIZE exp2. Only softplus is EXACT.
    h starts at the h input (carry_in) or at 0; h_out (carry_out) is the
    state after the last token. The y * silu(z) gate stays in out_proj's
    gemm_tm (gated, gate_act silu): it costs nothing there.

    LAYOUT (token-major, channels in the lanes; ct = ceil(channels / 128),
    row r = t ct + j is channels 128 j .. of token t)
      x, dt, y      ["tokens", "channels"]: row t ct + j.
      bc            ["tokens", bc_lane + 2N]: the x_proj output row of token
                    t, B_n at lane bc_lane + n, C_n at bc_lane + N + n.
      a2, h, h_out  ["d_state", "channels"]: row n ct + j (the state of
                    128 channels a row, state-major).
      d             ["channels"]: row j.
      work          row 0 dA (one row, rewritten every state), row 1
                    [B_0 | C_0 | sum_n C_0n B_0n] of token 0, rows 2 + 2r
                    softplus(dt), 3 + 2r delta x, 2 rows the last prefetch.

    PHASES
      1. Every row r: softplus(dt) and delta x to work. LOAD-bound, 3 words
         a row (dt, softplus(dt), x).
      2. Token 0 from h = 0 (not carry_in): h(0) = delta x B_0 needs no
         exp2 and y(0) = delta x (sum_n C_n B_n) + D x is ONE multiply-add:
         sum_n C_n B_n is a scalar per token, made once (AGG.SUM into lane
         2N of the shifted bc row). 3 words a tile; the N stores of h(0),
         one word each, only when a later token or h_out reads them.
      3. Every other (token, tile): a block of 4N + 5 words.
           h pass, 3 words a state, modulo-scheduled:
             X  dt a2_n            ACC.ADD.FIRST, exp2 -> work row 0
             Y  dA_n h_n           ACC.ADD.FIRST    (dA_n reloaded)
             Z  delta x B_n        ACC.ADD, store h_n
           X of state n + 1 runs in the word before Y of state n; one dA
           row serves (LOAD runs before the AAQ store in a word).
           y pass, 1 word a state: R_ACC is the only accumulator and every
           store goes through it, so y accumulates in its own run of words
           after the h pass, reloading each h_n: D x first, then C_n h_n.
         Floor of a block: LOAD 4N + 4 rows (a2_n, dA_n, h_n, h_n again,
         softplus(dt), delta x, x, D), MULT 4N + 1: the block runs at
         4N + 5 words, one over the LOAD floor (the delta x row of the next
         block is prefetched in its last word).
      CYCLES, rows = T ct: carrying h in, 8 + 3 rows + T (2 + ct (4N + 5));
      from h = 0, token 0 costs 3 ct (+ ct (N + 2) when h(0) is stored) and
      ~20 words instead of 2 + ct (4N + 5) (test_selective_scan_tm pins
      the exact count). 16 states: 69 words a (token, tile) block.

    REGISTERS: R1 holds the bc row of the token (B_n, C_n are its elements
    128 + bc_lane + n, + N); R0 a2_n, then dA_n. R_CYCLIC slot 0
    softplus(dt), slot 1 (128) h_n, slot 2 (256) delta x, slot 3 (384) x.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]): CR2 x, CR3 dt, CR4
    bc, CR5 a2, CR6 d, CR7 h | no_h, CR8 h_out | hs (the state written),
    CR9 y, CR10 work, CR11 (ct, N - 1), CR12 (127 + bc_lane, ds(N)), CR13
    carry_in, CR14 carry_out, CR15 (ds(128), rows); QF CR0.L (FP32 ignores
    it).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set M = DS ~ " " ~ QF %}
{%- set ZERO = "LR0" %}                  {#- 0: slot 0, work row 0 (dA), mask shift -#}
{%- set S1 = "LR1" %}                    {#- 128: slot 1 -#}
{%- set S2 = "LR2" %}                    {#- 256: slot 2 -#}
{%- set S3 = "LR3" %}                    {#- 384: slot 3 -#}
{%- set PA = "LR4" %}                    {#- a2 row (prefetch) -#}
{%- set PH = "LR5" %}                    {#- h row read -#}
{%- set PS = "LR6" %}                    {#- h row stored -#}
{%- set LN = "LR7" %}                    {#- R1 element: B_n, then C_n -#}
{%- set CNT = "LR8" %}
{%- set J = "LR9" %}                     {#- tile -#}
{%- set R = "LR10" %}                    {#- row t ct + j -#}
{%- set WR = "LR11" %}                   {#- work row 2 + 2r -#}
{%- set T = "LR12" %}                    {#- token (bc row) -#}
{%- set TMP = "LR13" %}
{%- set TMP2 = "LR14" %}
{%- set ONE = "LR15" %}
{%- set CT = cr.dims ~ ".L" %}
{%- set NM1 = cr.dims ~ ".H" %}
{%- set BPRE = cr.lanes ~ ".L" %}
{%- set DSN = cr.lanes ~ ".H" %}
{%- set ROWS = cr.dsr ~ ".H" %}

{#- One block: token t (R1 = bc[t]), tiles j = J .. ct - 1. Entry: R = r - 1,
    WR = 2r, slot 2 = delta x of row r. hsrc: the table h is read from. -#}
{%- macro blocks(hsrc, label) %}
{{ label }}:
    LD.MULT.CYCLIC {{ WR }} {{ cr.work }} {{ ZERO }} ; INC {{ WR }} 2 ; ADD {{ PA }} {{ J }} CR0 ; SUB {{ PS }} {{ J }} {{ CT }} ;;
    LD.MULT R0 {{ PA }} {{ cr.a2 }} ; SET {{ LN }} {{ BPRE }} ; SET {{ CNT }} CR0 ; ADD {{ PH }} {{ J }} CR0 ;;
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; ACTIVATE.QUANTIZE exp2 {{ M }} {{ cr.work }} {{ ZERO }} ;
    ADD {{ PA }} {{ PA }} {{ CT }} ; LD.MULT R0 {{ PA }} {{ cr.a2 }} ;;
    LD.MULT.CYCLIC {{ PH }} {{ hsrc }} {{ S1 }} ; INC {{ R }} 1 ;;
{{ label }}_h:
    MULT.RC.VV {{ ZERO }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; ACTIVATE.QUANTIZE exp2 {{ M }} {{ cr.work }} {{ ZERO }} ;
    LD.MULT R0 {{ ZERO }} {{ cr.work }} ; INC {{ LN }} 1 ; INC {{ CNT }} 1 ;;
    MULT.RC.VV {{ S1 }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ;
    ADD {{ PH }} {{ PH }} {{ CT }} ; ADD {{ PS }} {{ PS }} {{ CT }} ; LD.MULT.CYCLIC {{ PH }} {{ hsrc }} {{ S1 }} ;;
    MULT.RC.VE {{ S2 }} {{ LN }} 0 {{ ZERO }} {{ M }} ; ACC.ADD ; ACTIVATE.QUANTIZE identity {{ M }} CR8 {{ PS }} ;
    ADD {{ PA }} {{ PA }} {{ CT }} ; LD.MULT R0 {{ PA }} {{ cr.a2 }} ; BLT.S {{ CNT }} {{ NM1 }} {{ label }}_h ;;
    LD.MULT R0 {{ ZERO }} {{ cr.work }} ; INC {{ LN }} 1 ;;
    MULT.RC.VV {{ S1 }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; LD.MULT.CYCLIC {{ R }} {{ cr.x }} {{ S3 }} ;
    ADD {{ PS }} {{ PS }} {{ CT }} ; ADD {{ PH }} {{ J }} CR0 ; ADD {{ TMP }} {{ WR }} CR1 ;;
    MULT.RC.VE {{ S2 }} {{ LN }} 0 {{ ZERO }} {{ M }} ; ACC.ADD ; ACTIVATE.QUANTIZE identity {{ M }} CR8 {{ PS }} ;
    LD.MULT R0 {{ J }} {{ cr.d }} ; SET {{ CNT }} CR1 ; INC {{ TMP }} 2 ;;
    MULT.RC.VV {{ S3 }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; LD.MULT.CYCLIC {{ PH }} CR8 {{ S1 }} ; INC {{ J }} 1 ;;
{{ label }}_y:
    MULT.RC.VE {{ S1 }} {{ LN }} 0 {{ ZERO }} {{ M }} ; ACC.ADD ; ADD {{ PH }} {{ PH }} {{ CT }} ; INC {{ LN }} 1 ; INC {{ CNT }} 1 ;
    LD.MULT.CYCLIC {{ PH }} CR8 {{ S1 }} ; BLT.S {{ CNT }} {{ NM1 }} {{ label }}_y ;;
    INC {{ LN }} 1 ; MULT.RC.VE {{ S1 }} {{ LN }} 0 {{ ZERO }} {{ M }} ; ACC.ADD ; ACTIVATE.QUANTIZE identity {{ M }} {{ cr.y }} {{ R }} ;
    LD.MULT.CYCLIC {{ TMP }} {{ cr.work }} {{ S2 }} ; ADD {{ TMP2 }} {{ R }} CR1 ; BLT.S {{ J }} {{ CT }} {{ label }} ;;
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ S1 }} CR0 ; SET {{ ONE }} CR1 ;;
    INC {{ S1 }} 128 ; SET {{ R }} CR0 ; SET {{ WR }} CR1 ;;
    ADD {{ S2 }} {{ S1 }} {{ S1 }} ; INC {{ WR }} 1 ; SET {{ TMP }} CR1 ; LD.MULT.CYCLIC {{ R }} {{ cr.dt }} {{ ZERO }} ;;
{#- PHASE 1, a row r a pass: softplus(dt) -> work 2 + 2r, delta x -> work 3 + 2r -#}
softplus_loop:
    MULT.RC.VE {{ ZERO }} CR1 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; ACTIVATE.EXACT softplus {{ DS }} {{ cr.work }} {{ WR }} ;
    LD.MULT.CYCLIC {{ R }} {{ cr.x }} {{ S1 }} ;;
    LD.MULT R0 {{ WR }} {{ cr.work }} ; INC {{ R }} 1 ;;
    LD.MULT.CYCLIC {{ R }} {{ cr.dt }} {{ ZERO }} ; MULT.RC.VV {{ S1 }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ;
    INC {{ TMP }} 2 ; INC {{ WR }} 2 ; ACTIVATE.QUANTIZE identity {{ M }} {{ cr.work }} {{ TMP }} ; BLT.S {{ R }} {{ ROWS }} softplus_loop ;;
    ADD {{ S3 }} {{ S2 }} {{ S1 }} ; SET {{ J }} CR0 ; SET {{ T }} CR0 ;;
    SUB {{ R }} {{ ZERO }} CR1 ; SET {{ WR }} CR0 ; SET {{ TMP }} CR1 ;;
    INC {{ TMP }} 2 ;;
    LD.MULT.CYCLIC {{ TMP }} {{ cr.work }} {{ S2 }} ; BNZ {{ cr.carry_in }} tok0_carried ;;
{#- PHASE 2, token 0 from h = 0. work row 1 = [B | C] of token 0 (shifted to
    lane 0), then lane 2N = sum_n C_n B_n (AGG.SUM into the same R_ACC). -#}
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.bc }} {{ ZERO }} ; SET {{ PA }} {{ BPRE }} ; SET {{ TMP2 }} {{ NM1 }} ; SET {{ LN }} {{ NM1 }} ;;
    SUB {{ PA }} {{ PA }} {{ S1 }} ; ADD {{ TMP2 }} {{ TMP2 }} {{ TMP2 }} ; INC {{ LN }} 1 ;;
    INC {{ PA }} 1 ; INC {{ TMP2 }} 2 ;;
    MULT.RC.VE {{ PA }} CR1 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; ACTIVATE.QUANTIZE identity {{ M }} {{ cr.work }} {{ ONE }} ;;
    LD.MULT R1 {{ ONE }} {{ cr.work }} ;;
    LD.MULT.CYCLIC {{ ONE }} {{ cr.work }} {{ ZERO }} ;;
    MULT.RC.VV {{ LN }} R1 0 {{ ZERO }} {{ DSN }} {{ QF }} ; AGG.SUM.FIRST {{ TMP2 }} {{ DSN }} ; ACTIVATE.QUANTIZE identity {{ M }} {{ cr.work }} {{ ONE }} ;;
    LD.MULT R1 {{ ONE }} {{ cr.work }} ; ADD {{ LN }} {{ TMP2 }} {{ S1 }} ; SUB {{ J }} {{ ZERO }} CR1 ; SET {{ TMP }} CR1 ;;
    INC {{ TMP }} 2 ; SET {{ R }} CR0 ;;
    LD.MULT.CYCLIC {{ TMP }} {{ cr.work }} {{ S2 }} ;;
{#- y(0) = delta x (sum C B) + D x, 3 words a tile -#}
y0_loop:
    LD.MULT R0 {{ J }} {{ cr.x }} ; MULT.RC.VE {{ S2 }} {{ LN }} 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; INC {{ J }} 1 ; INC {{ R }} 1 ;;
    LD.MULT.CYCLIC {{ J }} {{ cr.d }} {{ S3 }} ;;
    MULT.RC.VV {{ S3 }} R0 0 {{ ZERO }} {{ M }} ; ACC.ADD ; ACTIVATE.QUANTIZE identity {{ M }} {{ cr.y }} {{ J }} ;
    INC {{ TMP }} 2 ; LD.MULT.CYCLIC {{ TMP }} {{ cr.work }} {{ S2 }} ; BLT.S {{ R }} {{ CT }} y0_loop ;;
    SET {{ J }} CR0 ; SET {{ TMP }} CR1 ; SET {{ TMP2 }} {{ CT }} ;;
    INC {{ TMP }} 2 ; SET {{ CNT }} CR0 ; BNZ {{ cr.carry_out }} h0_tile ;;
    BGE.S {{ TMP2 }} {{ ROWS }} h0_done ;;
{#- h(0)[n] = delta x B_n, one word a state -#}
h0_tile:
    LD.MULT.CYCLIC {{ TMP }} {{ cr.work }} {{ S2 }} ; SUB {{ PS }} {{ J }} {{ CT }} ; SUB {{ LN }} {{ S1 }} CR1 ; INC {{ J }} 1 ;;
h0_state:
    MULT.RC.VE {{ S2 }} {{ LN }} 0 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; ACTIVATE.QUANTIZE identity {{ M }} CR8 {{ PS }} ;
    INC {{ LN }} 1 ; ADD {{ PS }} {{ PS }} {{ CT }} ; INC {{ CNT }} 1 ; BLT.S {{ CNT }} {{ NM1 }} h0_state ;;
    INC {{ TMP }} 2 ; SET {{ CNT }} CR0 ; BLT.S {{ J }} {{ CT }} h0_tile ;;
h0_done:
    SET {{ R }} {{ CT }} ; SET {{ T }} CR1 ; SET {{ J }} CR0 ;;
    ADD {{ WR }} {{ R }} {{ R }} ; DEC {{ R }} 1 ; BGE.S {{ R }} {{ ROWS }} done ;;
    ADD {{ TMP }} {{ WR }} CR1 ;;
    INC {{ TMP }} 2 ;;
    LD.MULT.CYCLIC {{ TMP }} {{ cr.work }} {{ S2 }} ; B tok_loop ;;
{#- PHASE 3, token 0 from the h input -#}
tok0_carried:
    LD.MULT R1 {{ T }} {{ cr.bc }} ;;
{{ blocks("CR7", "carried") }}
    INC {{ T }} 1 ; SET {{ J }} CR0 ; BLT.S {{ TMP2 }} {{ ROWS }} tok_loop ;;
    HALT ;;
{#- PHASE 3, tokens 1 .. T - 1 -#}
tok_loop:
    LD.MULT R1 {{ T }} {{ cr.bc }} ;;
{{ blocks("CR8", "block") }}
    INC {{ T }} 1 ; SET {{ J }} CR0 ; BLT.S {{ TMP2 }} {{ ROWS }} tok_loop ;;
done:
    HALT ;;
