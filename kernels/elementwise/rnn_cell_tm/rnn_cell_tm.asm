{#- ==========================================================================
    rnn_cell_tm.asm -- the pointwise LSTM / GRU / DreamerV3-GRU cell after the gate GEMM, token-major, FP32

    The GEMM (x W_ih + h W_hh + b, ONE kernels/linear/gemm_tm call on the
    concatenated input [x | h]) writes the gate pre-activations; this kernel
    is the elementwise cell that follows. Three cells, one binary (run-time
    branch on the lstm / dreamer CRs):
      LSTM (lstm, PyTorch nn.LSTMCell, gates i f g o):
        c' = sigmoid(f) * c + sigmoid(i) * tanh(g),  h' = sigmoid(o) * tanh(c')
      GRU (default, PyTorch nn.GRUCell, gates r z nx nh):
        n = tanh(nx + sigmoid(r) * nh),  h' = n + sigmoid(z) * (h - n)
        nx = x W_in + b_in and nh = h W_hn + b_hn are separate gates: the GEMM
        weight is [[W_ir W_hr] [W_iz W_hz] [W_in 0] [0 W_hn]] on [x | h]
        (biases b_ir + b_hr, b_iz + b_hz, b_in, b_hn), so the call is the
        same 4 H wide GEMM as the LSTM's.
      DreamerV3 GRU (dreamer, danijar/dreamerv3 RSSM, gates reset cand update):
        h' = h + u * (tanh(sigmoid(reset) * cand) - h),
        u = sigmoid(update + update_bias), update_bias = -1.
        The 2023 cell normalizes the 3 H pre-activations with LayerNorm
        (Linear norm='layer', eps 1e-3) before the split: that is
        kernels/normalize/layernorm_rows between the GEMM and this kernel.

    LAYOUT (token-major, units in the lanes; ht = ceil(hidden / 128), tile
    u = b * ht + j is units 128 j .. of sample b)
      gates  ["batch", "128 ng ht"], ng = 4 (lstm, gru) or 3 (dreamer),
             TILE-INTERLEAVED: row ng u + q is gate q of tile u. The host
             permutes the GEMM weight's output rows into this order once
             (reference.gate_rows): gemm_tm's y row t ct_out + ot is then
             exactly it, with gate q of unit 128 j + l at output feature
             (ng j + q) 128 + l. Unit lanes past hidden are zero rows of W.
      c, h   ["batch", "hidden"]: row u (c: lstm; h: gru / dreamer).
      c_out, h_out  the same layout; padding lanes stay 0 (zero gates give
             c' = h' = 0 there).
      act    5 scratch rows: the activated gates go out through ACTIVATE
             (the only way to apply sigmoid / tanh) and come straight back.
      ones   1 row of 1.0 (dreamer: update_bias * ones, R_CYCLIC slot 3).

    SLOT FLOOR, a tile. LOAD binds: every activation is a store and a
    reload, every product needs both operands loaded.
      LSTM    10 loads: i f g o, c, sigmoid(i) tanh(g) sigmoid(f)
              sigmoid(o), tanh(c'). MULT 7 + the tanh(c') word (it stores
              R_ACC = c' a second time, so it may not touch R_ACC).
      GRU      8 loads: r z nx nh, h, sigmoid(r) sigmoid(z) n. MULT 7.
      Dreamer  7 loads: reset cand update, h, sigmoid(reset) u tc. MULT 7
              (the update_bias add included): every slot of the loop busy.
    The loops run AT the floor: modulo-scheduled, II = 10 / 8 / 7 words a
    tile, two tiles in flight (stage 0 of tile k with stage 1 of tile k - 1),
    a prologue (stage 0 of tile 0) and an epilogue (stage 1 of the last).
    CYCLES = 5 setup words (dreamer: 4 + its own) + II tiles + E, E = 6 /
    5 / 5 epilogue words (the last one HALTs), tiles = batch * ht:
    LSTM 10 T + 11, GRU 8 T + 10, Dreamer 7 T + 10 (test_rnn_cell_tm pins
    them).

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]): CR2 gates, CR3 c |
    h, CR4 h_out, CR5 c_out | no_c (placeholder), CR6 act, CR7 ones, CR8
    tiles - 1, CR9 lstm, CR10 dreamer, CR11 update_bias (MULT constant),
    CR15.L default DS; QF CR0.L (FP32 ignores it).
    Word rules: LR and COND read LRs at cycle start, LOAD / MULT operands /
    AAQ after the word's LR writes; MULT reads R0 R1 R_CYCLIC at cycle
    start, so every operand is loaded at least one word ahead; a load in the
    word that reads the register is fine (it lands after the read).
========================================================================== -#}
{%- if lstm and dreamer %}
    lstm_and_dreamer_are_exclusive ;;   {#- refused: the cells are one or the other -#}
{%- endif %}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set GATES = "CR2" %}                {#- gates | gates3 -#}
{%- set ST = "CR3" %}                    {#- c (lstm) | h (gru, dreamer) -#}
{%- set HOUT = cr.h_out %}
{%- set COUT = "CR5" %}                  {#- c_out | no_c -#}
{%- set ACT = cr.act %}
{%- set ZERO = "LR0" %}                  {#- 0: R0, slot 0, act row 0, mask shift -#}
{%- set S128 = "LR1" %}                  {#- 128: R1, slot 1 -#}
{%- set S256 = "LR2" %}                  {#- slot 2 -#}
{%- set S384 = "LR3" %}                  {#- slot 3 (ones) -#}
{%- set A1 = "LR4" %}{%- set A2 = "LR5" %}{%- set A3 = "LR6" %}{%- set A4 = "LR7" %}
{%- set u = "LR8" %}                     {#- stage-0 tile (c / h load) -#}
{%- set uo = "LR9" %}                    {#- stage-1 tile (c_out / h_out store) -#}
{%- set ga = "LR10" %}                   {#- gate row: ng u + q -#}
{%- set M = DS ~ " " ~ QF %}
{%- macro pass(src, slot) -%}
{%- if src == "R" -%}MULT.VE {{ slot }} CR1 0 {{ ZERO }} {{ M }}{%- else -%}MULT.RC.VE {{ slot }} CR1 0 {{ ZERO }} {{ M }}{%- endif -%}
{%- endmacro %}

{#- A loop body: II words, each a list of [stage, slot text]; stage 9 = the
    pointer LR ops (every copy), 0 / 1 = the tile's stage. -#}
{%- macro emit(body, stages, upto, cond_last, label) %}
{%- if label %}
{{ label }}:
{%- endif %}
{%- for word in body[:upto] %}
{%- set items = [] %}
{%- for it in word %}{%- if it[0] == 9 or it[0] in stages %}{%- set _ = items.append(it[1]) %}{%- endif %}{%- endfor %}
{%- if loop.last and cond_last %}{%- set _ = items.append(cond_last) %}{%- endif %}
    {{ items | join(" ; ") if items else "NOP" }} ;;
{%- endfor %}
{%- endmacro %}

{#- LSTM, II 10. Gate rows i 0, f 1, g 2, o 3; act rows si 0, tg 1, sf 2,
    so 3, tc 4. R0: i (t0-3) g (3-4) o (6-7) c (7-9); R1: f (1-2) tg (8-10)
    tc (12-15); slot 0: si (4-10); slot 1: sf (5-9) so (9-15). -#}
{%- set lstm = [
  [[9, "INC " ~ u ~ " 1"], [9, "INC " ~ uo ~ " 1"], [9, "INC " ~ ga ~ " 1"], [0, "LD.MULT R0 " ~ ga ~ " " ~ GATES],
   [1, "MULT.RC.VV " ~ ZERO ~ " R1 0 " ~ ZERO ~ " " ~ M], [1, "ACC.ADD"], [1, "ACTIVATE.EXACT identity " ~ DS ~ " " ~ COUT ~ " " ~ uo]],
  [[9, "INC " ~ ga ~ " 1"], [0, "LD.MULT R1 " ~ ga ~ " " ~ GATES], [1, "ACTIVATE.EXACT tanh " ~ DS ~ " " ~ ACT ~ " " ~ A4]],
  [[1, "LD.MULT R1 " ~ A4 ~ " " ~ ACT], [0, pass("R", S128)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ A2]],
  [[9, "INC " ~ ga ~ " 1"], [0, "LD.MULT R0 " ~ ga ~ " " ~ GATES], [0, pass("R", ZERO)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ ZERO]],
  [[0, "LD.MULT.CYCLIC " ~ ZERO ~ " " ~ ACT ~ " " ~ ZERO], [0, pass("R", ZERO)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT tanh " ~ DS ~ " " ~ ACT ~ " " ~ A1]],
  [[0, "LD.MULT.CYCLIC " ~ A2 ~ " " ~ ACT ~ " " ~ S128], [1, "MULT.RC.VV " ~ S128 ~ " R1 0 " ~ ZERO ~ " " ~ M], [1, "ACC.ADD.FIRST"], [1, "ACTIVATE.EXACT identity " ~ DS ~ " " ~ HOUT ~ " " ~ uo]],
  [[9, "INC " ~ ga ~ " 1"], [0, "LD.MULT R0 " ~ ga ~ " " ~ GATES]],
  [[0, "LD.MULT R0 " ~ u ~ " " ~ ST], [0, pass("R", ZERO)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ A3]],
  [[0, "LD.MULT R1 " ~ A1 ~ " " ~ ACT]],
  [[0, "LD.MULT.CYCLIC " ~ A3 ~ " " ~ ACT ~ " " ~ S128], [0, "MULT.RC.VV " ~ S128 ~ " R0 0 " ~ ZERO ~ " " ~ M], [0, "ACC.ADD.FIRST"]],
] %}

{#- GRU, II 8. Gate rows r 0, z 1, nx 2, nh 3; act rows sr 0, sz 1, tn 2.
    R1: r (0-1) nh (7-8) tn (9-12); R0: h (4-11); slot 0: sz (6-12);
    slot 1: nx (2-7); slot 2: z (3-5) sr (5-8). -#}
{%- set gru = [
  [[9, "INC " ~ u ~ " 1"], [9, "INC " ~ uo ~ " 1"], [9, "INC " ~ ga ~ " 1"], [0, "LD.MULT R1 " ~ ga ~ " " ~ GATES],
   [1, "MULT.RC.VV " ~ S256 ~ " R1 0 " ~ ZERO ~ " " ~ M], [1, "ACC.ADD"], [1, "ACTIVATE.EXACT tanh " ~ DS ~ " " ~ ACT ~ " " ~ A2]],
  [[1, "LD.MULT R1 " ~ A2 ~ " " ~ ACT], [0, pass("R", S128)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ ZERO]],
  [[9, "INC " ~ ga ~ " 2"], [0, "LD.MULT.CYCLIC " ~ ga ~ " " ~ GATES ~ " " ~ S128], [1, pass("R", S128)], [1, "ACC.ADD.FIRST"]],
  [[9, "DEC " ~ ga ~ " 1"], [0, "LD.MULT.CYCLIC " ~ ga ~ " " ~ GATES ~ " " ~ S256], [1, "MULT.RC.VV " ~ ZERO ~ " R0 0 " ~ ZERO ~ " " ~ M], [1, "ACC.ADD"]],
  [[0, "LD.MULT R0 " ~ u ~ " " ~ ST], [1, "MULT.RC.VV " ~ ZERO ~ " R1 0 " ~ ZERO ~ " " ~ M], [1, "ACC.SUB"], [1, "ACTIVATE.EXACT identity " ~ DS ~ " " ~ HOUT ~ " " ~ uo]],
  [[0, "LD.MULT.CYCLIC " ~ ZERO ~ " " ~ ACT ~ " " ~ S256], [0, pass("C", S256)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ A1]],
  [[0, "LD.MULT.CYCLIC " ~ A1 ~ " " ~ ACT ~ " " ~ ZERO]],
  [[9, "INC " ~ ga ~ " 2"], [0, "LD.MULT R1 " ~ ga ~ " " ~ GATES], [0, pass("C", S128)], [0, "ACC.ADD.FIRST"]],
] %}

{#- DreamerV3, II 7. Gate rows reset 0, cand 1, update 2; act rows sr 0,
    su 1, tc 2. R0: reset (0-1) update (3-5) sr (5-7); R1: su (9-11);
    slot 0: h (6-11); slot 1: cand (4-7) tc (8-10); slot 3: ones. -#}
{%- set dreamer = [
  [[9, "INC " ~ u ~ " 1"], [9, "INC " ~ uo ~ " 1"], [9, "INC " ~ ga ~ " 2"], [0, "LD.MULT R0 " ~ ga ~ " " ~ GATES],
   [1, "MULT.RC.VV " ~ S128 ~ " R0 0 " ~ ZERO ~ " " ~ M], [1, "ACC.ADD.FIRST"], [1, "ACTIVATE.EXACT tanh " ~ DS ~ " " ~ ACT ~ " " ~ A2]],
  [[1, "LD.MULT.CYCLIC " ~ A2 ~ " " ~ ACT ~ " " ~ S128], [0, pass("R", ZERO)], [0, "ACC.ADD.FIRST"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ ZERO]],
  [[1, "LD.MULT R1 " ~ A1 ~ " " ~ ACT], [1, pass("C", ZERO)], [1, "ACC.ADD.FIRST"]],
  [[9, "INC " ~ ga ~ " 2"], [0, "LD.MULT R0 " ~ ga ~ " " ~ GATES], [1, "MULT.RC.VV " ~ S128 ~ " R1 0 " ~ ZERO ~ " " ~ M], [1, "ACC.ADD"]],
  [[9, "DEC " ~ ga ~ " 1"], [0, "LD.MULT.CYCLIC " ~ ga ~ " " ~ GATES ~ " " ~ S128], [1, "MULT.RC.VV " ~ ZERO ~ " R1 0 " ~ ZERO ~ " " ~ M], [1, "ACC.SUB"], [1, "ACTIVATE.EXACT identity " ~ DS ~ " " ~ HOUT ~ " " ~ uo]],
  [[0, "LD.MULT R0 " ~ ZERO ~ " " ~ ACT], [0, pass("R", ZERO)], [0, "ACC.ADD.FIRST"]],
  [[0, "LD.MULT.CYCLIC " ~ u ~ " " ~ ST ~ " " ~ ZERO], [0, "MULT.RC.VE " ~ S384 ~ " " ~ cr.update_bias ~ " 0 " ~ ZERO ~ " " ~ M], [0, "ACC.ADD"], [0, "ACTIVATE.EXACT sigmoid " ~ DS ~ " " ~ ACT ~ " " ~ A1]],
] %}

    SET {{ ZERO }} CR0 ; SET {{ S128 }} CR0 ; SET {{ A1 }} CR1 ;;
    INC {{ S128 }} 128 ; SET {{ A2 }} CR1 ; SET {{ ga }} CR0 ;;
    ADD {{ S256 }} {{ S128 }} {{ S128 }} ; INC {{ A2 }} 1 ; DEC {{ ga }} 1 ;;
    ADD {{ S384 }} {{ S256 }} {{ S128 }} ; ADD {{ A3 }} {{ A2 }} CR1 ; ADD {{ A4 }} {{ A2 }} {{ A2 }} ;
    BNZ {{ cr.dreamer }} dreamer_go ;;
    ADD {{ u }} {{ ga }} CR0 ; SUB {{ uo }} {{ ga }} CR1 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.ones }} {{ S384 }} ; BNZ {{ cr.lstm }} lstm_go ;;
{#- GRU falls through (the ones row is loaded in every cell: one walk of every table) -#}
{{ emit(gru, [0], 8, "BGE.S " ~ u ~ " " ~ cr.tm1 ~ " gru_epi", "") }}
{{ emit(gru, [0, 1], 8, "BLT.S " ~ u ~ " " ~ cr.tm1 ~ " gru_loop", "gru_loop") }}
{{ emit(gru, [1], 5, "HALT", "gru_epi") }}
dreamer_go:
    DEC {{ ga }} 1 ; ADD {{ u }} {{ ga }} CR0 ; SUB {{ uo }} {{ ga }} CR1 ;
    LD.MULT.CYCLIC {{ ZERO }} {{ cr.ones }} {{ S384 }} ;;
{{ emit(dreamer, [0], 7, "BGE.S " ~ u ~ " " ~ cr.tm1 ~ " dreamer_epi", "") }}
{{ emit(dreamer, [0, 1], 7, "BLT.S " ~ u ~ " " ~ cr.tm1 ~ " dreamer_loop", "dreamer_loop") }}
{{ emit(dreamer, [1], 5, "HALT", "dreamer_epi") }}
lstm_go:
{{ emit(lstm, [0], 10, "BGE.S " ~ u ~ " " ~ cr.tm1 ~ " lstm_epi", "") }}
{{ emit(lstm, [0, 1], 10, "BLT.S " ~ u ~ " " ~ cr.tm1 ~ " lstm_loop", "lstm_loop") }}
{{ emit(lstm, [1], 6, "HALT", "lstm_epi") }}
