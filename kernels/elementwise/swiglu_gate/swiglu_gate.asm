{#- swiglu_gate.asm -- y = gate(g) * u elementwise (silu: the SwiGLU gate of a Llama-style MLP), FP32, 3 cycles per row.

    The middle of the Llama / SmolVLA MLP, down(silu(gate(h)) * up(h)): the
    two GEMMs that produce g and u are not part of this kernel.
    silu(x) = x * sigmoid(x).

    Layout
    - g, u and y are channel-major ["channels", "tokens"]: one XMEM row per
      (channel, 128-token tile), tokens in the lanes, row ch * tiles + t
      (tiles = ceil(tokens / 128)), as layernorm and l2_normalize_channels.
      Padding lanes hold 0 in g and u, so silu(0) * 0 = 0 there (cropped).
    - The op is elementwise, so the program never looks at channels or
      tokens: it walks rows = channels * tiles whole rows (a derived CR), the
      same row index k into g, u and y. One binary serves every shape.
    - sg is a one-row scratch: silu(g[k]) goes out through ACTIVATE (the only
      way to apply silu is the store) and comes straight back in.

    Slot floor
    - silu exists only as ACTIVATE.EXACT, which stores; there is no path from
      R_ACC back to a MULT operand except through XMEM. So each row needs
      three loads: g[k] (into R0, for the silu pass-through), silu(g[k]) (into
      R_CYCLIC) and u[k] (into R1). One LOAD slot per word: floor = 3 words
      per row. MULT needs 2 per row (g x 1.0, silu(g) x u), AAQ 2 per row
      (silu store, y store). Variants do not beat it: sigmoid instead of silu
      makes y a 3-way product g * sigmoid(g) * u, which needs a second
      round trip (4 loads); folding u before the activation is wrong
      (silu(g * u) is not silu(g) * u).
    - The loop below runs at that floor: 3 words per row, every LOAD slot of
      the loop busy.

    Schedule (row k; the MULT words are self-contained: MULT, ACC.ADD.FIRST
    and ACTIVATE in one word, as R_ACC is forwarded to AAQ)
      W0: MULT.VE R0 (= g[k]) x 1.0; ACC.ADD.FIRST; ACTIVATE.EXACT silu -> sg
          LD.MULT R1 <- u[k];        SET k_ptr <- next (= k)
      W1: LD.MULT.CYCLIC slot 0 <- sg (sees W0's store: a word retires
          whole, timing-model.md); ADD next <- k + 1
      W2: MULT.RC.VV R_CYCLIC (= silu(g[k])) x R1 (= u[k]); ACC.ADD.FIRST;
          ACTIVATE.EXACT identity -> y[k]
          LD.MULT R0 <- g[k + 1] (the prefetch for the next W0); BLT.S
    Every MULT operand is loaded at least one word before the MULT that
    reads it (MULT reads R0/R1/R_CYCLIC at cycle start); R0 is reloaded only
    after W0 read it, R1 only after W2 read it.
    LR timing: next advances in W1, so W2's BLT.S (cycle start) sees k + 1
    and W2's prefetch (forwarded) addresses row k + 1. k_ptr is copied from
    next in W0, so W2's ACTIVATE still stores at k. The last W2 prefetches
    row `rows` of g: one row past the region (overhead_rows = 1).

    Cycles: 1 setup word + 3 * rows + HALT = 3 * rows + 2.

    Other gates (gelu, sigmoid, relu, ...) run the same words. GATE 0, a plain
    product, needs no round trip through sg: 2 loads and 1 MULT a row, 2 words
    (u[k]; g[k] x u[k] stored, g[k + 1] loaded), 2 * rows + 2 cycles.

    ABI: CR2 = g, CR3 = u, CR4 = y, CR5 = sg (table IDs), CR6 = rows,
    CR14 = qf (the QF half; FP32 ignores it), CR15.L = default DS ds(128).
    The 1.0 multiplier is the hardwired CR1.
-#}
{%- set ZERO   = "CR0" %}
{%- set ONE    = "CR1" %}
{%- set lr0    = "LR0" %}    {#- const 0: R0 / R_CYCLIC slot 0 index, mask_shift, sg row -#}
{%- set k_ptr  = "LR1" %}    {#- row k: u load, y store -#}
{%- set next   = "LR2" %}    {#- row k + 1: g prefetch, loop counter -#}
{%- set DS     = "CR15.L" %}
{%- set QF     = cr.qf ~ ".L" %}
{%- if gate == 0 %}
    SET {{ lr0 }} {{ ZERO }} ;
    SET {{ next }} {{ ZERO }} ;
    LD.MULT.CYCLIC {{ next }} {{ cr.g }} {{ lr0 }} ;;
row_loop:
    SET {{ k_ptr }} {{ next }} ;
    INC {{ next }} 1 ;
    LD.MULT R1 {{ k_ptr }} {{ cr.u }} ;;
    LD.MULT.CYCLIC {{ next }} {{ cr.g }} {{ lr0 }} ;
    MULT.RC.VV {{ lr0 }} R1 0 {{ lr0 }} {{ DS }} {{ QF }} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ k_ptr }} ;
    BLT.S {{ next }} {{ cr.rows }} row_loop ;;
    HALT ;;
{%- else %}
{%- set FN = {1: "relu", 3: "sigmoid", 4: "tanh", 5: "gelu", 11: "silu", 13: "mish", 14: "gelu_tanh"}[gate] %}
    SET {{ lr0 }} {{ ZERO }} ;
    SET {{ next }} {{ ZERO }} ;
    LD.MULT R0 {{ next }} {{ cr.g }} ;;
row_loop:
    SET {{ k_ptr }} {{ next }} ;
    LD.MULT R1 {{ k_ptr }} {{ cr.u }} ;
    MULT.VE {{ lr0 }} {{ ONE }} 0 {{ lr0 }} {{ DS }} {{ QF }} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT {{ FN }} {{ DS }} {{ cr.sg }} {{ lr0 }} ;;
    ADD {{ next }} {{ next }} {{ ONE }} ;
    LD.MULT.CYCLIC {{ lr0 }} {{ cr.sg }} {{ lr0 }} ;;
    LD.MULT R0 {{ next }} {{ cr.g }} ;
    MULT.RC.VV {{ lr0 }} R1 0 {{ lr0 }} {{ DS }} {{ QF }} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.y }} {{ k_ptr }} ;
    BLT.S {{ next }} {{ cr.rows }} row_loop ;;
    HALT ;;
{%- endif %}
