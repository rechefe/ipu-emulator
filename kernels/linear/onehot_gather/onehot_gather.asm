{#- ==========================================================================
    onehot_gather.asm -- x[t, v] = relu(1 - (v - idx[t])^2): the exact
    one-hot of on-chip indices (float, integer valued) over V classes, FP32

    The selection step of a gather whose indices live in XMEM (argmax ids,
    categorical latents, action bins): the ISA moves no data into an LR or
    a CR, so such an index cannot address a row. The rows are selected by
    a GEMM instead: gemm_tm with x = this one-hot [tokens, V] and w = the
    table transposed [D, V] gives table[idx], O(V D / 128) a token, so it
    pays only for small tables (V <= about 512: DreamerV3's 32 classes,
    two-hot bins, RT-1's 256 action bins). gemm_tm already does the GEMM;
    this kernel builds the one-hot on chip.

    EXACT. ACC has max, no min, and no activation negates, so 1 - abs(d) (a
    hat, concave) is not reachable from max-of-products; the square is:
    1 - (v - idx)^2 = (1 - v^2) + 2 v idx - idx^2, three products, every
    partial sum an integer below 2^24 for V <= 2048, so relu (ACTIVATE.
    QUANTIZE, hardware) gives exactly 1 at v = idx and 0 elsewhere. An index
    outside [0, V) gives a zero row; a non-integer one a fractional row.

    LAYOUT (kernel.toml)
      idx     ["tokens"]: one row, index t in lane t (tokens <= 128).
      x       ["tokens", "classes"]: gemm_tm's x, row t cv + j, cv =
              ceil(V / 128), lane = v - 128 j.
      q       (scratch, 1 row) -idx^2, built here.
      consts  (scratch, pack.py) row 2 j: 1 - v^2, row 2 j + 1: 2 v (v =
              128 j + lane), then one zero row (the last prefetch).

    MAPPING. idx -> R0 and R_CYCLIC (squared once into q -> R1). Per class
    tile j: 1 - v^2 into slot 0, 2 v into slot 128; per token three words:
    slot 0 x 1.0 (ACC.ADD.FIRST), slot 128 x R0[t] (+ 2 v idx), MULT.EE
    R1[t] x 1.0 broadcast (- idx^2) with relu at the store.
      CYCLES = 5 + cv (3 tokens + 2)
    pinned by test_onehot_gather.py. DreamerV3 (32 x 32): 103; RT-1 (11
    dims x 256 bins): 75.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 idx, CR3 x, CR4 q, CR5 consts, CR6 (.L cv, .H -cv), CR7 (.L -1,
      .H 127), CR8 (.L 128, .H tokens - 1). DS CR15.L, QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0 / R1 / R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set CV = cr.c_cv ~ ".L" %}
{%- set NCV = cr.c_cv ~ ".H" %}
{%- set M1 = cr.c_t ~ ".L" %}
{%- set C127 = cr.c_t ~ ".H" %}
{%- set C128 = cr.c_n ~ ".L" %}
{%- set NM1 = cr.c_n ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: slot 0, mask shift, row 0 -#}
{%- set c128 = "LR1" %}    {#- slot 128 -#}
{%- set t = "LR2" %}       {#- the token: R0's lane -#}
{%- set tq = "LR3" %}      {#- 128 + t: R1's lane -#}
{%- set sp = "LR4" %}      {#- x's row t cv + j -#}
{%- set cp = "LR5" %}      {#- the consts row -#}
{%- set jb = "LR6" %}      {#- j - cv: the tile, counting up to 0 -#}

    SET {{zero}} CR0 ; SET {{jb}} {{NCV}} ; SET {{cp}} {{M1}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.idx}} {{zero}} ;;
    SET {{c128}} {{C128}} ;
    LD.MULT R0 {{zero}} {{cr.idx}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.q}} {{zero}} ;;
    LD.MULT R1 {{zero}} {{cr.q}} ;;
    SET {{t}} {{M1}} ; SET {{tq}} {{C127}} ; INC {{cp}} 1 ;
    LD.MULT.CYCLIC {{cp}} {{cr.consts}} {{zero}} ;;
tile:
    INC {{cp}} 1 ; SET {{sp}} {{jb}} ; INC {{jb}} 1 ;
    LD.MULT.CYCLIC {{cp}} {{cr.consts}} {{c128}} ;;
token:
    INC {{t}} 1 ; INC {{tq}} 1 ; ADD {{sp}} {{sp}} {{CV}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{c128}} {{t}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;;
    MULT.EE {{tq}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE relu {{DS}} {{QF}} {{cr.x}} {{sp}} ;
    BLT.S {{t}} {{NM1}} token ;;
    SET {{t}} {{M1}} ; SET {{tq}} {{C127}} ; INC {{cp}} 1 ;
    LD.MULT.CYCLIC {{cp}} {{cr.consts}} {{zero}} ;
    BLT.S {{jb}} CR0 tile ;;
    HALT ;;
