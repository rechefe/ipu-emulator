{#- ==========================================================================
    rmsnorm_heads_tm.asm -- y = per-head RMSNorm (QK-norm) of token-major q / k, head_dim 64, FP32

    RDT-1B's q_norm / k_norm (timm RmsNorm over head_dim, learned weight,
    self- and cross-attention): per token t and head h, over d < 64,
        y[t, 64 h + d] = x[t, 64 h + d] * rsqrt(mean_d x^2 + eps) * w[d].
    head_dim 128 / 256 (Qwen3 q_norm / k_norm) need no kernel of their own:
    [tokens, heads * D] IS rmsnorm_rows' [tokens * heads, D] (one head per row
    group), with features = D and w = the norm weight.
    LAYOUT: x, y ["tokens", "heads * 64"], heads even: row i holds heads 2i'
      (lanes 0..63) and 2i' + 1 (64..127); the kernel sees rows = tokens *
      heads / 2 rows. w ["head_dim"]: one row, lanes 0..63. consts: eps * 64,
      8 = sqrt(64) (host bytes); mask: R_MASK slot 1 lanes 0..63, slot 2 64..127.
    SEGMENTED REDUCTION: AGG.SUM reduces a PREFIX of MULT_RES (DS valid 64),
      so the second head of a row is squared through an R_CYCLIC window at
      element 64 (MULT.RC.VS 64 ... ds(64)): 2 MULT + AGG words a row, head
      2i -> lane 2i, 2i + 1 -> lane 2i + 1 of R_ACC: 64 rows (128 heads) a
      group, R_ACC seeded with eps * 64. The last AGG stores inv' = rsqrt(64
      (ms + eps)); ws = w * 8 tiled to both halves (built once) undoes the 64.
    PASS 2, a row: A1 x * R0[2i] (mask slot 1) FIRST; A2 x * R0[2i + 1] (mask
      slot 2) ADD, store H; B (one row behind) H * ws, store y. x alternates
      R_CYCLIC slots 0 / 256 so the next row loads while this one multiplies.
    SLOT FLOOR, a row: MULT 2 (squares: AGG takes a prefix) + 2 (two heads'
      scalars: one MULT.RC.VE takes one scalar) + 1 (* w): 5; LOAD 3. Per
      group the seed, the inv' reload, one x reload and the H drain: 4.
      CYCLES = 5 rows + 4 groups + 8 (setup 7, HALT), groups = ceil(rows / 64);
      test_rmsnorm_heads_tm.py pins it. (head_dim 128 through rmsnorm_rows: 3 a row.)
    ABI: CR2 x  CR3 y  CR4 w  CR5 work  CR6 consts  CR7 mask
      CR8 = 2 n0 - 2 | 126 (loop bounds)  CR9 = n0 | 64 (group rows)  CR10 rows
      CR11 = ds(64)  CR15 = ds(128) | QF. The last group prefetches x row
      rows (one past x).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set D64 = cr.ds64 ~ ".L" %}
{%- set Z = "LR0" %}
{%- set S64 = "LR1" %}    {#- the second head's window -#}
{%- set S128 = "LR2" %}   {#- slot 1: w at setup, then H -#}
{%- set S256 = "LR3" %}   {#- the x slots' toggle step -#}
{%- set S384 = "LR4" %}   {#- slot 3: eps * 64 -#}
{%- set ONE = "LR5" %}    {#- work row 1 (H), consts row 1 -#}
{%- set xp = "LR6" %}
{%- set yp = "LR7" %}
{%- set L = "LR8" %}      {#- R_ACC lane / R0 element: 2 i, 2 i + 1 -#}
{%- set nb = "LR9" %}     {#- 2 n - 2 -#}
{%- set gb = "LR10" %}    {#- the group's first row -#}
{%- set xs = "LR11" %}    {#- the x slot of this row (0 / 256) -#}
{%- set xo = "LR12" %}    {#- the other -#}
{%- set glen = "LR13" %}  {#- n -#}

{#- ---- setup: ws = w * 8 in both halves -> R1 (resident) ------------------ -#}
    SET {{Z}} CR0 ; SET {{ONE}} CR1 ; SET {{S64}} CR0 ;;
    INC {{S64}} 64 ; SET {{S128}} CR0 ; SET {{gb}} CR0 ; LD.MULT R1 {{ONE}} {{cr.consts}} ;;
    INC {{S128}} 128 ; SET {{nb}} {{cr.bounds}}.L ; SET {{glen}} {{cr.glens}}.L ;
    LD.MULT.CYCLIC {{Z}} {{cr.w}} {{S128}} ;;
    ADD {{S256}} {{S128}} {{S128}} ; LD.MASK {{Z}} {{cr.mask}} ;;
    ADD {{S384}} {{S256}} {{S128}} ; LD.MULT.CYCLIC {{Z}} {{cr.consts}} {{S384}} ;
    MULT.RC.VV {{S128}} R1 1 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VV {{S64}} R1 2 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{Z}} ;;
    LD.MULT R1 {{Z}} {{cr.work}} ;;

{#- ---- a group of n rows: seed, pass 1, inv' -> R0, pass 2 ------------------ -#}
seed:
    SET {{xp}} {{gb}} ; SUB {{L}} {{Z}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{S384}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
p1:
    INC {{L}} 1 ; MULT.RC.VS {{Z}} 0 {{Z}} {{D64}} {{QF}} ; AGG.SUM {{L}} {{D64}} ;;
    INC {{L}} 1 ; ADD {{xp}} {{xp}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VS {{S64}} 0 {{Z}} {{D64}} {{QF}} ; AGG.SUM {{L}} {{D64}} ;
    ACTIVATE.QUANTIZE rsqrt {{DS}} {{QF}} {{cr.work}} {{Z}} ;
    BLT.S {{L}} {{nb}} p1 ;;
    LD.MULT R0 {{Z}} {{cr.work}} ; SUB {{L}} {{Z}} CR1 ; SET {{xs}} {{S256}} ; SET {{xo}} CR0 ;;
    SET {{xp}} {{gb}} ; SUB {{yp}} {{gb}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;;
    INC {{L}} 1 ; INC.MODP2 {{xs}} {{S256}} 9 ; INC.MODP2 {{xo}} {{S256}} 9 ;
    MULT.RC.VE {{xs}} {{L}} 1 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{L}} 1 ; ADD {{xp}} {{xp}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{xo}} ;
    MULT.RC.VE {{xs}} {{L}} 2 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}} ;
    BEQ {{nb}} CR0 drain ;;
p2:
    INC {{L}} 1 ; INC.MODP2 {{xs}} {{S256}} 9 ; INC.MODP2 {{xo}} {{S256}} 9 ;
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;                       {#- H_{i-1} -#}
    MULT.RC.VE {{xs}} {{L}} 1 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{L}} 1 ; ADD {{xp}} {{xp}} CR1 ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{xo}} ;
    MULT.RC.VE {{xs}} {{L}} 2 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}} ;;
    ADD {{yp}} {{yp}} CR1 ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{L}} {{nb}} p2 ;;
drain:
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;
    SET {{nb}} {{cr.bounds}}.H ; ADD {{gb}} {{gb}} {{glen}} ; SET {{glen}} {{cr.glens}}.H ;;
    ADD {{yp}} {{yp}} CR1 ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{gb}} {{cr.rows}} seed ;;
    HALT ;;
