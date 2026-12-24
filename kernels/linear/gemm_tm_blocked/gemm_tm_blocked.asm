{#- ==========================================================================
    gemm_tm_blocked.asm -- token-major linear, y[t, o] = act_out(seed[t, o] + SUM_i W[o, i] * x[t, i]), each weight row fetched once a token block, FP32

    gemm_tm's operation (its header has the layouts and the VE / AGG
    mapping) in another loop order. gemm_tm runs a token over all of W, so W
    is read whole again for every token: kept in the banks that is free, but
    from 14 banks of weights up each token streams W from DRAM (SigLIP fc1,
    18,432 rows by 1024 tokens: 2.3 GiB, against 2 MiB of x and 6 MiB of y).

    LOOP NEST: token block (tb tokens) > output tile ot > input block ib (16
    input tiles) > token t > x tile > MAC word. A (ot, ib) stretch of W is at
    most 2048 rows, walked once a token of the block: 3 banks hold it. A token
    block's x, y and residual rows span at most 2048 (tb = 2048 // max(ct_in,
    ct_out)): 3 banks each. W is fetched ceil(tokens / tb) times.

    PARTIAL SUMS: with more than one input block R_ACC is stored after each
    block but the last (ps, a row a token of the block), and seeds the next.
    So a stretch is one of S -> Y (one block), S -> P, P -> P, P -> Y, where S
    is the seed: nothing, the bias, the residual row, or both. Two copies of
    the four: a VE tile (one MULT.RC.VE an input feature) and the AGG tile
    (one MULT.RC.VV + AGG.SUM an output of a part-empty last tile).

    A TOKEN of a stretch (nb MAC words over cb x tiles):
      W1  no residual: x tile 0 to R0, R_ACC = seed (bias in R1; or 0)
          else: the residual (or partial) row loaded; with a bias, R_ACC = bias
      W2  (else) x tile 0 to R0, R_ACC = / += that row
      full / rel / last: the MAC words, a word an x tile reload
      LM  the last MAC word: stores R_ACC, loads the stretch's first weight
          row for the next token, steps x and y
    nb + cb words, + 1 where a row is loaded for the seed: LOAD is busy in
    every word (gemm_tm's floor), without gemm_tm's 3 words a token.
    CYCLES (cycles.py, pinned by the kernel's test): the tokens' words, + 4 a
    tile, + 2 an input block past a tile's first (then + 1 a VE tile, - 1 the AGG tile),
    + 2 a token block (+ 1 without an AGG tile), + 6.

    ABI: CR2 x, CR3 w, CR4 b, CR5 r, CR6 y, CR7 ps, CR8 (.L ct_out, .H VE
    tiles), CR9 (.L the last input block's tiles - 1, .H 15), CR10
    (x row steps to the next token, .L from a full block, .H from the last),
    CR11 (.L last x tile's lanes - 3, .H AGG lanes - 2), CR12 (.L AGG lanes -
    3, .H tb - 1), CR13 (.L the last token block's tokens - 1, .H tb ct_in),
    CR14 the last token block's first y row - ct_out, CR15 (.L DS, .H tb
    ct_out). The QF operand is CR0.L (FP32 ignores it). seed and act_out are
    template values (32 short programs); every shape is a CR.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set FN = ["identity", "silu", "gelu_tanh", "relu", "gelu", "relu6", "elu", "tanh"][act_out] %}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set YADV = "CR15.H" %}
{%- set CTOUT = cr.h_out ~ ".L" %}
{%- set NVE = cr.h_out ~ ".H" %}
{%- set CTL = cr.h_in ~ ".L" %}
{%- set T15 = cr.h_in ~ ".H" %}
{%- set DXF = cr.h_step ~ ".L" %}
{%- set DXL = cr.h_step ~ ".H" %}
{%- set LBL = cr.h_bound ~ ".L" %}
{%- set RFULL = cr.h_bound ~ ".H" %}
{%- set RLAST = cr.h_tok ~ ".L" %}
{%- set TBM1 = cr.h_tok ~ ".H" %}
{%- set TLM1 = cr.h_tail ~ ".L" %}
{%- set XADV = cr.h_tail ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, R0 in Ra -#}
{%- set lane = "LR1" %}    {#- element of the x tile / AGG lane -#}
{%- set wp = "LR2" %}      {#- weight row -#}
{%- set xp = "LR3" %}      {#- x row -#}
{%- set tc = "LR4" %}      {#- x tiles begun; W1: the residual row -#}
{%- set c128 = "LR5" %}    {#- 128: R1 in Ra, R_CYCLIC slot 1 -#}
{%- set ws = "LR6" %}      {#- the stretch's first weight row -#}
{%- set yp = "LR7" %}      {#- y row -#}
{%- set t = "LR8" %}       {#- token of the block = ps row -#}
{%- set tm = "LR9" %}      {#- the block's tokens - 1 -#}
{%- set bo = "LR10" %}     {#- output tile = bias row -#}
{%- set xt = "LR11" %}     {#- the token block's first x row - 1 -#}
{%- set yt = "LR12" %}     {#- its first y row - ct_out -#}
{%- set ib = "LR13" %}     {#- the input block's first x tile + 1 (the last one's: DXL) -#}
{%- set c126 = "LR14" %}
{%- set c125 = "LR15" %}

{#- One stretch over the block's tokens. m: ve / agg; seed: s (the case's) or
    p (ps); to: y or p. Falls through after the last token. #}
{%- macro run(m, seed, to) %}
{%- set k = m ~ "_" ~ seed ~ to %}
{%- set full = c126 if m == "ve" else RFULL %}
{%- set last = (LBL if to == "y" else c125) if m == "ve" else RLAST %}
{%- set tiles = CTL if to == "y" else none %}   {#- none: 16, never one tile -#}
{%- if m == "ve" %}
{%- set mac = "MULT.RC.VE " ~ zero ~ " " ~ lane ~ " 0 " ~ zero ~ " " ~ DS ~ " " ~ QF ~ " ; ACC.ADD" %}
{%- else %}
{%- set mac = "MULT.RC.VV " ~ zero ~ " R0 0 " ~ zero ~ " " ~ DS ~ " " ~ QF ~ " ; AGG.SUM " ~ lane ~ " " ~ DS %}
{%- endif %}
w1_{{k}}:
{%- if seed == "p" %}
    INC {{t}} 1 ; SUB {{lane}} {{zero}} CR1 ; SET {{wp}} {{ws}} ;
    LD.MULT R1 {{t}} {{cr.ps}} ;;
    SET {{tc}} CR1 ; LD.MULT R0 {{xp}} {{cr.x}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST
{%- elif has_residual %}
    ADD {{tc}} {{yp}} {{CTOUT}} ; SUB {{lane}} {{zero}} CR1 ; SET {{wp}} {{ws}} ;
{%- if has_bias %}
    LD.MULT.CYCLIC {{tc}} {{cr.r}} {{c128}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{t}} 1 ; SET {{tc}} CR1 ; LD.MULT R0 {{xp}} {{cr.x}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD
{%- else %}
    LD.MULT R1 {{tc}} {{cr.r}} ;;
    INC {{t}} 1 ; SET {{tc}} CR1 ; LD.MULT R0 {{xp}} {{cr.x}} ;
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST
{%- endif %}
{%- else %}
    INC {{t}} 1 ; SUB {{lane}} {{zero}} CR1 ; SET {{wp}} {{ws}} ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
{%- if has_bias %}
    MULT.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST
{%- else %}
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST
{%- endif %}
{%- endif %}
{%- if tiles %} ;
    BEQ {{tiles}} CR0 last_{{k}}
{%- endif %} ;;
full_{{k}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    {{mac}} ;
    BLT.S {{lane}} {{full}} full_{{k}} ;;
    INC {{xp}} 1 ; SUB {{lane}} {{zero}} CR1 ; INC {{tc}} 1 ;
    LD.MULT R0 {{xp}} {{cr.x}} ;
    BLT.S {{tc}} {{tiles if tiles else T15}} full_{{k}} ;;
last_{{k}}:
    INC {{lane}} 1 ; INC {{wp}} 1 ; SET {{tc}} CR1 ;
    LD.MULT.CYCLIC {{wp}} {{cr.w}} {{zero}} ;
    {{mac}} ;
    BLT.S {{lane}} {{last}} last_{{k}} ;;
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{DXL if to == "y" else DXF}} ; ADD {{yp}} {{yp}} {{CTOUT}} ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;
    {{mac}} ;
    {{ "ACTIVATE.EXACT " ~ FN ~ " " ~ DS ~ " " ~ cr.y ~ " " ~ yp if to == "y" else "ACTIVATE.EXACT identity " ~ DS ~ " " ~ cr.ps ~ " " ~ t }} ;
    BLT.S {{t}} {{tm}} w1_{{k}} ;;
{%- endmacro %}

{#- After a stretch whose sums stay in ps: the next input block's -#}
{%- macro next_block() %}
    ADD {{ws}} {{wp}} CR1 ; INC {{ib}} 16 ; SUB {{t}} {{zero}} CR1 ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;;
    ADD {{xp}} {{xt}} {{ib}} ; ADD {{yp}} {{yt}} {{bo}} ;
{%- endmacro %}
{%- macro tile_runs(m) %}
{{ run(m, "s", "p") }}
{{ next_block() }}
    BEQ {{ib}} {{DXL}} w1_{{m}}_py ;;
{{ run(m, "p", "p") }}
{{ next_block() }}
    BNE {{ib}} {{DXL}} w1_{{m}}_pp ;;
{{ run(m, "p", "y") }}
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{c126}} CR0 ;;
    INC {{c128}} 128 ; INC {{c126}} 126 ; SUB {{yt}} {{zero}} {{CTOUT}} ;;
    SET {{c125}} {{c126}} ; SUB {{xt}} {{zero}} CR1 ; SET {{tc}} CR1 ;;
    DEC {{c125}} 1 ; SET {{tm}} {{TBM1}} ;;
block:
    SET {{ws}} CR0 ; SET {{bo}} CR0 ;
    BLT.S {{yt}} {{cr.yt_last}} tile ;;
    SET {{tm}} {{TLM1}} ;;
{#- an output tile: its first stretch's pointers, weight row and bias; past
    the last one, the next token block -#}
tile:
    SET {{ib}} CR1 ; ADD {{yp}} {{yt}} {{bo}} ; SUB {{t}} {{zero}} CR1 ;
    BGE.S {{bo}} {{CTOUT}} block_end ;;
    ADD {{xp}} {{xt}} CR1 ;
    LD.MULT.CYCLIC {{ws}} {{cr.w}} {{zero}} ;
    BGE.S {{bo}} {{NVE}} tile_agg ;;
{%- set bias = "LD.MULT R1 " ~ bo ~ " " ~ cr.b ~ " ;" if has_bias else "" %}
    {{bias}} BNE {{DXL}} CR1 w1_ve_sp ;;
{{ run("ve", "s", "y") }}
tile_next:
    ADD {{ws}} {{wp}} CR1 ; INC {{bo}} 1 ;
    B tile ;;
{{ tile_runs("ve") }}
    B tile_next ;;
tile_agg:
    {{bias}} BNE {{DXL}} CR1 w1_agg_sp ;;
{{ run("agg", "s", "y") }}
    B block_end ;;
{{ tile_runs("agg") }}
block_end:
    ADD {{yt}} {{yt}} {{YADV}} ; ADD {{xt}} {{xt}} {{XADV}} ;
    BLT.S {{yt}} {{cr.yt_last}} block ;;
    HALT ;;
