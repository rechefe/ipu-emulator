{#- ==========================================================================
    layernorm_rows.asm -- y = act(LayerNorm over the features in the lanes), FP32;
    act 0 none, 1 relu, 2 mish (TD-MPC2), 3 silu (HPT), 4 gelu (exact erf
    GELU, error 0 vs erf: ACTIVATE.EXACT gelu, not an approximation)

    One sample per row group, features in the lanes (token-major: DP3's
    obs_encoder final_projection on kernels/linear/gemv_act's y, SigLIP-style
    LN-768 over tokens):
        mu   = mean_f x[b, f]
        var  = mean_f (x[b, f] - mu)^2                       (two passes, biased)
        y    = act((x - mu) * rsqrt(var + eps) * gamma + beta)
    The kernel computes it as
        D    = x - mu                                        (stored, read twice)
        S'   = SUM_f D^2 + eps * F = F * (var + eps)         (AGG, eps*F as seed)
        inv' = rsqrt(S') = rsqrt(var + eps) / sqrt(F)
        G    = D * gs, gs = gamma * sqrt(F)                  (gs built once per call)
        y    = G * inv' + beta
    so no per-sample multiply by 1/F is needed after the variance: sqrt(F)
    rides in gs (sqrt(F) = rsqrt(1/F), one store at setup).

    One binary for every shape and act: tiles, tiles - 1, tiles - 2, batch -
    1 and the tail's DS are CRs, act is a run-time branch (four copies of the
    V-M-Y block, one per store function). The dispatch rides branch slots DG
    leaves free, so every act runs the same words: dg_last's word 1 (act >= 3)
    -> silu's copy of words 2-4, whose word 3 (act 4) -> gelu's word 4; word
    2 -> mish's copy of words 3-4, word 4 -> relu's V or falls into
    identity's (T = 1: dg1 words 1, 2, 3 likewise, silu's word 2 -> gelu's
    word 3; its word 3 falls into relu's). No Jinja touches a shape.

    LAYOUT (a CR holds a table ID; every row offset is an LR; T = tiles =
      ceil(features / 128)):
      x, y     ["batch", "features"]: row b * T + j holds features 128 j ..
               128 j + 127 of sample b, lanes past features 0 (gemv_act's y
               layout, so it chains in place). y also holds G between DG(b)
               and Y(b); Y overwrites it with the result.
      gamma, beta  ["features"], T rows, lane = feature % 128, 0 past F.
      aux      2 rows, filled 1/F: row 0 = 1/F (setup only), then the mu row
               (lane 0 = SUM x); row 1 = sqrt(F) (setup only), then inv' (lane 0).
      epsf     1 row, eps * F.  drows T rows: D of the sample in flight.
      gsr      T rows: gs = gamma * sqrt(F).
    R_CYCLIC: slot 0 (LR0) streams x / D / beta / gs, slot 1 (128) holds D
    (DG) or G (Y), slot 2 (256) eps * F, slot 3 (384) 1/F, resident.

    STAGES, per sample, each tile loop "body x (T - 1) + last word" so every
    word's load fetches what the next word needs (no bubble at a seam):
      M(b)   seed R_ACC = 0, then T words: AGG.SUM x -> lane 0. The last
             stores the mu row (lane 0 = SUM x).
      DG(b)  per tile a, b: x * 1 (FIRST), - (1/F) * SUM x (R1[0]) -> D_j;
             G one tile behind: g = D_{j-1} * gs_{j-1} -> y. 3T + 1 words.
      V(b)   seed R_ACC = eps * F, then T words: AGG.SUM D^2 -> lane 0 (the
             last tile's AGG with the tail DS: D's padding lanes hold -mu);
             the last stores rsqrt -> inv'.
      Y(b)   per tile: G * inv' (R0[0]) FIRST, + beta -> y (identity / relu).
    PIPELINE ACROSS SAMPLES: the order is M(0) DG(0) V(0), then per b >= 1
      M(b) Y(b - 1) DG(b) V(b), and Y(B - 1). M(b)'s words hide V(b - 1)'s
      store -> reload of inv' (its last word loads it) and Y(b - 1) runs on
      while DG(b) waits for nothing: the mu row is loaded by DG's first word,
      which multiplies x * 1, so the store -> reload -> broadcast of both
      per-sample scalars costs no word.

    CYCLES = B (7T + 3) + T + 8 for every act, one fewer when T = 1 (its DG takes a 4-word
      path, its last stub one word); test_layernorm_rows.py pins it.
      Measured (kernel.toml [benchmark]), cycles (a sample) vs LOAD floor 7T + 2:
        B 2    F 64     28    (14.0)   9    DP3 final_projection: setup-bound
        B 64   F 128   648    (10.1)   9
        B 64   F 300  1547    (24.2)  23
        B 64   F 768  2894    (45.2)  44
        B 1024 F 768 46094    (45.0)  44    SigLIP LN-768
        B 16   F 4096 3672   (229.5) 226
    SLOT FLOOR, a tile: MULT 7 = mean 1 (AGG needs MULT_RES) + D 2 (x and
      the mu broadcast: no vector subtract) + D^2 1 + G 1 + y 2 (G * inv',
      + beta: no vector add); LOAD 7 = x twice, D twice, gs, G, beta. Per
      sample LOAD adds the mu row and the inv' row (7T + 2), MULT adds the two
      seeds (7T + 2). The kernel spends 7T + 3: the V seed has no load to give
      (its slot 0 holds D_0) and DG's third word of tile 0 no multiply (G of
      tile -1 does not exist), and the two cannot share a word (V's AGG chain
      must follow its seed). Setup: 6 words + T (gs) + the first sample's
      V-less prologue, and the last sample's Y without an M before it.

    ABI (CR0 = 0, CR1 = 1 hardwired): CR2 x, CR3 y, CR4 gamma, CR5 beta,
      CR6 aux, CR7 epsf, CR8 drows, CR9 gsr, CR10 tiles, CR11 tiles - 1, CR12
      tiles - 2, CR13 batch - 1, CR14 = ds(tail) (.L) | act (.H), CR15 =
      ds(128) (.L) | QF (.H). Stores are ACTIVATE.QUANTIZE (identity, relu,
      rsqrt: the hardware list), FP32 rows in FP32 mode, except y under
      mish / silu: ACTIVATE.EXACT (emulator-only). The program sets every LR
      it reads (LR14 = 2, LR15 = 3: the act compares).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set TAIL = cr.tail_act ~ ".L" %}
{%- set ACT = cr.tail_act ~ ".H" %}       {#- 0 none, 1 relu, 2 mish, 3 silu, 4 gelu -#}
{%- set Z = "LR0" %}      {#- 0: slot 0, lane 0, mu row, mask shift -#}
{%- set ONE = "LR1" %}    {#- 1: the inv' / sqrt(F) row -#}
{%- set S128 = "LR2" %}   {#- slot 1; Ra element 128 = R1[0] -#}
{%- set S256 = "LR3" %}   {#- slot 2: eps * F -#}
{%- set S384 = "LR4" %}   {#- slot 3: 1/F -#}
{%- set pm = "LR5" %}     {#- x row of M -#}
{%- set pd = "LR6" %}     {#- x row of DG -#}
{%- set kc = "LR7" %}     {#- the sample in M / DG / V -#}
{%- set c = "LR8" %}      {#- M's counter -#}
{%- set t = "LR9" %}      {#- tile -#}
{%- set t1 = "LR10" %}    {#- tile - 1 (DG's gs) -#}
{%- set ya = "LR11" %}    {#- DG: the G row stored -#}
{%- set gp = "LR12" %}    {#- Y: the G row loaded -#}
{%- set yp = "LR13" %}    {#- Y: the y row stored -#}
{%- set TWO = "LR14" %}   {#- 2: act == mish -#}
{%- set THREE = "LR15" %} {#- 3: act >= 3 silu / gelu -#}

{#- y's store: the hardware ACTIVATE for identity / relu, EXACT for the rest -#}
{%- macro ystore(fn) -%}
{%- if fn in ("identity", "relu") -%}
ACTIVATE.QUANTIZE {{fn}} {{DS}} {{QF}} {{cr.y}} {{yp}}
{%- else -%}
ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{yp}}
{%- endif -%}
{%- endmacro %}

{#- ---- V(b) M(b + 1) Y(b): one copy per store function (act) --------------------
    V: S' = eps * F + SUM D^2 -> lane 0, rsqrt -> inv' (aux[1]); its last
    word loads G_{b,0} into slot 1 for Y(b). M(b + 1): its seed loads x[b + 1,
    0], its last inv' into R0. Y(b): y_j = G_j * inv' + beta_j. -#}
{%- macro vmy(fn, sfx) %}
v_seed{{sfx}}:
    SET {{t}} CR0 ;
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{cr.tiles}} CR1 v_last{{sfx}} ;;
v_body{{sfx}}:
    INC {{t}} 1 ; LD.MULT.CYCLIC {{t}} {{cr.drows}} {{Z}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    BLT.S {{t}} {{cr.tm2}} v_body{{sfx}} ;;
v_last{{sfx}}:
    INC {{gp}} 1 ; LD.MULT.CYCLIC {{gp}} {{cr.y}} {{S128}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{TAIL}} ;
    ACTIVATE.QUANTIZE rsqrt {{DS}} {{QF}} {{cr.aux}} {{ONE}} ;
    BGE.S {{kc}} {{cr.bm1}} stub{{sfx}} ;;
    INC {{pm}} 1 ; INC {{kc}} 1 ; SET {{c}} CR0 ;
    LD.MULT.CYCLIC {{pm}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{S256}} CR0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{cr.tiles}} CR1 m_last{{sfx}} ;;
m_body{{sfx}}:
    INC {{pm}} 1 ; INC {{c}} 1 ; LD.MULT.CYCLIC {{pm}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    BLT.S {{c}} {{cr.tm2}} m_body{{sfx}} ;;
m_last{{sfx}}:
    SET {{t}} CR0 ; LD.MULT R0 {{ONE}} {{cr.aux}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.aux}} {{Z}} ;
    BEQ {{cr.tiles}} CR1 y_last{{sfx}} ;;
y_body{{sfx}}:
    INC {{yp}} 1 ; LD.MULT.CYCLIC {{t}} {{cr.beta}} {{Z}} ;
    MULT.RC.VE {{S128}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{gp}} 1 ; INC {{t}} 1 ; LD.MULT.CYCLIC {{gp}} {{cr.y}} {{S128}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    {{ ystore(fn) }} ;
    BLT.S {{t}} {{cr.tm2}} y_body{{sfx}} ;;
y_last{{sfx}}:
    INC {{yp}} 1 ; LD.MULT.CYCLIC {{t}} {{cr.beta}} {{Z}} ;
    MULT.RC.VE {{S128}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGT.S {{kc}} {{cr.bm1}} y_halt{{sfx}} ;;
    SUB {{pd}} {{pm}} {{cr.tm1}} ; SET {{t}} CR0 ; SET {{ya}} {{yp}} ;
    LD.MULT.CYCLIC {{pd}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    {{ ystore(fn) }} ; B dg_a0 ;;
y_halt{{sfx}}:
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    {{ ystore(fn) }} ; HALT ;;
stub{{sfx}}:
    INC {{kc}} 1 ; SET {{t}} CR0 ; LD.MULT R0 {{ONE}} {{cr.aux}} ;
    BEQ {{cr.tiles}} CR1 y_last{{sfx}} ;;
    B y_body{{sfx}} ;;
{%- endmacro %}

{#- ---- setup: constants, 1/F -> slot 3, eps*F -> slot 2, sqrt(F) -> R0 ---- -#}
    SET {{Z}} CR0 ; SET {{ONE}} CR1 ; SET {{S128}} CR0 ;;
    INC {{S128}} 128 ; SET {{pm}} CR0 ; SUB {{t}} {{Z}} CR1 ;;
    ADD {{S256}} {{S128}} {{S128}} ; SET {{kc}} CR0 ; SET {{pd}} CR0 ;
    LD.MULT.CYCLIC {{Z}} {{cr.gamma}} {{Z}} ;;                {#- slot 0 = gamma[0] -#}
    ADD {{S384}} {{S256}} {{S128}} ; SUB {{gp}} {{Z}} CR1 ; SUB {{yp}} {{Z}} CR1 ;
    LD.MULT.CYCLIC {{Z}} {{cr.aux}} {{S384}} ;;               {#- slot 3 = 1/F -#}
    SUB {{ya}} {{Z}} CR1 ; SET {{c}} CR0 ; ADD {{TWO}} {{ONE}} {{ONE}} ;
    LD.MULT.CYCLIC {{Z}} {{cr.epsf}} {{S256}} ;
    MULT.RC.VE {{S384}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE rsqrt {{DS}} {{QF}} {{cr.aux}} {{ONE}} ;;   {#- aux[1] = sqrt(F); slot 2 = eps * F -#}
    ADD {{THREE}} {{TWO}} {{ONE}} ; LD.MULT R0 {{ONE}} {{cr.aux}} ; BEQ {{cr.tiles}} CR1 gs_last ;;

{#- ---- gs = gamma * sqrt(F), one word a tile ---------------------------------- -#}
gs_body:
    INC {{t}} 1 ; INC {{c}} 1 ; LD.MULT.CYCLIC {{c}} {{cr.gamma}} {{Z}} ;
    MULT.RC.VV {{Z}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.gsr}} {{t}} ;
    BLT.S {{c}} {{cr.tm2}} gs_body ;;
gs_last:
    INC {{t}} 1 ; SET {{c}} CR0 ; LD.MULT.CYCLIC {{Z}} {{cr.x}} {{Z}} ;   {#- slot 0 = x[0, 0] -#}
    MULT.RC.VV {{Z}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.gsr}} {{t}} ;;

{#- ---- M(0): SUM x -> lane 0 (no Y before it) ------------------------------ -#}
    SET {{t}} CR0 ;
    MULT.RC.VE {{S256}} CR0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{cr.tiles}} CR1 m0_last ;;
m0_body:
    INC {{pm}} 1 ; INC {{c}} 1 ; LD.MULT.CYCLIC {{pm}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    BLT.S {{c}} {{cr.tm2}} m0_body ;;
m0_last:
    LD.MULT.CYCLIC {{pd}} {{cr.x}} {{Z}} ;                     {#- x[0, 0] for DG -#}
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.aux}} {{Z}} ;;

{#- ---- DG(b): D_j = x_j - mu -> drows[j]; G_{j-1} = D_{j-1} * gs_{j-1} -> y ---
    Enter with slot 0 = x[b, 0], pd = its row, t = 0, ya = b * T - 1. -#}
dg_a0:
    LD.MULT R1 {{Z}} {{cr.aux}} ;                              {#- R1 = the mu row -#}
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{cr.tiles}} CR1 dg1_b0 ;;
    INC {{pd}} 1 ; LD.MULT.CYCLIC {{pd}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{S384}} {{S128}} 0 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.drows}} {{Z}} ;;      {#- D_0 -#}
    SUB {{t1}} {{Z}} CR1 ; LD.MULT.CYCLIC {{Z}} {{cr.drows}} {{S128}} ;   {#- slot 1 = D_0 -#}
    BEQ {{cr.tm2}} CR0 dg_last ;;
dg_triple:
    INC {{pd}} 1 ; INC {{t}} 1 ; INC {{t1}} 1 ; LD.MULT.CYCLIC {{pd}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{ya}} 1 ; LD.MULT R0 {{t1}} {{cr.gsr}} ;
    MULT.RC.VE {{S384}} {{S128}} 0 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.drows}} {{t}} ;;
    LD.MULT.CYCLIC {{t}} {{cr.drows}} {{S128}} ;
    MULT.RC.VV {{S128}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{ya}} ;
    BLT.S {{t}} {{cr.tm2}} dg_triple ;;
{#- dg_last's words 2-4 (copied per act after the dispatch, text-identical) -#}
{%- macro dgl_w2() %}
    INC {{ya}} 1 ; LD.MULT R0 {{t1}} {{cr.gsr}} ;
    MULT.RC.VE {{S384}} {{S128}} 0 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.drows}} {{t}} ;
{%- endmacro %}
{%- macro dgl_w3() %}
    LD.MULT R1 {{t}} {{cr.drows}} ;                                         {#- R1 = D_{T-1} -#}
    MULT.RC.VV {{S128}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{ya}} ;
{%- endmacro %}
{%- macro dgl_w4() %}
    INC {{ya}} 1 ; LD.MULT.CYCLIC {{Z}} {{cr.drows}} {{Z}} ;              {#- slot 0 = D_0 for V -#}
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{ya}} ;
{%- endmacro %}
{#- T = 1: D_0, then G_0 = gs_0 * D_0 (R1), 4 words with a_0 -#}
{%- macro dg1_w2() %}
    LD.MULT R1 {{Z}} {{cr.drows}} ;
{%- endmacro %}
{%- macro dg1_w3() %}
    LD.MULT.CYCLIC {{Z}} {{cr.drows}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{ya}} ;
{%- endmacro %}
dg_last:
    INC {{t}} 1 ; INC {{t1}} 1 ; LD.MULT.CYCLIC {{t}} {{cr.gsr}} {{Z}} ;  {#- slot 0 = gs_{T-1} -#}
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{ACT}} {{THREE}} dgl2_s ;;
{{- dgl_w2() }} BEQ {{ACT}} {{TWO}} dgl3_m ;;
{{- dgl_w3() }};
{{- dgl_w4() }} BNE {{ACT}} CR0 v_seed_r ;;
{{- vmy("identity", "") }}
dg1_b0:
    INC {{ya}} 1 ; LD.MULT.CYCLIC {{Z}} {{cr.gsr}} {{Z}} ;
    MULT.RC.VE {{S384}} {{S128}} 0 {{Z}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.drows}} {{Z}} ;
    BGE.S {{ACT}} {{THREE}} dg1_2_s ;;
{{- dg1_w2() }} BEQ {{ACT}} {{TWO}} dg1_3_m ;;
{{- dg1_w3() }} BEQ {{ACT}} CR0 v_seed ;;
{{- vmy("relu", "_r") }}
dgl2_s:
{{- dgl_w2() }};
{{- dgl_w3() }} BNE {{ACT}} {{THREE}} dgl4_g ;;
{{- dgl_w4() }};
{{- vmy("silu", "_s") }}
dgl4_g:
{{- dgl_w4() }};
{{- vmy("gelu", "_g") }}
dgl3_m:
{{- dgl_w3() }};
{{- dgl_w4() }};
{{- vmy("mish", "_m") }}
dg1_2_s:
{{- dg1_w2() }} BNE {{ACT}} {{THREE}} dg1_3_g ;;
{{- dg1_w3() }} B v_seed_s ;;
dg1_3_g:
{{- dg1_w3() }} B v_seed_g ;;
dg1_3_m:
{{- dg1_w3() }} B v_seed_m ;;
