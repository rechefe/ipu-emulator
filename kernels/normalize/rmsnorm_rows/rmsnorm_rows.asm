{#- ==========================================================================
    rmsnorm_rows.asm -- y = RMSNorm over the features in the lanes (token-major, LlamaRMSNorm), FP32

        y[t, f] = act( x[t, f] * rsqrt( mean_f x[t, f]^2 + eps ) * w[f] )
    act 0 none, 1 relu, 2 mish, 3 silu (DreamerV3: RMSNorm -> SiLU), weight
    mode only: weight = 0 and modulate are act-free (a nonzero act is refused).
    (plain w, not 1 + w; no mean subtraction). weight = 0 drops the w factor
    (y = x * r_t): the host has folded diag(w) into the next GEMM's weights.
    modulate = 1 is pi0.5's adaRMS (openpi gemma.py RMSNorm with a cond):
    y = n * (1 + scale) + shift, ws = [1 + scale | shift] (["2", "features"]:
    the modulation Dense's output with 1 folded into its scale bias), per
    sample, recomputed each flow step; the gate goes to gated_residual_rows.
    (Gemma's static (1 + w) is the weight path with w = 1 + w, host-side.)

    LAYOUT (token-major, as layernorm_rows / gemv_act; T = tiles =
      ceil(features / 128)): x, y ["tokens", "features"], row t * T + j =
      features 128 j .. 128 j + 127 of token t, 0 past features. w
      ["features"]: T rows. consts: row 0 = eps * F, row 1 = sqrt(F) (host
      bytes). work: row 0 = inv' / r of the group in flight, row 1 = H.
    R_CYCLIC: slot 0 streams x, slot 1 holds H, slot 2 = eps * F and slot
    3 = sqrt(F) (resident). R0 = r of the group (lane = token), R1 = w_j.

    GROUPS of up to 128 tokens share one R_ACC: token t of the group owns
    lane t. The first group takes the n0 = tokens - 128 (groups - 1) left
    over (1..128), every later group 128.
      seed   R_ACC = eps * F in every lane                 (1 MULT)
      P1     tile j outer, token t inner: AGG.SUM x[t, j]^2 -> lane t, so
             lane t = S_t = F (ms_t + eps); the last word stores
             inv' = rsqrt(S) (ACTIVATE.QUANTIZE rsqrt) to work[0].
      G      r = inv' * sqrt(F) = rsqrt(ms + eps): reload, MULT, store,
             reload into R0 (3 words, one MULT).
      P2     tile j outer, token t inner, w_j resident in R1:
               weight = 1  A_t: H = x[t, j] * R0[t] -> work[1]
                           B_t: y[t, j] = H * w_j    (H back through slot 1)
               pipelined A_0 L0 (A_1 B_0) .. (A_{n-1} B_{n-2}) B_{n-1}:
               2n + 1 words a tile, every LOAD slot busy (x, H, and w_{j+1}
               in B_{n-1}); one H row suffices (B_{t-1} reloads H_t the
               word after A_t wrote it, before A_{t+1} overwrites it).
               weight = 0  y[t, j] = x[t, j] * R0[t]: one word a row.
    Tile-outer order keeps the per-token scalar a lane index that steps by
    one each word (AGG dest / MULT.RC.VE element), so no lane broadcast and
    no per-token bubble; a tile's last word jumps x back (back = 1 - (n-1) T).
    Every shape is a CR; n == 1 (tokens % 128 == 1) and T == 1 take copies
    of the loops (no Jinja on a shape: one binary).
    ACT (weight = 1): one copy of the weight P2 loops per store function; the
    dispatch rides branch slots that were empty, so every act runs the same
    words: P1's last word -> silu's copy of G and P2 (2 < act), P2's A_0 /
    n == 1's first word -> mish's copy from the next word (act == 2), the
    A_t / L / n == 1 second word -> relu's copy of the B word (act == 1).
    The compares read CR0, CR1 and CR8.H = 2: no LR. mish / silu stores are
    ACTIVATE.EXACT (emulator-only), relu / identity ACTIVATE.QUANTIZE.

    SLOT FLOOR (a group of n tokens): MULT  per row square + 2 (x * r and
      * w: a 3-way product, no ACC multiply) = 3 nT, + seed + r = 3nT + 2;
      LOAD  x twice + H = 3 nT, + w once a tile (T) + inv', r = 3nT + T + 2.
      weight = 0: MULT 2nT + 2, LOAD 2nT + 2.
    CYCLES (pinned by test_rmsnorm_rows.py; G = groups = ceil(tokens / 128)):
      weight 1: 3 tokens T + G (T + 5) + 6     weight 0: 2 tokens T + 5 G + 6
      modulate: 4 tokens T + G (T + 6) + 6 (MULT floor 4 nT + 2 a group:
      the shift add is a MULT, there is no vector add; one word a tile for
      the H reload, one a group to load shift_0); every act costs the same
      (prologue 6; per group the 3 G words, the 2-word header of later groups
      or the final header + HALT, and in weight mode T tile words: the LOAD
      floor + 3 a group.) See kernel.toml [benchmark].

    ABI: CR2 x  CR3 y  CR4 w (weight = 1)  CR5 work  CR6 consts
      CR7 = T | T - 1   CR8 = T - 2 | 2   CR9 = n0 - 1 | 127
      CR10 = back0 | bt0 (1 - (n0 - 1) T | 1 - n0 T)   CR11 = n0 T - 1 | 128 T
      CR12 = mode (0 no w, 1 w, 2 modulate) | act (0 none, 1 relu, 2 mish, 3 silu)   CR13 = backf | btf (n = 128)   CR14 = tokens T - 1
      CR15 = ds(128) | QF. Halves are read sign-extended (SET / COND / ADD).
    Overreads (tables.py): the last tile of each group prefetches w row T
    (G reloads w_0), and tokens = 1 prefetches x row T: one row past each.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set TT = cr.t_tm1 ~ ".L" %}
{%- set TM1 = cr.t_tm1 ~ ".H" %}
{%- set TM2 = cr.tm2_two ~ ".L" %}
{%- set MODE = cr.mode0 if not (weight or modulate) else (cr.mode2 if modulate else cr.mode1) %}   {#- CR12 -#}
{%- set WEIGHT = MODE ~ ".L" %}   {#- 0 no w, 1 w, 2 modulate -#}
{%- if act and (modulate or not weight) %}
    act_needs_weight_mode_without_modulate ;;   {#- refused: no act copy of these paths -#}
{%- endif %}
{%- set ACT = MODE ~ ".H" %}      {#- 0 none, 1 relu, 2 mish, 3 silu -#}
{%- set TWO = cr.tm2_two ~ ".H" %} {#- 2: act == mish; 2 < act: silu -#}
{%- set W = cr.ws if modulate else (cr.w if weight else cr.no_w) %}   {#- the same CR4 every way: one binary -#}
{%- set Z = "LR0" %}      {#- 0: slot 0, row 0, lane 0, mask shift -#}
{%- set ONE = "LR1" %}    {#- 1: the H row, the sqrt(F) row -#}
{%- set S128 = "LR2" %}   {#- slot 1: H -#}
{%- set S256 = "LR3" %}   {#- slot 2: eps * F -#}
{%- set S384 = "LR4" %}   {#- slot 3: sqrt(F); in modulate P2 the shift row (P1 restores 384) -#}
{%- set xp = "LR5" %}     {#- the x row last loaded -#}
{%- set yp = "LR6" %}     {#- the y row stored -#}
{%- set lane = "LR7" %}   {#- token in the group = AGG lane = R0 element -#}
{%- set nm1 = "LR8" %}    {#- n - 1 -#}
{%- set nb = "LR9" %}     {#- n - 3: the token loops' bound -#}
{%- set back = "LR10" %}  {#- 1 - (n - 1) T: last token of tile j -> first of j + 1 -#}
{%- set bt = "LR11" %}    {#- 1 - n T: last row of P1 -> the group's first row -#}
{%- set lre = "LR12" %}   {#- the group's last row (gb + n T - 1) -#}
{%- set j = "LR13" %}     {#- tile -#}
{%- set nback = "LR14" %} {#- the next group's back -#}
{%- set nn = "LR15" %}    {#- the next group's n - 1 -#}

{#- ---- P1 sweep: AGG.SUM x^2 into lane t. body = tokens 0..n-2 of a tile, last
    = token n-1 (lane nm1); the copy with suffix _f is the final tile, whose last
    word stores rsqrt and reloads x[gb, 0] for P2. -#}
{%- macro p1(sfx, final) %}
p1_body{{sfx}}:
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{TT}} ; ADD {{S384}} {{S256}} {{S128}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{lane}} {{DS}} ;
    BLT.S {{lane}} {{nb}} p1_body{{sfx}} ;;
{%- if final %}
p1_last{{sfx}}:
    ADD {{xp}} {{xp}} {{bt}} ; SUB {{lane}} {{Z}} CR1 ; SET {{j}} CR0 ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{nm1}} {{DS}} ;
    ACTIVATE.QUANTIZE rsqrt {{DS}} {{QF}} {{cr.work}} {{Z}} ; BLT.S {{TWO}} {{ACT}} g_s ;;
{%- else %}
p1_last{{sfx}}:
    ADD {{xp}} {{xp}} {{back}} ; SUB {{lane}} {{Z}} CR1 ; INC {{j}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{nm1}} {{DS}} ;
    BLT.S {{j}} {{TM2}} p1_body ;;
{%- endif %}
{%- endmacro %}

{#- ---- the group header (later groups) and HALT, one copy after each P2 exit:
    next group's first row = lre + 1; continue while rows remain. -#}
{%- macro header() %}
    ADD {{xp}} {{lre}} CR1 ; ADD {{lre}} {{lre}} {{cr.lre0_gstep}}.H ; SET {{j}} CR0 ;
    BLT.S {{lre}} {{cr.last_row}} head2 ;;
    HALT ;;
{%- endmacro %}

{#- the modulate paths' header: also eps * F back into slot 2 -#}
{%- macro mheader() %}
    ADD {{xp}} {{lre}} CR1 ; ADD {{lre}} {{lre}} {{cr.lre0_gstep}}.H ; SET {{j}} CR0 ;
    LD.MULT.CYCLIC {{Z}} {{cr.consts}} {{S256}} ;
    BLT.S {{lre}} {{cr.last_row}} head2 ;;
    HALT ;;
{%- endmacro %}

{#- y's store: the hardware ACTIVATE for identity / relu, EXACT for the rest -#}
{%- macro yst(fn) -%}
{%- if fn in ("identity", "relu") -%}
ACTIVATE.QUANTIZE {{fn}} {{DS}} {{QF}} {{cr.y}} {{yp}}
{%- else -%}
ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{yp}}
{%- endif -%}
{%- endmacro %}

{#- ---- P2, weight = 1, n >= 2: 2n + 1 words a tile, one copy per store
    function; identity's (sfx "") carries the mish / relu dispatch. -#}
{%- macro p2w(sfx, fn) %}
p2w_a0{{sfx}}:
    SET {{lane}} CR0 ; ADD {{xp}} {{xp}} {{TT}} ; SUB {{yp}} {{xp}} {{TT}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}}{% if not sfx %} ; BEQ {{ACT}} {{TWO}} p2w_a0b_m{% endif %} ;;
p2w_a0b{{sfx}}:
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;                  {#- H_0 -#}
    BLT.S {{nb}} CR0 p2w_la{{sfx}} ;;
p2w_pa{{sfx}}:
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{TT}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{lane}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}}{% if not sfx %} ; BEQ {{ACT}} CR1 p2w_pb_r{% endif %} ;;
p2w_pb{{sfx}}:
    ADD {{yp}} {{yp}} {{TT}} ; LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    {{ yst(fn) }} ;
    BGE.S {{nb}} {{lane}} p2w_pa{{sfx}} ;;
p2w_la{{sfx}}:
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{back}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{lane}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}}{% if not sfx %} ; BEQ {{ACT}} CR1 p2w_lb_r{% endif %} ;;
p2w_lb{{sfx}}:
    ADD {{yp}} {{yp}} {{TT}} ; LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    {{ yst(fn) }} ;;
    ADD {{yp}} {{yp}} {{TT}} ; INC {{j}} 1 ; SUB {{lane}} {{Z}} CR1 ;
    LD.MULT R1 {{j}} {{W}} ;                                     {#- w_{j+1} -#}
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    {{ yst(fn) }} ;
    BLT.S {{j}} {{TM1}} p2w_a0{{sfx}} ;;
{{- header() }}
{%- endmacro %}

{#- ---- P2, n == 1, weight = 1: A, reload H, B: 3 words a tile ------------ -#}
{%- macro p2w_one(sfx, fn) %}
p2w_one{{sfx}}:
    ADD {{xp}} {{xp}} {{back}} ; SET {{yp}} {{xp}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}}{% if not sfx %} ; BEQ {{ACT}} {{TWO}} p2w_oneb_m{% endif %} ;;
p2w_oneb{{sfx}}:
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}}{% if not sfx %} ; BEQ {{ACT}} CR1 p2w_onec_r{% endif %} ;;
p2w_onec{{sfx}}:
    INC {{j}} 1 ; LD.MULT R1 {{j}} {{W}} ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    {{ yst(fn) }} ;
    BLT.S {{j}} {{TM1}} p2w_one{{sfx}} ;;
{{- header() }}
{%- endmacro %}

{#- ---- prologue: constants, the first group's counts, consts -> slots 2, 3.
    nn / nback hold the NEXT group's n - 1 and back (G sets them to the full
    group's), so head2 serves the first group and every later one. -#}
    SET {{Z}} CR0 ; SET {{ONE}} CR1 ; SET {{S128}} CR0 ;;
    INC {{S128}} 128 ; SET {{xp}} CR0 ; SET {{j}} CR0 ;;
    ADD {{S256}} {{S128}} {{S128}} ; SET {{nn}} {{cr.n0}}.L ; SET {{nback}} {{cr.b0}}.L ;;
    ADD {{S384}} {{S256}} {{S128}} ; SET {{bt}} {{cr.b0}}.H ; SET {{lre}} {{cr.lre0_gstep}}.L ;
    LD.MULT.CYCLIC {{Z}} {{cr.consts}} {{S256}} ;;                 {#- slot 2 = eps * F -#}
    SUB {{lane}} {{Z}} CR1 ; LD.MULT.CYCLIC {{ONE}} {{cr.consts}} {{S384}} ;   {#- slot 3 = sqrt(F) -#}
    BEQ {{nn}} CR0 pro_one ;;
head2:
    SET {{nm1}} {{nn}} ; SUB {{nb}} {{nn}} {{cr.tm2_two}}.H ; SET {{back}} {{nback}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;   {#- seed -#}
    BEQ {{TT}} CR1 p1_body_f ;;
{{- p1("", false) }}
{{- p1("_f", true) }}

{#- ---- G: r = sqrt(F) * inv' -> R0; weight mode also w_0 -> R1 ----------- -#}
    LD.MULT R0 {{Z}} {{cr.work}} ;
    SET {{bt}} {{cr.bfull}}.H ; SET {{nn}} {{cr.n0}}.H ; SET {{nback}} {{cr.bfull}}.L ;
    BNE {{WEIGHT}} CR0 g2w ;;
    MULT.RC.VV {{S384}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{Z}} ;;
    LD.MULT R0 {{Z}} {{cr.work}} ; BEQ {{nm1}} CR0 p2u_one ;;

{#- ---- P2, weight = 0: y = x * R0[t], one word a row ----------------------- -#}
p2u_body:
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{TT}} ; SET {{yp}} {{xp}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{lane}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{lane}} {{nb}} p2u_body ;;
    ADD {{xp}} {{xp}} {{back}} ; SUB {{lane}} {{Z}} CR1 ; SET {{yp}} {{xp}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{nm1}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{xp}} {{lre}} p2u_body ;;
{{- header() }}

{#- ---- G for weight = 1 (w_0 -> R1 in the free LOAD slot) ---------------- -#}
g2w:
    LD.MULT R1 {{Z}} {{W}} ;
    MULT.RC.VV {{S384}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{Z}} ;
    BEQ {{WEIGHT}} {{TWO}} g3m ;;
    LD.MULT R0 {{Z}} {{cr.work}} ; BEQ {{nm1}} CR0 p2w_one ;;

{#- ---- P2, weight = 1: identity's copy dispatches mish / relu ------------- -#}
{{- p2w("", "identity") }}
{{- p2w("_m", "mish") }}
{{- p2w("_r", "relu") }}

{#- ---- n == 1 (the first group only): P1 one word a tile ---------------- -#}
pro_one:
    SET {{nm1}} {{nn}} ; SET {{back}} {{nback}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{TT}} CR1 p1_one_f ;;
p1_one:
    ADD {{xp}} {{xp}} {{back}} ; INC {{j}} 1 ; ADD {{S384}} {{S256}} {{S128}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    BLT.S {{j}} {{TM2}} p1_one ;;
p1_one_f:
    ADD {{xp}} {{xp}} {{bt}} ; SET {{j}} CR0 ; ADD {{S384}} {{S256}} {{S128}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VS {{Z}} 0 {{Z}} {{DS}} {{QF}} ; AGG.SUM {{Z}} {{DS}} ;
    ACTIVATE.QUANTIZE rsqrt {{DS}} {{QF}} {{cr.work}} {{Z}} ; BLT.S {{TWO}} {{ACT}} g_s ;;
    LD.MULT R0 {{Z}} {{cr.work}} ;
    SET {{bt}} {{cr.bfull}}.H ; SET {{nn}} {{cr.n0}}.H ; SET {{nback}} {{cr.bfull}}.L ;
    BNE {{WEIGHT}} CR0 g2w ;;
    MULT.RC.VV {{S384}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{Z}} ;;
    LD.MULT R0 {{Z}} {{cr.work}} ;;

{#- ---- P2, n == 1, weight = 0: one word a tile ------------------------------ -#}
p2u_one:
    ADD {{xp}} {{xp}} {{back}} ; SET {{yp}} {{xp}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{xp}} {{lre}} p2u_one ;;
{{- header() }}

{{- p2w_one("", "identity") }}
{{- p2w_one("_m", "mish") }}
{{- p2w_one("_r", "relu") }}

{#- ---- silu: its own G (weight = 1: no modulate / unweighted exit) and P2 ---- -#}
g_s:
    LD.MULT R0 {{Z}} {{cr.work}} ;
    SET {{bt}} {{cr.bfull}}.H ; SET {{nn}} {{cr.n0}}.H ; SET {{nback}} {{cr.bfull}}.L ;
    B g2w_s ;;
g2w_s:
    LD.MULT R1 {{Z}} {{W}} ;
    MULT.RC.VV {{S384}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{Z}} ;;
    LD.MULT R0 {{Z}} {{cr.work}} ; BEQ {{nm1}} CR0 p2w_one_s ;;
{{- p2w("_s", "silu") }}
{{- p2w_one("_s", "silu") }}

{#- ==== modulate (pi0.5's adaRMS): y = n * (1 + scale) + shift, ws rows 0 .. T-1 =
    1 + scale (the w role, R1), rows T .. 2T - 1 = shift (resident in slot 2,
    its row in LR4; the header puts eps * F back). Per row 3 MULTs after the
    square: A  H = x * r_t -> work[1];  B  R_ACC = shift_j * 1;  C  + H * s1_j,
    store. Words a tile A_0 L0 (A_t B_{t-1} C_{t-1}) .. B_{n-1} C_{n-1}:
    3n + 1, the B words' LOAD slots free, every MULT slot busy but L0's. ==== -#}
g3m:
    LD.MULT R0 {{Z}} {{cr.work}} ;;
    SET {{S384}} {{TT}} ; LD.MULT.CYCLIC {{S384}} {{W}} {{S256}} ;   {#- slot 2 = shift_0 -#}
    BEQ {{nm1}} CR0 p2m_one ;;
p2m_a0:
    SET {{lane}} CR0 ; ADD {{xp}} {{xp}} {{TT}} ; SUB {{yp}} {{xp}} {{TT}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}} ;;
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;                  {#- H_0 -#}
    BLT.S {{nb}} CR0 p2m_la ;;
p2m_pa:
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{TT}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{lane}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}} ;;
    ADD {{yp}} {{yp}} {{TT}} ;
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BGE.S {{nb}} {{lane}} p2m_pa ;;
p2m_la:
    INC {{lane}} 1 ; ADD {{xp}} {{xp}} {{back}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{lane}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}} ;;
    ADD {{yp}} {{yp}} {{TT}} ;
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;;
    ADD {{yp}} {{yp}} {{TT}} ; INC {{j}} 1 ; INC {{S384}} 1 ;
    LD.MULT.CYCLIC {{S384}} {{W}} {{S256}} ;                        {#- shift_{j+1} -#}
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SUB {{lane}} {{Z}} CR1 ; LD.MULT R1 {{j}} {{W}} ;               {#- 1 + scale_{j+1} -#}
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{j}} {{TT}} p2m_a0 ;;
{{- mheader() }}

{#- ---- modulate, n == 1: A, reload H, B, C: 4 words a tile ------------------ -#}
p2m_one:
    ADD {{xp}} {{xp}} {{back}} ; SET {{yp}} {{xp}} ; LD.MULT.CYCLIC {{xp}} {{cr.x}} {{Z}} ;
    MULT.RC.VE {{Z}} {{Z}} 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.work}} {{ONE}} ;;
    LD.MULT.CYCLIC {{ONE}} {{cr.work}} {{S128}} ;;
    INC {{j}} 1 ; INC {{S384}} 1 ; LD.MULT.CYCLIC {{S384}} {{W}} {{S256}} ;
    MULT.RC.VE {{S256}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT R1 {{j}} {{W}} ;
    MULT.RC.VV {{S128}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{j}} {{TT}} p2m_one ;;
{{- mheader() }}
