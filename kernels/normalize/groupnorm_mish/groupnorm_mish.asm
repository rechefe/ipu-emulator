{#- ==========================================================================
    groupnorm_mish.asm -- y = mish(GroupNorm(x)), then FiLM (y = scale * y + bias) when film, FP32

    DP3 / Diffusion Policy's Conv1dBlock epilogue (GroupNorm(groups) then Mish), and
    the FiLM that the ConditionalResidualBlock1D applies after it:
        mu_g, var_g = mean and biased variance over the cpg = channels / groups
                      channels of group g and all T steps (n = cpg * T elements)
        z[c, t] = (x[c, t] - mu_g) * rsqrt(var_g + eps) * gamma[c] + beta[c]
        m       = mish(z) = z * tanh(softplus(z))    (one ACTIVATE.EXACT mish)
        y       = film ? scale[c] * m + bias[c] : m      (scale, not 1 + scale)
    z is computed as x * A[c] + B[c] with A = gamma * inv_g and B = beta -
    gamma * mu_g * inv_g, two per-channel vectors built once per call.
    groupnorm_mish_tm is the time-major twin (channels in the lanes).

    One binary for every shape and both film values: channels, cpg and tiles
    are CRs and every loop bound is one of them (no Jinja on a shape).

    LAYOUT (kernel.toml binds every table; a CR holds a table ID):
      x, y        channels rows, row c = channel c, the T steps in lanes 0..T-1;
                  lanes past T hold 0 in x, so they add nothing to a sum (y's
                  are finite and cropped).
      gamma, beta, scale, bias   tiles = ceil(channels / 128) rows, channel c
                  at lane c % 128 of row c // 128. scale and bias are passed
                  even without film (ignored): the film branch reads their
                  CRs, and one binary needs them bound in every case.
      aux         filled with 1/n: row 0 is the 1/n row; the program writes
                  1 = ones, 2 = gsum, 3 = mu, 4 = inv, 5 = nmi (-mu * inv),
                  lane g; then A (tiles rows from 6), B (tiles rows).
      masks       one row per segment (group x 128-channel tile intersection,
                  channel order): R_MASK slot 1 = its lanes, slot 0 = all ones
                  (masks.py).
      work        film only: m = mish(z) of the current 128-channel block.
    T past 16 wastes lanes (one channel per row): packing 128 / T channels a
    row is future work.

    STAGES (words per channel row in brackets):
      S0  R_ACC = x[0] * 0 (the AGG seed: no register is read unloaded),
          aux[1] = exp2(0) = ones in the same word.
      S1  stats [2]: AGG.SUM of x (MULT by CR1) into lane g and of x^2
          (MULT.RC.VS) into lane 64 + g; groups <= 64; one word a group
          moves the lanes on. AGG reduces all 128 lanes: the padding is 0.
      S2  per-group scalars, lane-wise over the G lanes (12 words): mu =
          gsum / n; var + eps = gsum[64 + g] / n - mu^2 + eps (the window at
          element 64 aligns the x^2 sums); inv = rsqrt; nmi = -mu * inv.
      W2  A[j] = SUM over the tile's segments of gamma[j] * inv_g (mask 1).
      W3  B[j] = beta[j] + SUM gamma[j] * nmi_g. W2 and W3 walk the segments
          in channel order with a group end and a tile end: 2 words a
          segment and 2..3 a tile (groupnorm_mish_tm's walks).
      E   per 128-channel block, Ra = [A | B] of the block, the scalars by
          element index i and 128 + i (MULT.RC.VE, MULT.EE):
          plain [2]: x * A[i], + B[i] -> mish -> y; 3 words a block.
          film [4]: the same into work, then Ra = [scale | bias] and
            m * scale[i] + bias[i] -> y; ~8 words a block.

    CYCLES (measured, kernel.toml [benchmark]; before mish was one
      ACTIVATE: 10.1 / 11.2 a channel):
                       plain          film
      512  x T16       2142  (4.18)   3182  (6.21)   a channel in brackets
      1024 x T8        4218  (4.12)   6298  (6.15)
      2048 x T4        8386  (4.09)  12546  (6.13)
      4096 x T4       16722  (4.08)
      = 24 + 4 C + 3 G + 2 S + 7 tiles + 2 [tiles > 1] + film (2 C + 4 tiles),
      S the group x 128-channel tile segments (test_cycles.py pins it on every
      case); MULT is busy 97-99% of the run at DP3's shapes.
    SLOT FLOOR, MULT words a channel row: plain 4 = 2 stats (SUM x and SUM
      x^2 are two products) + 2 for z (x * A and the + B pass-through: there
      is no vector add); mish is the store of the second. film 6: m goes
      through memory once (ACTIVATE stores, MULT reads registers only) and
      scale * m + bias is two more products. LOAD (2 / 3 a row) and AAQ
      (1 / 2) are under MULT. The run is at the floor but for the per-group,
      per-segment and per-block words above.
    PRECISION: E[x^2] - mu^2 and x * A + B are FP32. A constant group
      (var = 0, inv = rsqrt(eps) ~ 316) turns the last-bit error of mu into
      z's error: 6e-5 at n = 128 (the constant case), up to ~ 3e-4 when
      n is not a power of two (1/n inexact).
      A two-pass variance does not fix it (with var exact the error is the
      same): the mean's rounding, times 316, is the error, and an exact mean
      needs a second pass over x with x - mu formed through R_ACC and
      memory (+2 to 3 MULT words a row, half the run again). DP3 data is not
      constant, and real groups stay far inside TRANSCENDENT.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 y, CR4 gamma, CR5 beta, CR6 scale, CR7 bias, CR8 aux,
      CR9 masks, CR10 work, CR11 channels (.L) | cpg (.H), CR12 tiles,
      CR13 film (1/0), CR14 eps (a MULT constant), CR15 DS (.L) | QF (.H).
    The program sets every LR it reads.

    Word rules: LR and COND read LRs at cycle start, every other slot after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start, so each
    loop primes its first row and prefetches the next. Store pointers start
    one before their first row and step in the storing word; loop counters
    are stepped one word before their BLT.S.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set CH = cr.dims_c ~ ".L" %}   {#- channels -#}
{%- set CPG = cr.dims_c ~ ".H" %}  {#- channels per group -#}
{%- set TL = cr.tiles %}           {#- ceil(channels / 128) -#}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, row 0 -#}
{%- set one = "LR1" %}     {#- 1: the aux ones row -#}
{%- set c64 = "LR2" %}     {#- 64 -#}
{%- set c128 = "LR3" %}    {#- 128 -#}
{%- set c256 = "LR4" %}    {#- 256: R_CYCLIC slot 2 -#}
{%- set te0 = "LR15" %}    {#- min(128, channels): the first tile's end -#}
{#- S0..S2 -#}
{%- set row = "LR5" %}     {#- load pointer -#}
{%- set ga = "LR7" %}      {#- lane g; E: element index i -#}
{%- set gb = "LR8" %}      {#- 64 + g; E: 128 + i -#}
{%- set gend = "LR9" %}    {#- the group's or the block's end channel -#}
{%- set auxr = "LR10" %}   {#- an aux row -#}
{#- W2, W3 -#}
{%- set g = "LR7" %}{%- set gh = "LR8" %}{%- set ge = "LR9" %}{%- set te = "LR10" %}
{%- set s = "LR11" %}{%- set j = "LR12" %}{%- set jo = "LR13" %}
{#- E -#}
{%- set yp = "LR6" %}{%- set pa = "LR10" %}{%- set pb = "LR11" %}{%- set blk = "LR12" %}
{%- set wi = "LR13" %}{%- set base = "LR14" %}{%- set nb = "LR2" %}

{#- ---- S0: constants; R_ACC = 0; aux[1] = ones ------------------------- -#}
    SET {{zero}} CR0 ; SET {{one}} CR1 ; SET {{row}} CR0 ;;
    SET {{c64}} CR0 ; SET {{c128}} CR0 ; SET {{ga}} CR0 ;
    LD.MULT.CYCLIC {{zero}} {{cr.x}} {{zero}} ;;
    INC {{c64}} 64 ; INC {{c128}} 128 ; SET {{gend}} {{CPG}} ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT exp2 {{DS}} {{cr.aux}} {{one}} ;;
    ADD {{gb}} {{c64}} CR0 ; ADD {{c256}} {{c128}} {{c128}} ; SET {{te0}} {{c128}} ;;

{#- ---- S1: AGG the group sums: lane g += SUM x, lane 64 + g += SUM x^2 ---- -#}
stats_loop:
    ADD {{row}} {{row}} CR1 ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{ga}} {{DS}} ;;
    LD.MULT.CYCLIC {{row}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{gb}} {{DS}} ;
    BLT.S {{row}} {{gend}} stats_loop ;;
    INC {{ga}} 1 ; INC {{gb}} 1 ; ADD {{gend}} {{gend}} {{CPG}} ;
    BLT.S {{row}} {{CH}} stats_loop ;;

{#- ---- S2: mu, inv = rsqrt(var + eps), nmi = -mu * inv, lane g ---------- -#}
    ADD {{auxr}} {{one}} {{one}} ;
    LD.MULT R0 {{zero}} {{cr.aux}} ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;
    BLT.S {{te0}} {{CH}} te0_ok ;;                           {#- aux[2] = gsum; R0 = 1/n -#}
    SET {{te0}} {{CH}} ;;
te0_ok:
    LD.MULT.CYCLIC {{auxr}} {{cr.aux}} {{zero}} ;;           {#- slot 0 = gsum -#}
    LD.MULT.CYCLIC {{auxr}} {{cr.aux}} {{c128}} ;;           {#- slot 1 = gsum -#}
    INC {{auxr}} 1 ;
    LD.MULT R1 {{one}} {{cr.aux}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- aux[3] = mu; R1 = ones -#}
    LD.MULT.CYCLIC {{auxr}} {{cr.aux}} {{c256}} ;
    MULT.RC.VV {{c64}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;  {#- SUM x^2 / n; slot 2 = mu -#}
    INC {{auxr}} 1 ;
    MULT.RC.VS {{c256}} 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;;          {#- - mu^2 -#}
    MULT.EE {{c128}} {{cr.eps}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT rsqrt {{DS}} {{cr.aux}} {{auxr}} ;;       {#- aux[4] = inv -#}
    LD.MULT R0 {{auxr}} {{cr.aux}} ;
    SET {{g}} CR0 ; SET {{s}} CR0 ; SET {{j}} CR0 ;;          {#- R0 = inv -#}
    INC {{auxr}} 1 ; SET {{jo}} CR0 ; SET {{ge}} {{CPG}} ;
    LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VV {{c256}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- aux[5] = nmi -#}
    LD.MULT R1 {{auxr}} {{cr.aux}} ; INC {{jo}} 6 ;;          {#- Ra = [inv | nmi] -#}

{#- ---- W2: A[j] = SUM gamma[j] * inv_g over the tile's segments -> aux[6 + j] -#}
    SET {{te}} {{te0}} ; LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.EE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
w2_seg:
    INC {{s}} 1 ; LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VE {{zero}} {{g}} 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{jo}} ;
    BLT.S {{te}} {{ge}} w2_tile ;;
    INC {{g}} 1 ; ADD {{ge}} {{ge}} {{CPG}} ;
    BLT.S {{ge}} {{te}} w2_seg ;;
w2_tile:
    INC {{j}} 1 ; INC {{jo}} 1 ; ADD {{te}} {{te}} {{c128}} ;
    MULT.EE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{te}} {{CH}} w2_done ;;
    LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    BLT.S {{te}} {{CH}} w2_seg ;;
    SET {{te}} {{CH}} ; B w2_seg ;;
w2_done:

{#- ---- W3: B[j] = beta[j] + SUM gamma[j] * nmi_g -> aux[6 + tiles + j] ------- -#}
    SET {{gh}} {{c128}} ; SET {{s}} CR0 ; SET {{te}} {{te0}} ;;
    SET {{ge}} {{CPG}} ; SET {{j}} CR0 ; SET {{jo}} {{TL}} ; LD.MASK {{s}} {{cr.masks}} ;;
    INC {{jo}} 6 ; LD.MULT.CYCLIC {{j}} {{cr.beta}} {{c128}} ;;
    LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
w3_seg:
    INC {{s}} 1 ; LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VE {{zero}} {{gh}} 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{jo}} ;
    BLT.S {{te}} {{ge}} w3_tile ;;
    INC {{gh}} 1 ; ADD {{ge}} {{ge}} {{CPG}} ;
    BLT.S {{ge}} {{te}} w3_seg ;;
w3_tile:
    INC {{j}} 1 ; INC {{jo}} 1 ; ADD {{te}} {{te}} {{c128}} ;
    BGE.S {{te}} {{CH}} w3_done ;;
    LD.MULT.CYCLIC {{j}} {{cr.beta}} {{c128}} ;;
    LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BLT.S {{te}} {{CH}} w3_seg ;;
    SET {{te}} {{CH}} ; B w3_seg ;;
w3_done:

{#- ---- E: per block, Ra = [A | B]; pa / pb = the block's A / B row -------- -#}
    SET {{pa}} CR0 ; SET {{pb}} {{TL}} ; SET {{row}} CR0 ;;
    INC {{pa}} 6 ; INC {{pb}} 6 ; SET {{gend}} {{te0}} ;;
    LD.MULT R0 {{pa}} {{cr.aux}} ;
    SET {{ga}} CR0 ; SUB {{gb}} {{c128}} CR1 ; SET {{blk}} CR0 ;;   {#- R0 = A[0] -#}
    LD.MULT R1 {{pb}} {{cr.aux}} ; SET {{base}} CR0 ;;        {#- R1 = B[0] -#}
    LD.MULT.CYCLIC {{row}} {{cr.x}} {{zero}} ;
    BNE {{cr.film}} CR0 fz_a ;;                              {#- slot 0 = x[0] -#}

{#- z = x[c] * A[i] + B[i] -> mish, 2 words a row; plain stores y[c], film
    work[i] (yp = c or i). The last row's prefetch is the next block's x. -#}
{%- macro z_loop(label, yrow, table) %}
{{label}}:
    SET {{yp}} {{yrow}} ; ADD {{row}} {{row}} CR1 ; INC {{gb}} 1 ;
    LD.MULT.CYCLIC {{row}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{ga}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{ga}} 1 ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT mish {{DS}} {{table}} {{yp}} ;
    BLT.S {{row}} {{gend}} {{label}} ;;
{%- endmacro %}
{{- z_loop("pz_a", row, cr.y) }}
    INC {{pa}} 1 ; INC {{pb}} 1 ; ADD {{gend}} {{gend}} {{c128}} ;
    LD.MULT R0 {{pa}} {{cr.aux}} ;;                          {#- A[b + 1] -#}
    SET {{ga}} CR0 ; SUB {{gb}} {{c128}} CR1 ;
    LD.MULT R1 {{pb}} {{cr.aux}} ;
    BLT.S {{gend}} {{CH}} pz_a ;;                            {#- B[b + 1] -#}
    SET {{gend}} {{CH}} ; BLT.S {{row}} {{CH}} pz_a ;;       {#- the partial last block -#}
    HALT ;;

{#- film: Z into work, then Y: y[c] = m[i] * scale[i] + bias[i], 2 words a row -#}
{{- z_loop("fz_a", ga, cr.work) }}
    SUB {{nb}} {{gend}} {{base}} ; SET {{wi}} CR0 ;
    LD.MULT R0 {{blk}} {{cr.scale}} ;;
    SUB {{yp}} {{base}} CR1 ; SET {{ga}} CR0 ; SUB {{gb}} {{c128}} CR1 ;
    LD.MULT R1 {{blk}} {{cr.bias}} ;;
    LD.MULT.CYCLIC {{wi}} {{cr.work}} {{zero}} ;;            {#- slot 0 = m[0] -#}
fy_a:
    ADD {{wi}} {{wi}} CR1 ; INC {{gb}} 1 ;
    LD.MULT.CYCLIC {{wi}} {{cr.work}} {{zero}} ;
    MULT.RC.VE {{zero}} {{ga}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{ga}} 1 ; INC {{yp}} 1 ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yp}} ;
    BLT.S {{wi}} {{nb}} fy_a ;;
    INC {{pa}} 1 ; INC {{pb}} 1 ; ADD {{gend}} {{gend}} {{c128}} ;
    LD.MULT R0 {{pa}} {{cr.aux}} ;;                          {#- A[b + 1] -#}
    INC {{blk}} 1 ; ADD {{base}} {{base}} {{c128}} ; SET {{ga}} CR0 ;
    LD.MULT R1 {{pb}} {{cr.aux}} ;;                          {#- B[b + 1] -#}
    SUB {{gb}} {{c128}} CR1 ; LD.MULT.CYCLIC {{row}} {{cr.x}} {{zero}} ;
    BLT.S {{gend}} {{CH}} fz_a ;;                            {#- x[base] again -#}
    SET {{gend}} {{CH}} ; BLT.S {{row}} {{CH}} fz_a ;;
    HALT ;;
