{#- ==========================================================================
    groupnorm_mish.asm -- y = mish(GroupNorm(x)), then FiLM (y = scale * y + bias) when film, FP32

    DP3 / Diffusion Policy's Conv1dBlock epilogue (GroupNorm(groups) then Mish), and
    the FiLM that the ConditionalResidualBlock1D applies after it:
        mu_g, var_g = mean and biased variance over the cpg = channels / groups
                      channels of group g and all T steps (n = cpg * T elements)
        z[c, t] = (x[c, t] - mu_g) * rsqrt(var_g + eps) * gamma[c] + beta[c]
        m       = z * tanh(softplus(z))
        y       = film ? scale[c] * m + bias[c] : m      (scale, not 1 + scale)

    One binary for every shape and both film values: channels, cpg and film
    are CRs and every loop bound is one of them (no Jinja on a shape).

    LAYOUT (kernel.toml binds every table; a CR holds a table ID):
      x, y        channels rows, row c = channel c, the T steps in lanes 0..T-1;
                  lanes past T hold 0 in x, so they add nothing to a sum (y's
                  are finite and cropped).
      gamma, beta, scale, bias   ceil(channels / 128) rows, channel c at lane
                  c % 128 of row c // 128. scale and bias are passed even
                  without film (ignored): the film branch reads their CRs, and
                  one binary needs them bound in every case.
      aux         9 rows filled with 1/n: row 0 is the 1/n row; the program
                  writes 1 = ones, 2 = gsum, 3 = mu, 4 = inv, 5 = nmi
                  (-mu * inv), 6 = gs, 7 = bs, 8 = beff (the block's FiLM rows).
      nbuf        channels rows: n = (x - mu) * inv, then zs (or z) in place.
      work        128 rows: softplus(z), then tanh of it in place, per block.
    T past 16 wastes lanes (one channel per row): packing 128 / T channels a
    row is future work.

    STAGES (MULT is the busy slot everywhere; words per channel row):
      S0  R_ACC = x[0] * 0 (the AGG seed: no register is read unloaded),
          aux[1] = exp2(0) = ones in the same word.
      S1  stats, 2/row: AGG.SUM of x (MULT by CR1) into lane g and of x^2
          (MULT.RC.VS) into lane 64 + g; groups <= 64. AGG reduces all 128
          lanes: the padding lanes are 0. Then gsum = R_ACC.
      S2  per-group scalars, lane-wise over the G lanes (12 words):
          mu = gsum * 1/n; var + eps = gsum[64 + g] * 1/n - mu^2 + eps (the
          window at element 64 aligns the x^2 sums, eps broadcast by MULT.EE
          from the ones row); inv = rsqrt; nmi = -mu * inv.
          E[x^2] - mu^2 and the sums are FP32: a group whose spread is far
          below its mean loses about 1e-7 * mu^2 / var of its variance, and a
          constant group (var = 0, inv = rsqrt(eps) ~ 316) turns the last-bit
          error of mu into ~3e-5 of z. Both stay inside TRANSCENDENT.
      S3  normalize, 2/row: n[c] = x[c] * inv_g + nmi_g, Ra = [inv | nmi],
          the scalars by element index g and 128 + g (MULT.RC.VE, MULT.EE).
      S1 and S3 run group-major (channel order): an outer word per group
          moves the lanes and the group end on by cpg.
      Per 128-channel block (nb = min(128, channels - base) rows), the one
      run-time branch on film picks the middle:
        film:  P   gs = gamma * scale, bs = beta * scale, beff = bias
                   (lane-wise, 6 words)
               Z1  z = gamma[c] * n + beta[c] -> softplus -> work, 2/row
               Z2  zs = gs[c] * n + bs[c] -> nbuf in place, 2/row
        plain: P   beff = 0 (1 word)
               Z1  as above, and a third word stores z (R_ACC still holds
                   it) over n: zs = z, no Z2, 3/row
        both:  T   work = tanh(work) in place, 1/row
               Y   y = t * zs + beff[c] (MULT.RC.VV t against zs in R0), 2/row
      The per-channel scalars ride Ra by element index (lane i, 128 + i).

    CYCLES (measured): film 11.2 a channel row (5749 at 512 x 16, 22897 at
    2048 x 4), no film 10.1 (5201, 20705); ~ 11 or 10 * channels +
    2 * groups + ~30 a block + ~25. SLOT FLOOR of this dataflow: MULT and
    ACC are the busy slots (LOAD needs 7 a row, AAQ 5, both under it):
      film 11 MULT words a row = 2 stats + 2 normalize + 2 z + 2 zs +
           1 tanh pass + 2 output; the run keeps MULT 98% busy.
      plain 10 ACC words a row: 9 MULT (no zs) + the word in which R_ACC
           holds z for its store; MULT 89% busy.
    The stats (2) cannot shrink: SUM x and SUM x^2 are two products. z must
    exist twice without film (softplus input and the final multiplicand) and
    as z and scale * z with it, since ACTIVATE takes only R_ACC and there is
    no ACC multiply; the tanh pass exists because softplus and tanh are two
    ACTIVATEs.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 x, CR3 y, CR4 gamma, CR5 beta, CR6 scale, CR7 bias, CR8 aux,
      CR9 nbuf, CR10 work, CR11 channels, CR12 cpg, CR13 film (1/0),
      CR14 eps (a MULT constant), CR15 DS (.L, all 128 lanes) and QF (.H).
    The program sets every LR it reads.

    Word rules: LR and COND read LRs at cycle start, every other slot after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start, so each
    loop primes its first row and prefetches the next. Store pointers start
    one before their first row and step in the storing word; loop counters
    are stepped one word before their BLT.S.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot 0, mask shift, row 0 -#}
{%- set one = "LR1" %}     {#- 1: the aux ones row -#}
{%- set c64 = "LR2" %}     {#- 64 -#}
{%- set c128 = "LR3" %}    {#- 128 -#}
{%- set c256 = "LR4" %}    {#- 256: R_CYCLIC slot 2 -#}
{%- set row = "LR5" %}     {#- load pointer -#}
{%- set wp = "LR6" %}      {#- store pointer -#}
{%- set ga = "LR7" %}      {#- lane / element index (inv_g, gamma[c]); Y: zs pointer -#}
{%- set gb = "LR8" %}      {#- 64 + g, 128 + g, 128 + i -#}
{%- set gend = "LR9" %}    {#- the group's or the block's end channel -#}
{%- set auxr = "LR10" %}   {#- an aux row -#}
{%- set blk = "LR11" %}    {#- block: the gamma .. bias row -#}
{%- set base = "LR12" %}   {#- the block's first channel -#}
{%- set nb = "LR13" %}     {#- the block's rows -#}
{%- set cnt = "LR14" %}    {#- tanh pass counter -#}

{#- ---- S0: constants; R_ACC = 0; aux[1] = ones ------------------------- -#}
    SET {{zero}} CR0 ; SET {{one}} CR1 ; SET {{row}} CR0 ;;
    SET {{c64}} CR0 ; SET {{c128}} CR0 ; SET {{ga}} CR0 ;
    LD.MULT.CYCLIC {{zero}} {{cr.x}} {{zero}} ;;
    INC {{c64}} 64 ; INC {{c128}} 128 ; SET {{gend}} {{cr.cpg}} ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT exp2 {{DS}} {{cr.aux}} {{one}} ;;
    ADD {{gb}} {{c64}} CR0 ; ADD {{c256}} {{c128}} {{c128}} ;;

{#- ---- S1: AGG the group sums: lane g += SUM x, lane 64 + g += SUM x^2 ---- -#}
stats_loop:
    ADD {{row}} {{row}} CR1 ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{ga}} {{DS}} ;;
    LD.MULT.CYCLIC {{row}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{gb}} {{DS}} ;
    BLT.S {{row}} {{gend}} stats_loop ;;
    INC {{ga}} 1 ; INC {{gb}} 1 ; ADD {{gend}} {{gend}} {{cr.cpg}} ;
    BLT.S {{row}} {{cr.channels}} stats_loop ;;

{#- ---- S2: mu, inv = rsqrt(var + eps), nmi = -mu * inv, lane g ---------- -#}
    ADD {{auxr}} {{one}} {{one}} ;
    LD.MULT R0 {{zero}} {{cr.aux}} ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- aux[2] = gsum; R0 = 1/n -#}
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
    SET {{row}} CR0 ; SUB {{wp}} {{zero}} CR1 ; SET {{ga}} CR0 ;;      {#- R0 = inv -#}
    INC {{auxr}} 1 ; ADD {{gb}} {{c128}} CR0 ; SET {{gend}} {{cr.cpg}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.x}} {{zero}} ;
    MULT.RC.VV {{c256}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- aux[5] = nmi; slot 0 = x[0] -#}
    LD.MULT R1 {{auxr}} {{cr.aux}} ;;                        {#- Ra = [inv | nmi] -#}

{#- ---- S3: n[c] = x[c] * inv_g + nmi_g -> nbuf ------------------------- -#}
norm_loop:
    ADD {{row}} {{row}} CR1 ;
    MULT.RC.VE {{zero}} {{ga}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{row}} {{cr.x}} {{zero}} ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.nbuf}} {{wp}} ;
    BLT.S {{row}} {{gend}} norm_loop ;;
    INC {{ga}} 1 ; INC {{gb}} 1 ; ADD {{gend}} {{gend}} {{cr.cpg}} ;
    BLT.S {{row}} {{cr.channels}} norm_loop ;;

    SET {{blk}} CR0 ; SET {{base}} CR0 ;;

{#- ---- per 128-channel block ------------------------------------------- -#}
block_loop:
    ADD {{gend}} {{base}} {{c128}} ;;
    BLT.S {{gend}} {{cr.channels}} block_sized ;;
    SET {{gend}} {{cr.channels}} ;;
block_sized:
    SUB {{nb}} {{gend}} {{base}} ;
    BEQ {{cr.film}} CR0 plain ;;

{#- P: gs, bs, beff -> aux[6..8] (auxr is 5) -#}
    LD.MULT R0 {{blk}} {{cr.scale}} ;;
    LD.MULT.CYCLIC {{blk}} {{cr.gamma}} {{zero}} ;;
    INC {{auxr}} 1 ;
    LD.MULT.CYCLIC {{blk}} {{cr.beta}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- gs = gamma * scale -#}
    INC {{auxr}} 1 ;
    LD.MULT.CYCLIC {{blk}} {{cr.bias}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- bs = beta * scale -#}
    INC {{auxr}} 1 ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- beff = bias -#}

{#- Z1: z = gamma[c] * n + beta[c] -> softplus -> work[i] -#}
    LD.MULT R0 {{blk}} {{cr.gamma}} ;
    ADD {{row}} {{base}} CR0 ; SUB {{ga}} {{zero}} CR1 ; SUB {{gb}} {{c128}} CR1 ;;
    LD.MULT R1 {{blk}} {{cr.beta}} ;;
    LD.MULT.CYCLIC {{row}} {{cr.nbuf}} {{zero}} ;;
z_loop:
    ADD {{row}} {{row}} CR1 ; INC {{ga}} 1 ; INC {{gb}} 1 ;
    MULT.RC.VE {{zero}} {{ga}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{row}} {{cr.nbuf}} {{zero}} ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT softplus {{DS}} {{cr.work}} {{ga}} ;
    BLT.S {{row}} {{gend}} z_loop ;;

{#- Z2: zs = gs[c] * n + bs[c] -> nbuf[c] in place -#}
    DEC {{auxr}} 2 ; ADD {{row}} {{base}} CR0 ; SUB {{ga}} {{zero}} CR1 ;;
    LD.MULT R0 {{auxr}} {{cr.aux}} ;
    SUB {{gb}} {{c128}} CR1 ; SUB {{wp}} {{base}} CR1 ;;
    INC {{auxr}} 1 ;
    LD.MULT R1 {{auxr}} {{cr.aux}} ;;
    LD.MULT.CYCLIC {{row}} {{cr.nbuf}} {{zero}} ;;
zs_loop:
    ADD {{row}} {{row}} CR1 ; INC {{ga}} 1 ; INC {{gb}} 1 ;
    MULT.RC.VE {{zero}} {{ga}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{row}} {{cr.nbuf}} {{zero}} ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.nbuf}} {{wp}} ;
    BLT.S {{row}} {{gend}} zs_loop ;;
    B t_phase ;;

{#- Without film: beff = 0, and Z1 also stores z over n (zs = z, no Z2).
    MULT.EE multiplies an Ra element already loaded (inv or nmi, or beff). -#}
plain:
    INC {{auxr}} 3 ;
    MULT.EE {{c128}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{auxr}} ;;    {#- beff = 0 -#}
    LD.MULT R0 {{blk}} {{cr.gamma}} ;
    ADD {{row}} {{base}} CR0 ; SUB {{ga}} {{zero}} CR1 ; SUB {{gb}} {{c128}} CR1 ;;
    LD.MULT R1 {{blk}} {{cr.beta}} ;
    SUB {{wp}} {{base}} CR1 ; DEC {{auxr}} 1 ;;
    LD.MULT.CYCLIC {{row}} {{cr.nbuf}} {{zero}} ;;
zh_loop:
    ADD {{row}} {{row}} CR1 ; INC {{ga}} 1 ; INC {{gb}} 1 ;
    MULT.RC.VE {{zero}} {{ga}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{wp}} 1 ;
    LD.MULT.CYCLIC {{row}} {{cr.nbuf}} {{zero}} ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT softplus {{DS}} {{cr.work}} {{ga}} ;;
    ACTIVATE.EXACT identity {{DS}} {{cr.nbuf}} {{wp}} ;     {#- R_ACC still holds z -#}
    BLT.S {{row}} {{gend}} zh_loop ;;

t_phase:
{#- T: work[i] = tanh(work[i]) -#}
    SET {{row}} CR0 ; SUB {{wp}} {{zero}} CR1 ; SET {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.work}} {{zero}} ;;
t_loop:
    ADD {{row}} {{row}} CR1 ; INC {{wp}} 1 ; INC {{cnt}} 1 ;
    LD.MULT.CYCLIC {{row}} {{cr.work}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT tanh {{DS}} {{cr.work}} {{wp}} ;
    BLT.S {{cnt}} {{nb}} t_loop ;;

{#- Y: y[c] = t[i] * zs[c] + beff[i] -#}
    INC {{auxr}} 1 ; SET {{row}} CR0 ; SUB {{gb}} {{c128}} CR1 ;
    LD.MULT R1 {{auxr}} {{cr.aux}} ;;                        {#- R1 = beff -#}
    ADD {{ga}} {{base}} CR0 ; SUB {{wp}} {{base}} CR1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.work}} {{zero}} ;;          {#- slot 0 = t[0] -#}
    LD.MULT R0 {{base}} {{cr.nbuf}} ;;                       {#- R0 = zs[base] -#}
y_loop:
    ADD {{row}} {{row}} CR1 ; INC {{gb}} 1 ;
    LD.MULT.CYCLIC {{row}} {{cr.work}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    ADD {{ga}} {{ga}} CR1 ; INC {{wp}} 1 ;
    LD.MULT R0 {{ga}} {{cr.nbuf}} ;
    MULT.EE {{gb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{wp}} ;
    BLT.S {{row}} {{nb}} y_loop ;;

    INC {{blk}} 1 ; ADD {{base}} {{base}} {{c128}} ; DEC {{auxr}} 3 ;
    BLT.S {{gend}} {{cr.channels}} block_loop ;;
    HALT ;;
