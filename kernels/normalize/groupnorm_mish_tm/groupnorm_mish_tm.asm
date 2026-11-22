{#- ==========================================================================
    groupnorm_mish_tm.asm -- time-major y = mish(GroupNorm(x)), then FiLM (y = scale * y + bias) when film, FP32

    The DP3 / Diffusion Policy Conv1dBlock epilogue (GroupNorm(groups), Mish)
    and the ResBlock FiLM after it, in the TIME-MAJOR layout of the DP3 UNet
    chain (channels in the lanes); groupnorm_mish is the channel-major twin.
        mu_g, var_g = mean and biased variance over group g's cpg = channels /
                      groups channels and all T steps (n = cpg * T elements)
        z[t, c] = (x[t, c] - mu_g) * rsqrt(var_g + eps) * gamma[c] + beta[c]
        m       = z * tanh(softplus(z))
        y       = film ? scale[c] * m + bias[c] : m       (scale, not 1 + scale)
    z is computed as x * A + B with A = gamma * inv_g and B = beta - gamma *
    mu_g * inv_g, two lane vectors per 128-channel tile built once per call.

    One binary for every shape and both film values: channels, cpg, tiles and
    T are CR halves, film is a run-time branch; no Jinja touches a shape.

    LAYOUT (a CR holds a table ID; every row offset is an LR):
      x, y     ["T", "channels"]: row t * tiles + j holds channels 128 j ..
               128 j + 127 of step t (lanes past channels are 0 in x).
      gamma, beta, scale, bias   ["channels"], tiles rows, lane = channel % 128.
               scale and bias are bound in every case (one binary), read
               only with film.
      masks    one row per segment (group x tile intersection, channel
               order), R_MASK slot 1 = its lanes, slot 0 = all ones (masks.py).
      buf      scratch, filled with 1/n: rows 0..3 the pipeline's one-row
               rings (softplus, z, tanh, m), 4 = 1/n, 5 = ones, 6 = group
               sums, 7 = mu, 8 = inv, 9 = -mu * inv (lane g), then A (tiles
               rows), B (tiles rows) and the per-tile column sums of x and
               x^2 (2 * tiles rows).

    PASSES (tile-major: tile j outer, step t inner)
      P1  column stats, 2 words per row, no overhead word: per tile one walk
          down the T rows sums x (ACC.ADD), the next sums x^2 (MULT.RC.VS),
          each storing in its last word, which already loads the next walk's
          first row. T = 1 takes a 3-words-a-tile loop instead.
      W1  group sums: AGG.SUM of each segment (MULT by 1 under mask slot 1)
          into lane g (x) and 64 + g (x^2); groups <= 64.
      P3  mu, var + eps (E[x^2] - mu^2, window at element 64), inv = rsqrt,
          -mu * inv, lane g (as groupnorm_mish), 12 words.
      W2  A[j] = SUM over the tile's segments of gamma[j] * inv_g (mask 1).
      W3  B[j] = beta[j] + SUM gamma[j] * (-mu_g * inv_g).
          W1..W3 walk the segments in channel order with a group end and a
          tile end: 2 words a segment (3 in W1) and 2..3 a tile, plus one
          word for the partial last tile. The running sums are stored in
          every segment word (free AAQ slot), so the last store is the tile's.
      E   the elementwise pass, software-pipelined over rows; A (R0) and B
          (R_CYCLIC slot 0) stay resident for a tile.
          plain, II 5 (ACC-bound, MULT 4): x*A, +B -> softplus; hold word
            (R_ACC = z stored for the product); sp*1 -> tanh; th*z -> y.
          film, II 7 (ACC and LOAD bound): as plain, but th*z -> m, then
            m*scale, +bias -> y one row later; scale, bias rows loaded per row.
          Tile change: plain 1 extra word (B), film 2 (A and B). The rings
          are one row each: every value is stored and reloaded inside 2 words.

    CYCLES (measured, kernel.toml [benchmark]; R = T * tiles rows; ~ 7 R
      plain / 9 R film + ~14 a tile + ~80):
                       plain        film
      512  x T16       577  (9.0)   710 (11.1)   a row in brackets, R = 64
      1024 x T8        609  (9.5)   746 (11.7)
      2048 x T4        705 (11.0)   850 (13.3)
      4096 x T4       1345 (10.5)                R = 128
    SLOT FLOOR: the elementwise part has ACC floor 5 (plain) / 7 (film) a row:
      z takes 2 ACC words, it must be stored besides its softplus and only
      one AAQ store fits a word, so R_ACC holds z one more word; tanh and the
      final product are one ACC word each, FiLM adds the scale and bias words.
      The stats are 2 MULT words a row (x and x^2 are two products), so the
      run's floor is 7 / 9 words a row; what is above it is per tile
      (segment walks, tile change), which T = 4 amortises worst.
    PRECISION: E[x^2] - mu^2 and x * A + B are FP32. A constant group
      (var = 0, inv = rsqrt(eps) ~ 316) turns the last-bit error of mu into
      z's error: inside TRANSCENDENT when n = cpg * T is a power of two (1/n
      exact, the constant case), up to ~3e-4 otherwise (DP3 data is not
      constant). Padding lanes (channels past C) get A = B = 0, so z = 0.

    ABI (CR0 = 0, CR1 = 1 hardwired): CR2 x, CR3 y, CR4 gamma, CR5 beta,
      CR6 scale, CR7 bias, CR8 buf, CR9 masks, CR10 = channels (.L) | cpg
      (.H), CR11 = tiles (.L) | T (.H), CR12 film, CR13 eps, CR15 DS (.L) |
      QF (.H). The program sets every LR it reads.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set CH = cr.dims_c ~ ".L" %}     {#- channels -#}
{%- set CPG = cr.dims_c ~ ".H" %}    {#- channels per group -#}
{%- set TL = cr.dims_t ~ ".L" %}     {#- tiles -#}
{%- set TT = cr.dims_t ~ ".H" %}     {#- T -#}
{%- set zero = "LR0" %}   {#- 0: ring row sp, R_CYCLIC slot 0, mask shift -#}
{%- set one = "LR1" %}    {#- 1: ring row z -#}
{%- set two = "LR2" %}    {#- 2: ring row tanh -#}
{%- set three = "LR3" %}  {#- 3: ring row m -#}
{%- set c128 = "LR4" %}
{%- set c256 = "LR5" %}
{%- set c384 = "LR6" %}
{%- set te0 = "LR14" %}   {#- min(128, channels): the first tile's end -#}
{%- set five = "LR15" %}  {#- buf row 5 (ones) -#}
{#- P1 -#}
{%- set js = "LR7" %}{%- set ps = "LR8" %}{%- set pq = "LR9" %}{%- set p = "LR10" %}
{%- set c = "LR11" %}{%- set tm2 = "LR12" %}{%- set jl = "LR13" %}
{#- W1..W3 -#}
{%- set g = "LR7" %}{%- set gh = "LR8" %}{%- set ge = "LR9" %}{%- set te = "LR10" %}
{%- set s = "LR11" %}{%- set j = "LR12" %}{%- set jo = "LR13" %}
{#- P3 -#}
{%- set c64 = "LR7" %}{%- set r = "LR8" %}
{#- E -#}
{%- set xp = "LR7" %}{%- set xq = "LR8" %}{%- set t = "LR9" %}{%- set ns = "LR10" %}
{%- set na = "LR11" %}{%- set nb = "LR12" %}{%- set jp = "LR13" %}{%- set yp = "LR14" %}

{#- ---- constants; te0 = min(128, channels) --------------------------------- -#}
    SET {{zero}} CR0 ; SET {{one}} CR1 ; SET {{c128}} CR0 ;;
    INC {{c128}} 128 ; ADD {{two}} {{one}} {{one}} ; SET {{te0}} CR0 ;;
    ADD {{c256}} {{c128}} {{c128}} ; ADD {{three}} {{two}} {{one}} ; INC {{te0}} 128 ;;
    ADD {{c384}} {{c256}} {{c128}} ; ADD {{five}} {{three}} {{two}} ; BLT.S {{te0}} {{CH}} te0_ok ;;
    SET {{te0}} {{CH}} ;;
te0_ok:
{#- ---- P1: per tile, column sums of x and x^2 -> buf[st0 + j], buf[st0 + tiles + j] -#}
    SET {{js}} CR0 ; SET {{ps}} {{TL}} ; SET {{tm2}} {{TT}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.x}} {{zero}} ;;           {#- slot 0 = x[0, 0] -#}
    ADD {{ps}} {{ps}} {{ps}} ; DEC {{tm2}} 2 ; SET {{jl}} {{TL}} ;;
    INC {{ps}} 10 ; DEC {{jl}} 1 ;;                          {#- ps = st0 = 10 + 2 tiles -#}
    ADD {{pq}} {{ps}} {{TL}} ;;
    DEC {{pq}} 1 ; BEQ {{TT}} {{one}} stats_t1 ;;
stats_tile:
    ADD {{p}} {{js}} {{TL}} ; SET {{c}} CR1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S CR0 {{tm2}} sum_last ;;
sum_mid:
    ADD {{p}} {{p}} {{TL}} ; INC {{c}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{c}} {{tm2}} sum_mid ;;
sum_last:
    SET {{p}} {{js}} ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;                 {#- x[0, j] again -#}
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{ps}} ;;
    ADD {{p}} {{js}} {{TL}} ; SET {{c}} CR1 ; INC {{pq}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S CR0 {{tm2}} sq_last ;;
sq_mid:
    ADD {{p}} {{p}} {{TL}} ; INC {{c}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{c}} {{tm2}} sq_mid ;;
sq_last:
    ADD {{p}} {{js}} CR1 ; ADD {{js}} {{js}} CR1 ; INC {{ps}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;                 {#- x[0, j + 1] -#}
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{pq}} ;
    BLT.S {{js}} {{jl}} stats_tile ;;
    B stats_done ;;
stats_t1:
    LD.MULT.CYCLIC {{js}} {{cr.x}} {{zero}} ;;
    INC {{pq}} 1 ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{ps}} ;;
    ADD {{js}} {{js}} CR1 ; INC {{ps}} 1 ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{pq}} ;
    BLT.S {{js}} {{jl}} stats_t1 ;;
stats_done:
{#- R_ACC = 0 (the AGG seed); buf[5] = exp2(0) = ones -#}
    SET {{g}} CR0 ; SET {{gh}} {{c128}} ; SET {{jo}} {{TL}} ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT exp2 {{DS}} {{cr.buf}} {{five}} ;;

{#- ---- W1: lane g += SUM x, lane 64 + g += SUM x^2 over each segment ------ -#}
    ADD {{jo}} {{jo}} {{jo}} ; DEC {{gh}} 64 ; SET {{ge}} {{CPG}} ;;
    INC {{jo}} 10 ; SET {{te}} {{te0}} ; SET {{s}} CR0 ;;    {#- jo = st0 -#}
    ADD {{j}} {{jo}} {{TL}} ; LD.MASK {{s}} {{cr.masks}} ;;  {#- j = st0 + tiles -#}
    LD.MULT.CYCLIC {{jo}} {{cr.buf}} {{zero}} ;;
    LD.MULT.CYCLIC {{j}} {{cr.buf}} {{c128}} ;;
w1_seg:
    MULT.RC.VE {{zero}} CR1 1 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{g}} {{DS}} ;;
    INC {{s}} 1 ; LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VE {{c128}} CR1 1 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{gh}} {{DS}} ;
    BLT.S {{te}} {{ge}} w1_tile ;;
    INC {{g}} 1 ; INC {{gh}} 1 ; ADD {{ge}} {{ge}} {{CPG}} ;
    BLT.S {{ge}} {{te}} w1_seg ;;
w1_tile:
    INC {{jo}} 1 ; INC {{j}} 1 ; ADD {{te}} {{te}} {{c128}} ;
    LD.MULT.CYCLIC {{jo}} {{cr.buf}} {{zero}} ;
    BGE.S {{te}} {{CH}} w1_done ;;
    LD.MULT.CYCLIC {{j}} {{cr.buf}} {{c128}} ;
    BLT.S {{te}} {{CH}} w1_seg ;;
    SET {{te}} {{CH}} ; B w1_seg ;;
w1_done:

{#- ---- P3: mu, inv = rsqrt(var + eps), nmi = -mu * inv, lane g -------------- -#}
    SET {{c64}} CR0 ; SET {{r}} CR0 ;;
    INC {{c64}} 64 ; INC {{r}} 4 ;;
    LD.MULT R0 {{r}} {{cr.buf}} ;;                            {#- R0 = 1/n -#}
    INC {{r}} 2 ; ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{r}} ;;   {#- buf[6] = sums -#}
    LD.MULT.CYCLIC {{r}} {{cr.buf}} {{zero}} ;;
    LD.MULT.CYCLIC {{r}} {{cr.buf}} {{c128}} ;;
    INC {{r}} 1 ; LD.MULT R1 {{five}} {{cr.buf}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{r}} ;;       {#- buf[7] = mu; R1 = ones -#}
    LD.MULT.CYCLIC {{r}} {{cr.buf}} {{c256}} ;
    MULT.RC.VV {{c64}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;  {#- E[x^2]; slot 2 = mu -#}
    INC {{r}} 1 ; MULT.RC.VS {{c256}} 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;;
    MULT.EE {{c128}} {{cr.eps}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT rsqrt {{DS}} {{cr.buf}} {{r}} ;;          {#- buf[8] = inv -#}
    LD.MULT R0 {{r}} {{cr.buf}} ;;
    INC {{r}} 1 ; MULT.RC.VV {{c256}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{r}} ;;       {#- buf[9] = nmi -#}
    LD.MULT R1 {{r}} {{cr.buf}} ;
    SET {{g}} CR0 ; SET {{s}} CR0 ; SET {{te}} {{te0}} ;;     {#- Ra = [inv | nmi] -#}

{#- ---- W2: A[j] = SUM gamma[j] * inv_g over the tile's segments --------------- -#}
    SET {{ge}} {{CPG}} ; SET {{j}} CR0 ; SET {{jo}} CR0 ; LD.MASK {{s}} {{cr.masks}} ;;
    INC {{jo}} 10 ; LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.EE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
w2_seg:
    INC {{s}} 1 ; LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VE {{zero}} {{g}} 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{jo}} ;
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

{#- ---- W3: B[j] = beta[j] + SUM gamma[j] * nmi_g ----------------------------- -#}
    SET {{gh}} {{c128}} ; SET {{s}} CR0 ; SET {{te}} {{te0}} ;;
    SET {{ge}} {{CPG}} ; SET {{j}} CR0 ; SET {{jo}} {{TL}} ; LD.MASK {{s}} {{cr.masks}} ;;
    INC {{jo}} 10 ; LD.MULT.CYCLIC {{j}} {{cr.beta}} {{c128}} ;;
    LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
w3_seg:
    INC {{s}} 1 ; LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VE {{zero}} {{gh}} 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{jo}} ;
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

{#- ---- E: elementwise, tile-major rows k = (j, t); R0 = A[j], slot 0 = B[j] ---- -#}
    SET {{xp}} CR0 ; SET {{xq}} CR0 ; SET {{t}} {{TT}} ;;
    SET {{ns}} CR1 ; SET {{jp}} CR0 ; SET {{na}} CR0 ;;
    INC {{na}} 10 ; SET {{nb}} {{TL}} ; SET {{yp}} CR0 ;;
    INC {{nb}} 10 ; LD.MULT R0 {{na}} {{cr.buf}} ;;          {#- R0 = A[0] -#}
    LD.MULT.CYCLIC {{nb}} {{cr.buf}} {{zero}} ;;             {#- slot 0 = B[0] -#}
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;
    BEQ {{cr.film}} CR0 p0 ;;                                {#- slot 1 = x row 0 -#}

{#- film, 7 words a row: row k's z, softplus, tanh, th * z = m; row k - 1's
    m * scale + bias -> y. Slot 1 streams x, sp, th; R1 streams m, z. -#}
f0:
    LD.MULT R1 {{three}} {{cr.buf}} ;
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{jp}} {{cr.scale}} {{c256}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT softplus {{DS}} {{cr.buf}} {{zero}} ;;
    LD.MULT.CYCLIC {{zero}} {{cr.buf}} {{c128}} ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{one}} ;;     {#- R_ACC still z -#}
    LD.MULT.CYCLIC {{jp}} {{cr.bias}} {{c384}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT tanh {{DS}} {{cr.buf}} {{two}} ;;
    SUB {{jp}} {{ns}} {{one}} ; LD.MULT.CYCLIC {{two}} {{cr.buf}} {{c128}} ;
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BEQ {{t}} {{one}} fl5 ;;
    DEC {{t}} 1 ; LD.MULT R1 {{one}} {{cr.buf}} ;
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{xq}} ;;
    SET {{xq}} {{xp}} ; ADD {{xp}} {{xp}} {{TL}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;
    MULT.RC.VV {{c128}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{three}} ;
    B f0 ;;
fl5:
    SET {{t}} {{TT}} ; INC {{na}} 1 ; INC {{nb}} 1 ;
    LD.MULT R1 {{one}} {{cr.buf}} ;
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{xq}} ;
    BEQ {{ns}} {{TL}} fe6 ;;
    SET {{xq}} {{xp}} ; SET {{xp}} {{ns}} ; INC {{ns}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;                 {#- x[0, j + 1] -#}
    MULT.RC.VV {{c128}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{three}} ;;
    LD.MULT R0 {{na}} {{cr.buf}} ;;                          {#- A[j + 1] -#}
    LD.MULT.CYCLIC {{nb}} {{cr.buf}} {{zero}} ; B f0 ;;      {#- B[j + 1] -#}
fe6:
    SET {{xq}} {{xp}} ;
    MULT.RC.VV {{c128}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{three}} ;;
    LD.MULT R1 {{three}} {{cr.buf}} ;;
    LD.MULT.CYCLIC {{jp}} {{cr.scale}} {{c256}} ;;
    LD.MULT.CYCLIC {{jp}} {{cr.bias}} {{c384}} ;
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{xq}} ; HALT ;;

{#- plain, 5 words a row: row k's z, softplus, tanh; row k - 1's th * z -> y.
    Slots: 1 = x, 2 = sp, 3 = th; R1 = z. -#}
p0:
    SET {{yp}} {{xq}} ; LD.MULT R1 {{one}} {{cr.buf}} ;
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{two}} {{cr.buf}} {{c384}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT softplus {{DS}} {{cr.buf}} {{zero}} ;
    BEQ {{t}} {{one}} pl2 ;;
    LD.MULT.CYCLIC {{zero}} {{cr.buf}} {{c256}} ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{one}} ;;     {#- R_ACC still z -#}
    DEC {{t}} 1 ; SET {{xq}} {{xp}} ; ADD {{xp}} {{xp}} {{TL}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;
    MULT.RC.VE {{c256}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT tanh {{DS}} {{cr.buf}} {{two}} ;;
    MULT.RC.VV {{c384}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yp}} ; B p0 ;;
pl2:
    INC {{na}} 1 ; INC {{nb}} 1 ;
    LD.MULT.CYCLIC {{zero}} {{cr.buf}} {{c256}} ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{one}} ;
    BEQ {{ns}} {{TL}} pe3 ;;
    SET {{t}} {{TT}} ; SET {{xq}} {{xp}} ; SET {{xp}} {{ns}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;                 {#- x[0, j + 1] -#}
    MULT.RC.VE {{c256}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT tanh {{DS}} {{cr.buf}} {{two}} ;;
    INC {{ns}} 1 ; LD.MULT R0 {{na}} {{cr.buf}} ;            {#- A[j + 1] -#}
    MULT.RC.VV {{c384}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yp}} ;;
    LD.MULT.CYCLIC {{nb}} {{cr.buf}} {{zero}} ; B p0 ;;      {#- B[j + 1] -#}
pe3:
    SET {{xq}} {{xp}} ;
    MULT.RC.VE {{c256}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT tanh {{DS}} {{cr.buf}} {{two}} ;;
    LD.MULT.CYCLIC {{one}} {{cr.buf}} {{c256}} ;             {#- slot 2 = z[k] -#}
    MULT.RC.VV {{c384}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yp}} ;;
    LD.MULT R1 {{two}} {{cr.buf}} ;;                         {#- R1 = tanh[k] -#}
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{xq}} ; HALT ;;
