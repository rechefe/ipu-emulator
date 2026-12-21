{#- ==========================================================================
    groupnorm_mish_tm.asm -- time-major y = act(GroupNorm(x)), then FiLM (y = scale * y + bias) when film, FP32

    The DP3 / Diffusion Policy Conv1dBlock epilogue (GroupNorm(groups), Mish)
    and the ResBlock FiLM after it, in the TIME-MAJOR layout of the DP3 UNet
    chain (channels in the lanes); groupnorm_mish is the channel-major twin.
        mu_g, var_g = mean and biased variance over group g's cpg = channels /
                      groups channels and all T steps (n = cpg * T elements)
        z[t, c] = (x[t, c] - mu_g) * rsqrt(var_g + eps) * gamma[c] + beta[c]
        m       = act(z): 0 none, 1 relu, 2 mish = z * tanh(softplus(z)) (DP3),
                  3 silu, 4 gelu = z * Phi(z), the exact erf GELU (torch's
                  default, error 0 vs erf GELU: not the tanh or 1.702 sigmoid
                  approximation; one ACTIVATE.EXACT)
        y       = film ? scale[c] * m + bias[c] : m       (scale, not 1 + scale)
    z is computed as x * A + B with A = gamma * inv_g and B = beta - gamma *
    mu_g * inv_g, two lane vectors per 128-channel tile built once per call.

    One binary for every shape, act and film value: channels, cpg, tiles and
    T are CR halves, act and film are run-time branches; no Jinja touches a
    shape. GroupNorm-2D: a pixel-major [H * W, C] map (conv2d_tm's output)
    is this layout with T = H * W (up to 32767; P1 and E are the only
    per-row passes, and the row walks are 32-bit LRs).

    LAYOUT (a CR holds a table ID; every row offset is an LR):
      x, y     ["T", "channels"]: row t * tiles + j holds channels 128 j ..
               128 j + 127 of step t (lanes past channels are 0 in x).
      gamma, beta, scale, bias   ["channels"], tiles rows, lane = channel % 128.
               scale and bias are bound in every case (one binary), read
               only with film.
      masks    one row per segment (group x tile intersection, channel
               order), R_MASK slot 1 = its lanes, slot 0 = all ones (masks.py).
      aux      scratch, filled with 1/n: row 0 the film pipeline's one-row
               m ring (1..3 unused), 4 = 1/n, 5 = ones, 6 = group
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
          tile end: 2 words a segment (3 in W1), 2 a tile in W1 and W3 and
          1 in W2, plus one word for the last tile. The running sums are
          stored in every segment word (free AAQ slot), so the last store
          is the tile's.
      E   the elementwise pass, software-pipelined over rows (tile-major);
          A and B stay resident for a tile.
          plain, 2 words a row and none a tile change: x * A, + B -> mish ->
            y. Tiles alternate between two copies of the loop, one with A,
            B in R0, slot 0 that prefetches the next tile's into R1, slot 2
            and one the other way round; a tile's last row (its tail) loads
            x[0, j + 1] instead of the next step's row.
          film, 4 words a row + 1 a tile: row i's z -> mish -> m ring, row
            i - 1's m * scale + bias -> y (R0 A, R1 scale, slots: 0 B, 1 x,
            2 m, 3 bias). Each row reloads bias (for its y) and scale (for
            the next); the tail loads A, B of tile j + 1 instead, in one
            more word.
          T = 1 takes a loop that is not pipelined, 6 words a row (11 with
          film).

    CYCLES (measured, kernel.toml [benchmark]; R = T * tiles rows; before
      mish was one ACTIVATE: 577 / 710 / 609 / 746 / 705 / 850 / 1345):
                       plain        film
      512  x T16       377  (5.9)   512  (8.0)   a row in brackets, R = 64
      1024 x T8        397  (6.2)   536  (8.4)
      2048 x T4        469  (7.3)   616  (9.6)
      4096 x T4        869  (6.8)                R = 128
    SLOT FLOOR, MULT words a row: plain 4 = the stats' 2 (SUM x and SUM
      x^2 are two products) + 2 for z (x * A and the + B pass-through: there
      is no vector add), mish being the second's store; film 6: m goes
      through memory once (ACTIVATE stores, MULT reads registers only) and
      scale * m + bias is two more products. LOAD (2 / 3) and AAQ (1 / 2)
      are under it. P1 and E run at that floor; the rest is per tile and
      per segment (W1..W3: ~9 words a tile + ~7 a segment, P3, setup ~45),
      which T = 4 amortises worst (2048 x T4: 256 / 384 of the floor).
    PRECISION: E[x^2] - mu^2 and x * A + B are FP32. A constant group
      (var = 0, inv = rsqrt(eps) ~ 316) turns the last-bit error of mu into
      z's error: ~5e-5 at n = 128 (the constant case), up to ~ 3e-4 when n
      is not a power of two (1/n inexact). A two-pass variance does not fix
      it (with var exact the error is the same): the mean's rounding, times
      316, is the error, and an exact mean needs a second pass over x with
      x - mu formed through R_ACC and memory (+2 to 3 MULT words a row,
      half the run again). DP3 data is not constant; padding lanes
      (channels past C) get A = B = 0, so z = 0.

    P64 (w64 = W > 0): conv2d_tm_c64's packed map, two pixels a row (row
      h * w2 + w // 2, lanes 64 (w % 2) + c, w2 = ceil(W / 2), C <= 64) runs
      the same words as one 2C-lane tile: CR10 = 2C | 2 cpg, T = H * w2 rows,
      the segment masks cover lanes [g cpg ..) and [64 + g cpg ..) (masks.py),
      so W1 folds the two pixels of a row into group g; 1/n counts the H * W
      real pixels; gamma .. bias are duplicated in both halves (pack.py). An
      odd W leaves each image row's last upper half a pad pixel holding junk
      (conv2d_tm_c64's): CR15.H = w2 then, and 2 H + 5 words after P1 take
      the pad halves back out of the column sums. E writes the pad halves too
      (junk; nothing reads them). No word is added to the other paths.
      CYCLES: the 2C-channel, T = H * w2 run's + [W odd] (2 H + 5); one tile,
      T >= 2, no film: 48 + 4 T + 7 G (DP layer1, 19 x 19 x 64, G 4: 879;
      21 x 21: 48 + 924 + 28 + 47 = 1047) (test_p64).

    ABI (CR0 = 0, CR1 = 1 hardwired): CR2 x, CR3 y, CR4 gamma, CR5 beta,
      CR6 scale, CR7 bias, CR8 aux, CR9 masks, CR10 = channels (.L) | cpg
      (.H), CR11 = tiles (.L) | T (.H), CR12 = film (.L) | act (.H), CR13 eps, CR14 =
      channels - 128 (the tile walks' last-tile test), CR15 DS (.L) | QF
      (.H; P64 odd W: w2). The program sets every LR it reads.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set PADW = QF %}                {#- P64, odd W: w2 = ceil(W / 2) (FP32 ignores QF); else 0 -#}
{%- set CH = cr.dims_c ~ ".L" %}     {#- channels -#}
{%- set CPG = cr.dims_c ~ ".H" %}    {#- channels per group -#}
{%- set TL = cr.dims_t ~ ".L" %}     {#- tiles -#}
{%- set TT = cr.dims_t ~ ".H" %}     {#- T -#}
{%- set MODE = cr.mode_f if film else cr.mode_n %}
{%- set FILM = MODE ~ ".L" %}        {#- 0 / 1 -#}
{%- set ACT = MODE ~ ".H" %}         {#- 0 none, 1 relu, 2 mish, 3 silu, 4 gelu -#}
{%- set zero = "LR0" %}   {#- 0: the m ring row, R_CYCLIC slot 0, mask shift -#}
{%- set one = "LR1" %}    {#- 1 -#}
{%- set two = "LR2" %}    {#- 2 (builds five) -#}
{%- set three = "LR3" %}  {#- 3 (builds five) -#}
{%- set c128 = "LR4" %}
{%- set c256 = "LR5" %}
{%- set c384 = "LR6" %}
{%- set te0 = "LR14" %}   {#- min(128, channels): the first tile's end -#}
{%- set five = "LR15" %}  {#- aux row 5 (ones) -#}
{#- P1 -#}
{%- set js = "LR7" %}{%- set ps = "LR8" %}{%- set pq = "LR9" %}{%- set p = "LR10" %}
{%- set c = "LR11" %}{%- set tm2 = "LR12" %}{%- set jl = "LR13" %}
{#- W1..W3 -#}
{%- set g = "LR7" %}{%- set gh = "LR8" %}{%- set ge = "LR9" %}{%- set te = "LR10" %}
{%- set s = "LR11" %}{%- set j = "LR12" %}{%- set jo = "LR13" %}
{#- P3 -#}
{%- set c64 = "LR7" %}{%- set r = "LR8" %}
{#- E -#}
{%- set xp = "LR7" %}{%- set yp = "LR8" %}{%- set t = "LR9" %}{%- set jn = "LR10" %}
{%- set pa = "LR11" %}{%- set pb = "LR12" %}{%- set yq = "LR13" %}{%- set jp = "LR14" %}

{#- ---- constants; te0 = min(128, channels) --------------------------------- -#}
    SET {{zero}} CR0 ; SET {{one}} CR1 ; SET {{c128}} CR0 ;;
    INC {{c128}} 128 ; ADD {{two}} {{one}} {{one}} ; SET {{te0}} CR0 ;;
    ADD {{c256}} {{c128}} {{c128}} ; ADD {{three}} {{two}} {{one}} ; INC {{te0}} 128 ;;
    ADD {{c384}} {{c256}} {{c128}} ; ADD {{five}} {{three}} {{two}} ; BLT.S {{te0}} {{CH}} te0_ok ;;
    SET {{te0}} {{CH}} ;;
te0_ok:
{#- ---- P1: per tile, column sums of x and x^2 -> aux[st0 + j], aux[st0 + tiles + j] -#}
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
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{ps}} ;;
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
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{pq}} ;
    BLT.S {{js}} {{jl}} stats_tile ;;
    BEQ {{PADW}} {{zero}} stats_done ;;                      {#- not an odd-width P64 map -#}
{#- P64, odd W: subtract the pad pixels (upper half of rows w2 - 1 + k w2,
    k < H; mask slot 2 = lanes 64..127) from SUM x (aux[12]) and SUM x^2
    (aux[13]); tiles = 1, T = H w2 >= 2. 2 H + 5 words. -#}
    SET {{p}} {{PADW}} ; SET {{ps}} CR0 ; SET {{c}} {{TT}} ; LD.MASK {{zero}} {{cr.masks}} ;;
    DEC {{p}} 1 ; INC {{ps}} 12 ; SUB {{c}} {{c}} {{PADW}} ;;
    ADD {{pq}} {{ps}} CR1 ; SET {{jl}} {{p}} ; DEC {{c}} 1 ;
    LD.MULT.CYCLIC {{ps}} {{cr.aux}} {{c128}} ;;             {#- slot 1 = SUM x; c = T - w2 - 1 -#}
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BLT.S {{c}} {{p}} pad_x_last ;;                          {#- H = 1 -#}
pad_x:
    ADD {{p}} {{p}} {{PADW}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 2 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;
    BLT.S {{p}} {{c}} pad_x ;;
pad_x_last:
    SET {{p}} {{jl}} ; LD.MULT.CYCLIC {{pq}} {{cr.aux}} {{c128}} ;
    MULT.RC.VE {{zero}} CR1 2 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{ps}} ;;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BLT.S {{c}} {{p}} pad_q_last ;;
pad_q:
    ADD {{p}} {{p}} {{PADW}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 2 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;
    BLT.S {{p}} {{c}} pad_q ;;
pad_q_last:
    MULT.RC.VS {{zero}} 2 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{pq}} ; B stats_done ;;
stats_t1:
    LD.MULT.CYCLIC {{js}} {{cr.x}} {{zero}} ;;
    INC {{pq}} 1 ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{ps}} ;;
    ADD {{js}} {{js}} CR1 ; INC {{ps}} 1 ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{pq}} ;
    BLT.S {{js}} {{jl}} stats_t1 ;;
stats_done:
{#- R_ACC = 0 (the AGG seed); aux[5] = exp2(0) = ones -#}
    SET {{g}} CR0 ; SET {{gh}} {{c128}} ; SET {{jo}} {{TL}} ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT exp2 {{DS}} {{cr.aux}} {{five}} ;;

{#- ---- W1: lane g += SUM x, lane 64 + g += SUM x^2 over each segment ------ -#}
    ADD {{jo}} {{jo}} {{jo}} ; DEC {{gh}} 64 ; SET {{ge}} {{CPG}} ;;
    INC {{jo}} 10 ; SET {{te}} {{te0}} ; SET {{s}} CR0 ;;    {#- jo = st0 -#}
    ADD {{j}} {{jo}} {{TL}} ; LD.MASK {{s}} {{cr.masks}} ;;  {#- j = st0 + tiles -#}
    LD.MULT.CYCLIC {{jo}} {{cr.aux}} {{zero}} ;;
    LD.MULT.CYCLIC {{j}} {{cr.aux}} {{c128}} ;;
w1_seg:
    MULT.RC.VE {{zero}} CR1 1 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{g}} {{DS}} ;;
    INC {{s}} 1 ; LD.MASK {{s}} {{cr.masks}} ;
    MULT.RC.VE {{c128}} CR1 1 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{gh}} {{DS}} ;
    BLT.S {{te}} {{ge}} w1_tile ;;
    INC {{g}} 1 ; INC {{gh}} 1 ; ADD {{ge}} {{ge}} {{CPG}} ;
    BLT.S {{ge}} {{te}} w1_seg ;;
w1_tile:
    INC {{jo}} 1 ; INC {{j}} 1 ; ADD {{te}} {{te}} {{c128}} ;
    LD.MULT.CYCLIC {{jo}} {{cr.aux}} {{zero}} ;
    BGE.S {{te}} {{CH}} w1_done ;;
    LD.MULT.CYCLIC {{j}} {{cr.aux}} {{c128}} ;
    BLT.S {{te}} {{CH}} w1_seg ;;
    SET {{te}} {{CH}} ; B w1_seg ;;
w1_done:

{#- ---- P3: mu, inv = rsqrt(var + eps), nmi = -mu * inv, lane g -------------- -#}
    SET {{c64}} CR0 ; SET {{r}} CR0 ;;
    INC {{c64}} 64 ; INC {{r}} 4 ;;
    LD.MULT R0 {{r}} {{cr.aux}} ;;                            {#- R0 = 1/n -#}
    INC {{r}} 2 ; ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{r}} ;;   {#- aux[6] = sums -#}
    LD.MULT.CYCLIC {{r}} {{cr.aux}} {{zero}} ;;
    LD.MULT.CYCLIC {{r}} {{cr.aux}} {{c128}} ;;
    INC {{r}} 1 ; LD.MULT R1 {{five}} {{cr.aux}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{r}} ;;       {#- aux[7] = mu; R1 = ones -#}
    LD.MULT.CYCLIC {{r}} {{cr.aux}} {{c256}} ;
    MULT.RC.VV {{c64}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;  {#- E[x^2]; slot 2 = mu -#}
    INC {{r}} 1 ; MULT.RC.VS {{c256}} 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;;
    MULT.EE {{c128}} {{cr.eps}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT rsqrt {{DS}} {{cr.aux}} {{r}} ;;          {#- aux[8] = inv -#}
    LD.MULT R0 {{r}} {{cr.aux}} ;;
    INC {{r}} 1 ; MULT.RC.VV {{c256}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.aux}} {{r}} ;;       {#- aux[9] = nmi -#}
    LD.MULT R1 {{r}} {{cr.aux}} ;
    SET {{g}} CR0 ; SET {{s}} CR0 ; SET {{te}} {{te0}} ;;     {#- Ra = [inv | nmi] -#}

{#- ---- W2: A[j] = SUM gamma[j] * inv_g over the tile's segments --------------- -#}
    SET {{ge}} {{CPG}} ; SET {{j}} CR0 ; SET {{jo}} CR0 ; LD.MASK {{s}} {{cr.masks}} ;;
    INC {{jo}} 10 ; LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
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
    LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.EE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BLT.S {{te}} {{cr.chm128}} w2_seg ;;                    {#- old end < channels - 128 -#}
    SET {{te}} {{CH}} ; BGE.S {{CH}} {{ge}} w2_seg ;;        {#- the last tile, or done -#}

{#- ---- W3: B[j] = beta[j] + SUM gamma[j] * nmi_g ----------------------------- -#}
    SET {{gh}} {{c128}} ; SET {{s}} CR0 ; SET {{te}} {{te0}} ;;
    SET {{ge}} {{CPG}} ; SET {{j}} CR0 ; SET {{jo}} {{TL}} ; LD.MASK {{s}} {{cr.masks}} ;;
    INC {{jo}} 10 ; LD.MULT.CYCLIC {{j}} {{cr.beta}} {{c128}} ;;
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
    LD.MULT.CYCLIC {{j}} {{cr.beta}} {{c128}} ;;
    LD.MULT.CYCLIC {{j}} {{cr.gamma}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BLT.S {{te}} {{CH}} w3_seg ;;
    SET {{te}} {{CH}} ; BGE.S {{CH}} {{ge}} w3_seg ;;

{#- ---- E: elementwise, tile-major rows (j outer, t inner) --------------------
    A[j] = aux[10 + j], B[j] = aux[10 + tiles + j]; pa = A[j + 1]'s row, pb =
    B[j]'s; jn = j; t counts the tile's rows down.
    The activation is an ACTIVATE immediate, so E has one copy per act. The
    dispatch rides the free COND slots of E's setup words 1..3 (no word
    added: every act runs the same words): word 1 -> identity's copy from
    word 2, word 2 (act >= 3) -> silu's from word 3, whose word 3 (act 4)
    -> gelu's from word 4; word 3 (act 1) -> relu's from word 4, mish
    falls through. -#}
{#- plain, 2 words a row, none a tile: z = x * A + B -> act -> y. Tiles
    alternate between two copies: X holds A in R0 and B in slot 0 and
    prefetches the next tile's into R1 and slot 2, Y the other way round.
    The last row of a tile (tail) loads x[0, j + 1] instead of the next step. -#}
{%- macro plain_copy(fn, ra, rb, ra_next, rb_next, a, b, ta, tb, branch) %}
{{a}}:
    SET {{yp}} {{xp}} ; ADD {{xp}} {{xp}} {{TL}} ; DEC {{t}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;
    MULT.RC.VV {{c128}} {{ra}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT {{ra_next}} {{pa}} {{cr.aux}} ;                    {#- A[j + 1] -#}
    MULT.RC.VE {{rb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{yp}} ;
    BNE {{t}} {{one}} {{a}} ;;
{{ta}}:
    SET {{yp}} {{xp}} ; ADD {{xp}} {{jn}} CR1 ; INC {{jn}} 1 ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;                 {#- x[0, j + 1] -#}
    MULT.RC.VV {{c128}} {{ra}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{t}} {{TT}} ; INC {{pa}} 1 ; INC {{pb}} 1 ;
    LD.MULT.CYCLIC {{pb}} {{cr.aux}} {{rb_next}} ;            {#- B[j + 1] -#}
    MULT.RC.VE {{rb}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{yp}} ;
    {{branch}} ;;
{%- endmacro %}

{#- E for one activation fn, entered at setup word `first` (1: the dispatching copy) -#}
{%- macro e_pass(fn, first) %}
{%- if first == 1 %}
    SET {{pa}} CR0 ; SET {{pb}} {{TL}} ; SET {{xp}} CR0 ; BEQ {{ACT}} {{zero}} e2_identity ;;
    INC {{pa}} 10 ; INC {{pb}} 10 ; SET {{t}} {{TT}} ; BGE.S {{ACT}} {{three}} e3_silu ;;
    LD.MULT R0 {{pa}} {{cr.aux}} ;
    SET {{yp}} CR0 ; SET {{jn}} CR0 ; SET {{jp}} CR0 ; BEQ {{ACT}} {{one}} e4_relu ;;   {#- R0 = A[0] -#}
{%- elif first == 2 %}
e2_{{fn}}:
    INC {{pa}} 10 ; INC {{pb}} 10 ; SET {{t}} {{TT}} ;;
    LD.MULT R0 {{pa}} {{cr.aux}} ;
    SET {{yp}} CR0 ; SET {{jn}} CR0 ; SET {{jp}} CR0 ;;
{%- elif first == 3 %}
e3_{{fn}}:
    LD.MULT R0 {{pa}} {{cr.aux}} ;
    SET {{yp}} CR0 ; SET {{jn}} CR0 ; SET {{jp}} CR0 ; BNE {{ACT}} {{three}} e4_gelu ;;   {#- act 4 -#}
{%- else %}
e4_{{fn}}:
{%- endif %}
    INC {{pa}} 1 ; LD.MULT.CYCLIC {{pb}} {{cr.aux}} {{zero}} ;
    BEQ {{TT}} {{one}} e_t1_{{fn}} ;;                        {#- slot 0 = B[0] -#}
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;
    BNE {{FILM}} {{zero}} f_entry_{{fn}} ;;                  {#- slot 1 = x row 0 -#}
{{- plain_copy(fn, "R0", zero, "R1", c256, "px_a_" ~ fn, "px_b_" ~ fn, "px_ta_" ~ fn, "px_tb_" ~ fn, "BGE.S " ~ jn ~ " " ~ TL ~ " p_done_" ~ fn) }}
{{- plain_copy(fn, "R1", c256, "R0", zero, "py_a_" ~ fn, "py_b_" ~ fn, "py_ta_" ~ fn, "py_tb_" ~ fn, "BLT.S " ~ jn ~ " " ~ TL ~ " px_a_" ~ fn) }}
p_done_{{fn}}:
    HALT ;;

{#- film, 4 words a row, 1 a tile: row i's z = x * A + B -> act -> ring;
    row i - 1's m * scale + bias -> y. R0 = A, R1 = scale, slot 0 = B,
    1 = x, 2 = m, 3 = bias; jp = row i - 1's tile (bias), jn = row i's
    (scale). The tail (a tile's last row) loads A and B of tile j + 1 in the
    scale load's place (R1 is still right: T >= 2) and one more word. -#}
f_entry_{{fn}}:
    LD.MULT R1 {{jn}} {{cr.scale}} ;;                         {#- scale[0] -#}
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c256}} ;;               {#- slot 2: a finite m[-1] -#}
f_a_{{fn}}:
    SET {{yq}} {{yp}} ; SET {{yp}} {{xp}} ; ADD {{xp}} {{xp}} {{TL}} ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    DEC {{t}} 1 ; LD.MULT.CYCLIC {{jp}} {{cr.bias}} {{c384}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.aux}} {{zero}} ;;
    LD.MULT.CYCLIC {{zero}} {{cr.aux}} {{c256}} ;
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{jp}} {{jn}} ; LD.MULT R1 {{jn}} {{cr.scale}} ;
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yq}} ;
    BNE {{t}} {{one}} f_a_{{fn}} ;;
    SET {{yq}} {{yp}} ; SET {{yp}} {{xp}} ; ADD {{xp}} {{jn}} CR1 ;
    LD.MULT.CYCLIC {{xp}} {{cr.x}} {{c128}} ;                 {#- x[0, j + 1] -#}
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC {{jp}} {{cr.bias}} {{c384}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.aux}} {{zero}} ;;
    LD.MULT.CYCLIC {{zero}} {{cr.aux}} {{c256}} ;
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{jp}} {{jn}} ; INC {{jn}} 1 ; LD.MULT R0 {{pa}} {{cr.aux}} ;      {#- A[j + 1] -#}
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yq}} ;;
    INC {{pa}} 1 ; INC {{pb}} 1 ; SET {{t}} {{TT}} ;
    LD.MULT.CYCLIC {{pb}} {{cr.aux}} {{zero}} ;               {#- B[j + 1] -#}
    BLT.S {{jn}} {{TL}} f_a_{{fn}} ;;
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yp}} ; HALT ;;

{#- T = 1: one row a tile, not pipelined (6 words a row, 11 with film);
    film reloads m from y and overwrites it. -#}
e_t1_{{fn}}:
    DEC {{pa}} 1 ;;                                          {#- pa = A[0] -#}
s_loop_{{fn}}:
    LD.MULT R0 {{pa}} {{cr.aux}} ;;
    LD.MULT.CYCLIC {{jn}} {{cr.x}} {{c128}} ;;
    LD.MULT.CYCLIC {{pb}} {{cr.aux}} {{zero}} ;
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.y}} {{jn}} ;
    BEQ {{FILM}} {{zero}} s_next_{{fn}} ;;
    LD.MULT R1 {{jn}} {{cr.scale}} ;;
    LD.MULT.CYCLIC {{jn}} {{cr.y}} {{c256}} ;;
    LD.MULT.CYCLIC {{jn}} {{cr.bias}} {{c384}} ;
    MULT.RC.VV {{c256}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{c384}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{jn}} ;;
s_next_{{fn}}:
    INC {{jn}} 1 ; INC {{pa}} 1 ; INC {{pb}} 1 ;;
    BLT.S {{jn}} {{TL}} s_loop_{{fn}} ;;
    HALT ;;
{%- endmacro %}
{{- e_pass("mish", 1) }}
{{- e_pass("identity", 2) }}
{{- e_pass("silu", 3) }}
{{- e_pass("relu", 4) }}
{{- e_pass("gelu", 4) }}
