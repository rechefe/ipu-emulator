{#- ==========================================================================
    pointnet_layer.asm -- y = relu(LayerNorm_C(W x + b)) per point, FP32
    (DP3 PointNetEncoderXYZ: Linear, LayerNorm over the output channels,
    ReLU; the 3 -> 64 -> 128 -> 256 point MLP).

    y[o, p] = relu( gamma[o] * (z[o, p] - mu[p]) * rsqrt(var[p] + eps) + beta[o] )
    z = W x + b,  mu / var = mean / biased variance of z over the cout outputs

    ONE BINARY FOR EVERY SHAPE: cin, cout, tiles = ceil(points / 128) and the
    other counts are CRs; nothing below branches on a shape in Jinja.

    LAYOUT (rows; points in the lanes, channel-major as layernorm / rmsnorm):
      x    cin x tiles rows, row (i, t) at i * tiles + t, zero past points
      y    cout x tiles rows, row (o, t) at o * tiles + t (the next layer's x)
      wb   2 rows per output channel (pack.py, ln_centred_weights): element 0
           = b'[o], element 1 + i = W'[o, i]: [W | b] CENTRED over the
           outputs on the host. LayerNorm removes the per-point mean, which
           is linear in x (mean_o W x + mean_o b), so the centred weights give
           c = z - mu directly and var = mean_o c^2: no mean pass and no
           E[z^2] - mu^2 cancellation. cin + 1 <= 256 (R0 and R1).
      gb   one row per 64 channels (gamma_beta_pairs): gamma[64k + j] in lane
           j, beta[64k + j] in lane 64 + j
      tmp  one scratch row: the running sum of squares, then r, then q
      inv_c, eps_c   constant rows 1 / cout and eps * cout

    PASSES:
      1  MAC     o outer, t inner: c[o, t] = b'[o] + SUM_i W'[o, i] x[i, t]
                 bias word: MULT.EE b'[o] (R0 element 0) x 1.0, broadcast,
                 ACC.ADD.FIRST; then cin MULT.RC.VE words, x[i, t] streamed
                 into R_CYCLIC slot 0 one word ahead, W'[o, i] the R0/R1
                 element 1 + i. o's weights are loaded once for all tiles.
                 The running sum is stored every word (free AAQ) into y.
      per tile t:
      2  SQ      S = eps * cout + SUM_o c[o, t]^2      (seed eps_c x 1.0)
                 r = rsqrt(S * 1/cout)                 MULT.RC.VV + rsqrt
      3  NORM    q = c * r          MULT.RC.VV (r in R1)    -> tmp
                 y = relu(q * gamma[o] + beta[o])   MULT.EE beta, MULT.RC.VE
                 q gamma; three words a channel, pipelined one channel apart
                 (A_{o+1}, B_o, C_o), y written over c in place.

    THE SLOT FLOOR (MULT, one 128-lane multiply a word): cin MACs + 1 bias
    + 1 square + 3 normalize (c * r, * gamma, + beta: three factors and an
    add, and the ISA has no vector add) = cin + 5 words per output row (LOAD:
    cin + 3 per row, AAQ: 3). x is re-read once per output channel: free, the
    LOAD slot has one load per MAC word to give. With R = cout * tiles rows,
    X = floor((cout - 2) / 64) block crossings (cout >= 2):
      cycles = R * (cin + 5) + 3 * cout + tiles * (8 + 2 * X + [X > 0]
               + [cout % 64 == 1]) + 7          (cout = 1: tiles fewer)
      per output channel 3 words (its two weight loads and the dead bias word
      ending its tile loop); per tile 8 (the seed, r and its loads, the
      primes, the exit tests) and 2 per gamma/beta block crossing;
      test_pointnet_layer.py pins it. Measured (2 x 512 points, tiles 8): 3 -> 64 4359 cycles (floor
      4096), 64 -> 128 71135 (70656, 99.3%), 128 -> 256 273279 (272384,
      99.7%); useful MACs / (cycles * 128) = 35.2%, 92.1%, 95.9%.

    ABI: CR2 x  CR3 wb  CR4 gb  CR5 y  CR6 tmp  CR7 inv_c  CR8 eps_c
      CR9 tiles (row stride, tile-loop bound)  CR10 back = 1 - cin * tiles
      CR11 cin_m1  CR12 crows = cout * tiles  CR13 cout  CR14 bend0
      CR15 ds_qf (LOW: all 128 lanes; HIGH: the case's QF, FP32 ignores it)
    Every LR the program reads it sets first. The stores are ACTIVATE.QUANTIZE
    (identity, relu, rsqrt: the hardware list), FP32 rows in FP32 mode.

    Timing rules (timing-model.md): MULT reads R0/R1/R_CYCLIC at cycle start,
    so every operand is loaded at least one word ahead; COND and the LR
    sub-slots read LRs at cycle start; loads, MULT indices and stores see this
    word's LR writes. Overreads: each x walk prefetches row (cin, t), each c
    walk row (cout, t) (tiles rows past x and y), the last weight load one row
    past wb: declared as overhead_rows.
========================================================================== -#}
{%- set ZERO   = "LR0" %}   {#- 0: R_CYCLIC slot 0, mask_shift, row 0 -#}
{%- set xptr   = "LR1" %}   {#- pass 1: x row (i, t) -#}
{%- set widx   = "LR2" %}   {#- pass 1: Ra element of the weight in use -#}
{%- set cptr   = "LR3" %}   {#- pass 1: c row (o, t) = o * tiles + t -#}
{%- set obound = "LR4" %}   {#- pass 1: (o + 1) * tiles - 1 -#}
{%- set wptr   = "LR5" %}   {#- pass 1: wb row 2 o (+1) -#}
{%- set S128   = "LR6" %}   {#- 128: R_CYCLIC slot of q -#}
{%- set S256   = "LR7" %}   {#- 256: R_CYCLIC slot of 1 / cout -#}
{%- set S384   = "LR8" %}   {#- 384: R_CYCLIC slot of eps * cout -#}
{%- set tile   = "LR9" %}   {#- token tile t -#}
{%- set tnext  = "LR10" %}  {#- t + 1, the tile-loop counter -#}
{%- set cp     = "LR1" %}   {#- passes 2-3: c row read pointer -#}
{%- set yp     = "LR2" %}   {#- pass 3: y row written -#}
{%- set cnt    = "LR3" %}   {#- passes 2-3: channel counter -#}
{%- set gidx   = "LR4" %}   {#- pass 3: R0 element of gamma[o] -#}
{%- set bidx   = "LR5" %}   {#- pass 3: R0 element of beta[o] -#}
{%- set bend   = "LR11" %}  {#- pass 3: block bound, in counter units -#}
{%- set gbrow  = "LR12" %}  {#- pass 3: gb row -#}
{%- set c63    = "LR13" %}  {#- 63: gidx at a block's last channel -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}

    SET {{ZERO}} CR0 ;
    SET {{S128}} CR0 ;
    SET {{wptr}} CR0 ;;
    INC {{S128}} 128 ;
    SET {{cptr}} CR0 ;
    SUB {{obound}} {{ZERO}} CR1 ;;                            {#- obound = -1 -#}
    ADD {{S256}} {{S128}} {{S128}} ;
    SET {{tile}} CR0 ;
    SET {{tnext}} CR1 ;;
    ADD {{S384}} {{S256}} {{S128}} ;
    SET {{c63}} CR0 ;
    LD.MULT.CYCLIC {{ZERO}} {{cr.inv_c}} {{S256}} ;;          {#- R_CYCLIC[256] = 1 / cout -#}
    INC {{c63}} 63 ;
    LD.MULT.CYCLIC {{ZERO}} {{cr.eps_c}} {{S384}} ;
    B och ;;                                                  {#- R_CYCLIC[384] = eps * cout -#}

{#- ---- pass 1: c[o, t] = b'[o] + SUM_i W'[o, i] x[i, t], cin + 1 words a row ---- -#}
mac_loop:
    ADD {{xptr}} {{xptr}} {{cr.tiles}} ;
    INC {{widx}} 1 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{ZERO}} {{widx}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{cptr}} ;
    BLT.S {{widx}} {{cr.cin_m1}} mac_loop ;;                  {#- += W'[o, i] x[i]; prefetch x[i + 1] -#}
    ADD {{xptr}} {{xptr}} {{cr.back}} ;
    SET {{widx}} CR0 ;
    INC {{cptr}} 1 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.EE {{widx}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    BLT.S {{cptr}} {{obound}} mac_loop ;;                     {#- next tile: seed b'[o]; x[0, t] -#}
och:
    ADD {{obound}} {{obound}} {{cr.tiles}} ;
    LD.MULT R0 {{wptr}} {{cr.wb}} ;
    BGE.S {{cptr}} {{cr.crows}} tile_loop ;;                    {#- R0 = b', W'[o, 0:127] -#}
    INC {{wptr}} 1 ;
    LD.MULT R1 {{wptr}} {{cr.wb}} ;;                          {#- R1 = W'[o, 127:255] -#}
    INC {{wptr}} 1 ;
    SET {{xptr}} CR0 ;
    SET {{widx}} CR0 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.EE {{widx}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    B mac_loop ;;                                             {#- tile 0: seed b'[o]; x[0, 0] -#}

tile_loop:
{#- ---- pass 2: S = eps * cout + SUM_o c[o, t]^2, 1 word a channel ---- -#}
    ADD {{cp}} {{tile}} CR0 ;
    SET {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{cp}} {{cr.y}} {{ZERO}} ;
    MULT.RC.VE {{S384}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;;                                          {#- seed eps * cout; slot 0 <- c[0] -#}
sq_loop:
    ADD {{cp}} {{cp}} {{cr.tiles}} ;
    ADD {{cnt}} {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{cp}} {{cr.y}} {{ZERO}} ;
    MULT.RC.VS {{ZERO}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.tmp}} {{ZERO}} ;
    BLT.S {{cnt}} {{cr.cout}} sq_loop ;;                      {#- += c[o]^2; prefetch c[o + 1] -#}

{#- ---- r = rsqrt(S / cout), then prime pass 3 ---- -#}
    SET {{gbrow}} CR0 ;
    ADD {{cp}} {{tile}} CR0 ;
    SUB {{yp}} {{tile}} {{cr.tiles}} ;
    LD.MULT R1 {{ZERO}} {{cr.tmp}} ;;                         {#- R1 = S -#}
    SUB {{gidx}} {{ZERO}} CR1 ;
    SET {{bend}} {{cr.bend0}} ;
    SET {{cnt}} CR1 ;
    LD.MULT R0 {{gbrow}} {{cr.gb}} ;
    MULT.RC.VV {{S256}} R1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE rsqrt {{DS}} {{QF}} {{cr.tmp}} {{ZERO}} ;;   {#- tmp = r; R0 = gamma, beta 0..63 -#}
    SET {{bidx}} CR0 ;
    LD.MULT.CYCLIC {{cp}} {{cr.y}} {{ZERO}} ;;                {#- slot 0 <- c[0] -#}
    INC {{bidx}} 63 ;
    LD.MULT R1 {{ZERO}} {{cr.tmp}} ;;                         {#- R1 = r -#}
    ADD {{cp}} {{cp}} {{cr.tiles}} ;
    LD.MULT.CYCLIC {{cp}} {{cr.y}} {{ZERO}} ;
    MULT.RC.VV {{ZERO}} R1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.tmp}} {{ZERO}} ;;   {#- A_0: q_0 = c_0 * r -#}
    LD.MULT.CYCLIC {{ZERO}} {{cr.tmp}} {{S128}} ;
    BGE.S {{cnt}} {{cr.cout}} done3 ;;                        {#- slot 128 <- q_0; one channel: tail -#}

{#- ---- pass 3: y = relu(q * gamma + beta), 3 words a channel (A_{o+1}, B_o, C_o) ---- -#}
n_loop:
    ADD {{cp}} {{cp}} {{cr.tiles}} ;
    INC {{gidx}} 1 ;
    INC {{bidx}} 1 ;
    LD.MULT.CYCLIC {{cp}} {{cr.y}} {{ZERO}} ;
    MULT.RC.VV {{ZERO}} R1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.tmp}} {{ZERO}} ;;   {#- A: q_{o+1}; prefetch c_{o+2} -#}
    ADD {{yp}} {{yp}} {{cr.tiles}} ;
    ADD {{cnt}} {{cnt}} CR1 ;
    MULT.EE {{bidx}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;;                                          {#- B: beta[o] -#}
    LD.MULT.CYCLIC {{ZERO}} {{cr.tmp}} {{S128}} ;
    MULT.RC.VE {{S128}} {{gidx}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE relu {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{cnt}} {{bend}} n_loop ;;                          {#- C: y[o] = relu(.. + q_o gamma[o]); q_{o+1} -#}
    INC {{bend}} 64 ;
    BGE.S {{cnt}} {{cr.cout}} done3 ;;                        {#- only the last channel is left -#}
    INC {{gbrow}} 1 ;
    DEC {{gidx}} 64 ;
    DEC {{bidx}} 64 ;
    LD.MULT R0 {{gbrow}} {{cr.gb}} ;
    BLT.S {{bend}} {{cr.cout}} n_loop ;;                      {#- next 64 channels' gamma, beta -#}
    SET {{bend}} {{cr.cout}} ;
    B n_loop ;;                                               {#- the last, partial block -#}

done3:
    BNE {{gidx}} {{c63}} tail ;;                              {#- the last channel opens a block? -#}
    INC {{gbrow}} 1 ;
    DEC {{gidx}} 64 ;
    DEC {{bidx}} 64 ;
    LD.MULT R0 {{gbrow}} {{cr.gb}} ;;
tail:
    ADD {{yp}} {{yp}} {{cr.tiles}} ;
    INC {{gidx}} 1 ;
    INC {{bidx}} 1 ;
    MULT.EE {{bidx}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;;                                          {#- B_{cout-1} -#}
    ADD {{tile}} {{tile}} CR1 ;
    ADD {{tnext}} {{tnext}} CR1 ;
    MULT.RC.VE {{S128}} {{gidx}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE relu {{DS}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{tnext}} {{cr.tiles}} tile_loop ;;                 {#- C_{cout-1}; next tile -#}

    HALT ;;
