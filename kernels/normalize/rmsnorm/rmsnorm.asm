{#- ==========================================================================
    rmsnorm.asm -- RMSNorm over the channel axis (Llama / SmolVLA), FP32.

    y[c, t] = w[c] * x[c, t] * rsqrt( (1/C) * SUM_c x[c, t]^2 + eps )

    Plain weight w (not 1 + w), no mean subtraction (LlamaRMSNorm). The sum
    runs down the CHANNELS (one XMEM row per channel), lane-wise, so a pass
    normalizes 128 tokens at once with ACC.ADD: no AGG, no broadcast.

    ONE BINARY FOR EVERY SHAPE: channels, tiles = ceil(tokens / 128), the
    lane count and the first channel-block bound are CRs; eps and 1/C reach
    the program only as the fill of two constant rows. Nothing in this file
    branches on a shape in Jinja, so every case renders the same program.

    LAYOUT (rows; tokens in the lanes, as layernorm / l2_normalize_channels):
      x, y     channels x tiles rows, row (c, t) at c * tiles + t; lanes past
               tokens hold 0 in x
      weight   ceil(channels / 128) rows, w[c] in lane c % 128 of row c // 128
      inv_c    one row of 1 / channels         (resident in R_CYCLIC[256])
      eps_c    one row of eps * channels       (resident in R_CYCLIC[384])
      stat     one scratch row: the running sum, then rsqrt of the mean square
      tmp      one scratch row: x[c] * w[c] on its way to the second multiply

    THE MATH, PER 128-TOKEN TILE t:
      Pass 1  R_ACC = eps*C + SUM_c x[c]^2        seed with eps_c * 1.0
              (MULT.RC.VE ... CR1, ACC.ADD.FIRST), then MULT.RC.VS + ACC.ADD
      inv     inv = rsqrt( R_ACC * (1/C) )        = rsqrt(mean(x^2) + eps)
              the sum goes out through ACTIVATE identity, back into R1, and
              is multiplied by the resident 1/C row (MULT.RC.VV) straight
              into ACTIVATE.EXACT rsqrt: there is no ACC multiply, so 1/C and
              eps fold in through constant rows instead.
      Pass 2  tmp  = x[c] * w[c]      MULT.RC.VE, w[c] = R0 element (c % 128)
              y[c] = tmp * inv        MULT.RC.VV, inv resident in R1
      The guarded rsqrt maps a non-positive argument to 0, so an eps = 0
      all-zero token gives 0, never NaN; with eps > 0 padding lanes stay 0
      because x = 0 there.

    SCHEDULE AND THE SLOT FLOOR:
      Every output element needs three multiplies (x^2, x*w, *inv) and the
      MULT slot does one 128-lane multiply per word, so 3 words per row is the
      floor (LOAD: 3 loads per row -- x twice and tmp once -- is the same 3;
      AAQ: 2 stores per row). The program reaches it:
        pass 1   1 word per row: load x[c+1], square x[c], ACC.ADD, store
                 the running sum (free AAQ), BLT.S to itself.
        pass 2   2 words per row, software pipelined with a one-row lag:
                 word E_c   load x[c+1]; tmp = x[c] * w[c]; store tmp
                 word O_c   load tmp[c];  y[c-1] = tmp[c-1] * inv; store
                 one tmp row suffices: E_c writes it after O_{c-1} read it.
      With B = ceil(channels / 128) weight blocks:
        cycles = 4 + tiles * (3 * channels + 7 + 2 * (B - 1) + (B > 1))
      (prologue 3 + HALT; per tile: the pass-1 seed word, 4 words for inv
      and the priming loads, the peeled O_0, the last block_end and the tail
      word, and a 2-word R0 reload per further block, 3 into the last one).
      Measured: 960 x 241 5808 (3.025 per row), 720 x 50 2182 (3.03),
      4096 x 8 12362 (3.02), 960 x 128 2906 (3.03); MULT busy 99.1-99.4%.

    ABI (kernel.toml's [abi]; CR0 = 0 and CR1 = 1 are hardwired):
      CR2 x   CR3 weight   CR4 y   CR5 stat   CR6 tmp   CR7 inv_c   CR8 eps_c
      CR9 tiles (row stride AND tile-loop bound)   CR10 channels
      CR11 lanes (128)   CR12 bend0 = min(channels, 128)   CR14 qf (FP32: 0)
      CR15.L the default DS (all 128 lanes)
    Every LR the program reads it sets first.

    Timing rules followed (timing-model.md): MULT reads R0/R1/R_CYCLIC at
    cycle start, so every operand is loaded at least one word ahead; COND and
    the LR sub-slots read LRs at cycle start, so counters run one ahead of the
    row they count; loads and stores see this word's LR writes, so pointers
    are bumped in the word that uses them (y starts one stride early).
    Overreads: each walk of x prefetches one row (c = channels) past its end:
    declared as overhead_rows.
========================================================================== -#}
{%- set ZERO   = "LR0" %}   {#- 0: mask_shift, R_CYCLIC slot 0, row offset 0 -#}
{%- set S128   = "LR1" %}   {#- 128: R_CYCLIC slot of tmp -#}
{%- set S256   = "LR2" %}   {#- 256: R_CYCLIC slot of the 1/C row -#}
{%- set S384   = "LR3" %}   {#- 384: R_CYCLIC slot of the eps*C row -#}
{%- set tile   = "LR4" %}   {#- token tile t -#}
{%- set tnext  = "LR5" %}   {#- t + 1, the tile-loop counter -#}
{%- set xptr   = "LR6" %}   {#- x row (c, t) -#}
{%- set yptr   = "LR7" %}   {#- y row, one stride behind -#}
{%- set cnt    = "LR8" %}   {#- channel counter, one ahead of the row in hand -#}
{%- set widx   = "LR9" %}   {#- c % 128: the R0 element holding w[c] -#}
{%- set wrow   = "LR10" %}  {#- weight row c // 128 -#}
{%- set bend   = "LR11" %}  {#- end of the current 128-channel block -#}
{%- set DS = "CR15.L" %}
{%- set QF = cr.qf ~ ".L" %}

    SET {{ZERO}} CR0 ;
    SET {{S128}} {{cr.lanes}} ;
    SET {{tile}} CR0 ;;
    ADD {{S256}} {{S128}} {{S128}} ;
    SET {{tnext}} CR1 ;
    LD.MULT.CYCLIC {{ZERO}} {{cr.inv_c}} {{S256}} ;;          {#- R_CYCLIC[256] = 1/C -#}
    ADD {{S384}} {{S256}} {{S128}} ;
    LD.MULT.CYCLIC {{ZERO}} {{cr.eps_c}} {{S384}} ;;          {#- R_CYCLIC[384] = eps*C -#}

tile_loop:
{#- ---- pass 1: R_ACC = eps*C + SUM_c x[c, t]^2, 1 word per channel ---- -#}
    ADD {{xptr}} {{tile}} CR0 ;
    SET {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{S384}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;;                                          {#- seed eps*C; slot0 <- x[0] -#}
sq_loop:
    ADD {{xptr}} {{xptr}} {{cr.tiles}} ;
    ADD {{cnt}} {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VS {{ZERO}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.stat}} {{ZERO}} ;
    BLT.S {{cnt}} {{cr.channels}} sq_loop ;;                  {#- += x[c]^2; prefetch x[c+1] -#}

{#- ---- inv = rsqrt(sum * 1/C), then prime pass 2 ---- -#}
    SET {{wrow}} CR0 ;
    SET {{widx}} CR0 ;
    ADD {{xptr}} {{tile}} CR0 ;
    LD.MULT R1 {{ZERO}} {{cr.stat}} ;;                        {#- R1 = eps*C + SUM x^2 -#}
    SET {{cnt}} CR0 ;
    SET {{bend}} {{cr.bend0}} ;
    SUB {{yptr}} {{tile}} {{cr.tiles}} ;
    LD.MULT R0 {{wrow}} {{cr.weight}} ;
    MULT.RC.VV {{S256}} R1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT rsqrt {{DS}} {{cr.stat}} {{ZERO}} ;;       {#- stat = rsqrt(mean + eps); R0 = w[0:128] -#}
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;;              {#- slot0 <- x[0] -#}
    LD.MULT R1 {{ZERO}} {{cr.stat}} ;;                        {#- R1 = inv -#}

{#- ---- pass 2: y = (x * w[c]) * inv, 2 words per channel ---- -#}
    ADD {{xptr}} {{xptr}} {{cr.tiles}} ;
    ADD {{cnt}} {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{ZERO}} {{widx}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.tmp}} {{ZERO}} ;;     {#- E_0: tmp = x[0] * w[0] -#}
    ADD {{widx}} {{widx}} CR1 ;
    LD.MULT.CYCLIC {{ZERO}} {{cr.tmp}} {{S128}} ;
    BGE.S {{cnt}} {{bend}} block_end ;;                       {#- O_0: no row to finish yet -#}
row_loop:
    ADD {{xptr}} {{xptr}} {{cr.tiles}} ;
    ADD {{cnt}} {{cnt}} CR1 ;
    LD.MULT.CYCLIC {{xptr}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{ZERO}} {{widx}} 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.tmp}} {{ZERO}} ;;     {#- E_c: tmp = x[c] * w[c] -#}
    ADD {{yptr}} {{yptr}} {{cr.tiles}} ;
    ADD {{widx}} {{widx}} CR1 ;
    LD.MULT.CYCLIC {{ZERO}} {{cr.tmp}} {{S128}} ;
    MULT.RC.VV {{S128}} R1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yptr}} ;
    BLT.S {{cnt}} {{bend}} row_loop ;;                        {#- O_c: y[c-1] = tmp[c-1] * inv -#}

block_end:
    ADD {{bend}} {{bend}} {{cr.lanes}} ;
    ADD {{wrow}} {{wrow}} CR1 ;
    SET {{widx}} CR0 ;
    BGE.S {{cnt}} {{cr.channels}} tile_tail ;;               {#- all channels issued -#}
    LD.MULT R0 {{wrow}} {{cr.weight}} ;
    BLT.S {{bend}} {{cr.channels}} row_loop ;;                {#- R0 = next 128 weights -#}
    SET {{bend}} {{cr.channels}} ;
    B row_loop ;;                                             {#- last, partial block -#}

tile_tail:
    ADD {{yptr}} {{yptr}} {{cr.tiles}} ;
    ADD {{tile}} {{tile}} CR1 ;
    ADD {{tnext}} {{tnext}} CR1 ;
    MULT.RC.VV {{S128}} R1 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yptr}} ;
    BLT.S {{tnext}} {{cr.tiles}} tile_loop ;;                 {#- y[C-1]; next tile -#}

    HALT ;;
