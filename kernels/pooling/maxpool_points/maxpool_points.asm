{#- ==========================================================================
    maxpool_points.asm -- y[f, c] = max over the points of frame f of x[c, .],
    FP32 (DP3 PointNetEncoderXYZ: torch.max over the 512 points of each
    observation frame, channel-major in, features-in-lanes out).

    ONE BINARY FOR EVERY SHAPE: channels, frames and points per frame reach
    the program as CRs (counts, strides, two DS halves); no Jinja branches.

    LAYOUT (rows):
      x   channels x tiles rows, row (c, t) at c * tiles + t (pointnet_layer's
          y), tiles = frames * ftiles: frame f is tiles f * ftiles ..
          (f + 1) * ftiles - 1, ftiles = ceil(points / 128), its points in the
          first points lanes of them. The lanes past a frame's points (a
          frame starts on a tile) never enter a max; they may hold any
          FINITE value (see y).
      y   frames x ceil(channels / 128) rows, row (f, cb), channel c in lane
          c % 128 of row (f, c // 128) -- the [batch, features] input of a
          features-in-lanes linear (gemv_act). Lanes past channels are 0 on
          one condition: x is finite everywhere, the padding lanes included.
          R_ACC is zeroed by a loaded row x 0.0, and Inf * 0 or NaN * 0 is
          NaN, so an Inf or NaN anywhere in that row leaves NaN in R_ACC.

    METHOD: each (c, f) tile goes once through the MULT (x 1.0) into AGG.MAX,
    which reduces its first valid_elements lanes into lane c of R_ACC: the
    seed word AGG.MAX.FIRST, the frame's last tile with the DS of its
    points - 128 * (ftiles - 1) lanes. A block of 128 channels fills R_ACC,
    zeroed first (a loaded row x 0.0), and is stored as one row of y.
    Per (c, f) the tiles go S (tile 0, .FIRST), M x m (tiles 1 .. ftiles - 2),
    L (tile ftiles - 1); with ftiles <= 2 the M words re-read tile 0 (m = 1)
    and with ftiles = 1 L does too: max is idempotent, so a repeat changes
    nothing and the loop needs no shape branch. The pointer steps (s_inc,
    m_inc, jump) are CRs that encode that walk.

    THE SLOT FLOOR: LOAD and MULT both take one word per (c, tile) row, the
    rows the reduction must read, so channels * tiles words; the program is
    at it for ftiles >= 3, plus a word per block (the R_ACC clear) and a few
    per frame:
      cycles = 3 + frames * (4 + 2 * blocks + channels * max(3, ftiles))
      blocks = ceil(channels / 128); test_maxpool_points.py pins it.
      Measured: 256 channels x 2 frames x 512 points 2067 (floor 2048, 99.1%).
    Overreads: the L word of a frame's last channel prefetches row
    (channels, f, 0): up to tiles - ftiles + 1 rows past x.

    ABI: CR2 x  CR3 y  CR4 s_inc  CR5 m_inc  CR6 mcount  CR7 jump
      CR8 dsp (LOW: ds of min(points, 128); HIGH: ds of the last tile's
      lanes)  CR9 clast = channels - 1  CR10 clm = channels - 129
      CR11 ftiles  CR12 frames  CR15 ds_qf
========================================================================== -#}
{%- set ZERO   = "LR0" %}   {#- 0: R_CYCLIC slot 0, mask_shift -#}
{%- set p      = "LR1" %}   {#- x row -#}
{%- set pf     = "LR2" %}   {#- x row (0, f, 0) = f * ftiles -#}
{%- set lane   = "LR3" %}   {#- channel c: the AGG lane (c % 128) -#}
{%- set bendc  = "LR4" %}   {#- last channel of the block -#}
{%- set mcnt   = "LR5" %}   {#- M-word counter -#}
{%- set yrow   = "LR6" %}   {#- y row (f, cb) -#}
{%- set fcnt   = "LR7" %}   {#- f + 1 -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}

    SET {{ZERO}} CR0 ;
    SET {{pf}} CR0 ;
    SET {{fcnt}} CR1 ;;
    SUB {{yrow}} {{ZERO}} CR1 ;;                              {#- yrow = -1 -#}
frame_loop:
    ADD {{p}} {{pf}} CR0 ;
    SUB {{lane}} {{ZERO}} CR1 ;
    SUB {{bendc}} {{ZERO}} CR1 ;;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{ZERO}} ;;                 {#- slot 0 <- x[0, f, 0] -#}
block_loop:
    INC {{bendc}} 128 ;
    INC {{yrow}} 1 ;
    MULT.RC.VE {{ZERO}} CR0 0 {{ZERO}} {{DS}} {{QF}} ;
    ACC.ADD.FIRST ;
    BLT.S {{bendc}} {{cr.clm}} ch_loop ;;                     {#- R_ACC = 0; a full block -#}
    SET {{bendc}} {{cr.clast}} ;;                             {#- the last, partial block -#}
ch_loop:
    ADD {{p}} {{p}} {{cr.s_inc}} ;
    SET {{mcnt}} CR1 ;
    INC {{lane}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{ZERO}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    AGG.MAX.FIRST {{lane}} {{cr.dsp}}.L ;;                    {#- S: tile 0 -#}
m_loop:
    ADD {{p}} {{p}} {{cr.m_inc}} ;
    ADD {{mcnt}} {{mcnt}} CR1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{ZERO}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    AGG.MAX {{lane}} {{cr.dsp}}.L ;
    BLT.S {{mcnt}} {{cr.mcount}} m_loop ;;                    {#- M: tiles 1 .. ftiles - 2 -#}
    ADD {{p}} {{p}} {{cr.jump}} ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{ZERO}} ;
    MULT.RC.VE {{ZERO}} CR1 0 {{ZERO}} {{DS}} {{QF}} ;
    AGG.MAX {{lane}} {{cr.dsp}}.H ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.y}} {{yrow}} ;
    BLT.S {{lane}} {{bendc}} ch_loop ;;                       {#- L: the last tile; next channel's tile 0 -#}
    BLT.S {{lane}} {{cr.clast}} block_loop ;;                 {#- next 128 channels -#}
    ADD {{pf}} {{pf}} {{cr.ftiles}} ;
    ADD {{fcnt}} {{fcnt}} CR1 ;
    BLT.S {{fcnt}} {{cr.frames}} frame_loop ;;                {#- next frame -#}
    HALT ;;
