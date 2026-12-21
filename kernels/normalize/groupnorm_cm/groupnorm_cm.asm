{#- ==========================================================================
    groupnorm_cm.asm -- GroupNorm + act on a channel-major cm plane, y[c, q] = act(gamma[c] (x[c, q] - mean_g) rsqrt(var_g + eps) + beta[c]) on the pixels, 0 on the pad ring, FP32

    NoMaD's EfficientNet-B0 GroupNorms (16 channels a group, + silu) on the
    pwconv2d_cm / dwconv2d_cm planes, so the small-channel stages stay
    channel-major. Stats over the valid pixels only: the pad ring is zero,
    adds nothing to the sums, and the count is cpg h w (not the plane size).
    One binary for every shape and act (0 none, 1 relu, 2 mish, 3 silu, 4
    gelu: groupnorm_mish_tm's codes); y may be x's own region (each row is
    read before it is written).

    LAYOUT cm plane (pwconv2d_cm's pack "cm_plane"): channel c is nb rows,
    pixel (i, j) at (i + pad) pitch + pad + j, pitch = w + pad, zero
    elsewhere. gamma, beta ["channels"]: ceil(C / 128) rows, lane c % 128.
      k   scratch (pack.py consts): rows 0 .. nb the blocks' R_MASK slot 0
          (row nb = row 0), row nb + 1 = 1 / (cpg h w), row nb + 2 = eps.
      ws  scratch: 0 sums, 1 -mean, 2 rsqrt, 3 / 4 the group values spread to
          the tile's channel lanes, then per 128-channel tile t the rows
          7 + 2 t = a = gamma rs, 8 + 2 t = bb = beta - a mean.

    PASSES
      stats   the channels' rows are one stream; per row x * 1.0 and x^2
              (MULT.RC.VS), each AGG.SUM'd into R_ACC lane g / 64 + g (one
              x row in R_CYCLIC slot 0, loaded by the x^2 word): 2 words a
              row, + 1 a group.
      final   ten words: -mean = -S / N, var = Q / N - mean^2, rsqrt(var +
              eps) (vectors over the group lanes).
      spread  per tile, per channel ONE word: MULT.RC.VE at element g
              (lane 0 = rs_g, or -mean_g) with DS valid_elements 1 and
              AGG.SUM into lane c: the group value lands in its channels'
              lanes (twice, + 1 a group each); then a = gamma rs, bb = beta +
              a (-mean) (nine words).
      apply   per row 2 words: bb_c broadcast (MULT.EE R1 lane c, masked by
              the block's R_MASK: pads stay 0) .FIRST, then x a_c (R0 lane
              c) ACC.ADD + the act store; per channel 1 word, per tile 3-4.
    CYCLES = 19 + act + 4 C nb + 3 C + 3 G + 16 T (T = ceil(C / 128))
    (test_groupnorm_cm pins it). SLOT FLOOR: MULT, 2 a row in each of the two
    row passes (stats needs x and x^2, apply the masked seed and x a_c):
    4 C nb + what is per channel / group / tile.

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 y, CR4 gamma, CR5 beta, CR6 k, CR7 ws,
    CR8 nb - 1, CR9 C nb - 1, CR10 (.L G - 1, .H cpg), CR11 (.L cpg nb, .H
    cpg nb - 1), CR12 (.L T - 1, .H 128 / cpg), CR13 (.L (C - 1) % 128, .H
    act), CR14 (.L nb + 1, .H 128 nb), CR15 (.L DS every lane, .H DS one
    lane). QF CR0.L. The program sets every LR it reads; R_ACC is seeded
    0 (a loaded x row times 0.0) before the AGG stats.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DSA = "CR15.L" %}
{%- set DS1 = "CR15.H" %}
{%- set QF = "CR0.L" %}
{%- set zero = "LR0" %}
{%- set c128 = "LR1" %}
{%- set xr = "LR2" %}     {#- stats: x row; spread: lane li -#}
{%- set li = "LR2" %}
{%- set g = "LR3" %}      {#- group (+ 128: the -mean row) -#}
{%- set gq = "LR4" %}     {#- stats: 64 + g; spread: in-group lane bound gm -#}
{%- set gm = "LR4" %}
{%- set ge = "LR5" %}     {#- stats: the group's last row; spread: tile last lane -#}
{%- set tl = "LR5" %}
{%- set t = "LR6" %}      {#- tile -#}
{%- set yp = "LR7" %}     {#- y row, pre-offset -1 -#}
{%- set r = "LR8" %}      {#- ws row -#}
{%- set k64 = "LR9" %}
{%- set d = "LR9" %}
{%- set s256 = "LR10" %}
{%- set kr = "LR11" %}
{%- set lb = "LR11" %}    {#- apply: 128 + lane (bb in R1) -#}
{%- set c384 = "LR12" %}
{%- set mp = "LR12" %}    {#- apply: mask row = block -#}
{%- set gt = "LR13" %}    {#- spread: the tile's first group -#}
{%- set yb = "LR13" %}    {#- apply: the tile's last y row -#}
{%- set wa = "LR14" %}    {#- ws row of a / bb -#}
{%- set tmp = "LR15" %}
{%- set FNS = ["identity", "relu", "mish", "silu", "gelu"] %}

{%- macro store(a) %}
{%- if a == 0 or a == 1 -%}
ACTIVATE.QUANTIZE {{FNS[a]}} {{DSA}} {{QF}} {{cr.y}} {{yp}}
{%- else -%}
ACTIVATE.EXACT {{FNS[a]}} {{DSA}} {{cr.y}} {{yp}}
{%- endif -%}
{%- endmacro %}

{%- macro spread(n, base, row) %}
sp{{n}}:
    INC {{li}} 1 ; MULT.RC.VE {{g}} CR1 0 {{zero}} {{DS1}} {{QF}} ; AGG.SUM.FIRST {{li}} {{DS1}} ;
    BLT.S {{li}} {{gm}} sp{{n}} ;;
    INC {{g}} 1 ; ADD {{gm}} {{gm}} CR10.H ; BLT.S {{li}} {{tl}} sp{{n}} ;;
{%- endmacro %}

{%- macro apply(a) %}
tr{{a}}:
    INC {{wa}} 1 ; ADD {{yb}} {{yb}} CR14.H ; LD.MULT R0 {{wa}} {{cr.ws}} ;;
    INC {{wa}} 1 ; SET {{li}} CR0 ; SET {{lb}} {{c128}} ; LD.MULT R1 {{wa}} {{cr.ws}} ;
    BLT.S {{yb}} {{cr.ylast}} w{{a}} ;;
    SET {{yb}} {{cr.ylast}} ;;
w{{a}}:
    ADD {{tmp}} {{yp}} CR1 ; LD.MULT.CYCLIC {{tmp}} {{cr.x}} {{zero}} ;
    MULT.EE {{lb}} CR1 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{yp}} 1 ; INC {{mp}} 1 ; LD.MASK {{mp}} {{cr.k}} ;
    MULT.RC.VE {{zero}} {{li}} 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD ; {{ store(a) }} ;
    BLT.S {{mp}} {{cr.nbm1}} w{{a}} ;;
    INC {{li}} 1 ; INC {{lb}} 1 ; SET {{mp}} CR0 ; BLT.S {{yp}} {{yb}} w{{a}} ;;
    BLT.S {{yp}} {{cr.ylast}} tr{{a}} ;;
    HALT ;;
{%- endmacro %}

{#- ---- stats: R_ACC lane g = SUM x, lane 64 + g = SUM x^2 over group g's rows -#}
    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{xr}} CR0 ;;
    INC {{c128}} 128 ; SET {{g}} CR0 ; SET {{gq}} CR0 ; LD.MULT.CYCLIC {{xr}} {{cr.x}} {{zero}} ;;
    INC {{gq}} 64 ; SET {{ge}} CR11.H ;;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;;
grp:
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DSA}} {{QF}} ; AGG.SUM.FIRST {{g}} {{DSA}} ;;
    INC {{xr}} 1 ; LD.MULT.CYCLIC {{xr}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DSA}} {{QF}} ; AGG.SUM.FIRST {{gq}} {{DSA}} ; BGE.S {{xr}} {{ge}} gnext ;;
sloop:
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DSA}} {{QF}} ; AGG.SUM {{g}} {{DSA}} ;;
    INC {{xr}} 1 ; LD.MULT.CYCLIC {{xr}} {{cr.x}} {{zero}} ;
    MULT.RC.VS {{zero}} 0 {{zero}} {{DSA}} {{QF}} ; AGG.SUM {{gq}} {{DSA}} ; BLT.S {{xr}} {{ge}} sloop ;;
gnext:
    INC {{g}} 1 ; INC {{gq}} 1 ; ADD {{ge}} {{ge}} CR11.L ; BLT.S {{g}} CR10.L grp ;;
{#- ---- final: ws 0 = sums, 1 = -mean, 2 = rsqrt(var + eps); ring: 0 rs, 1 -mean, 2 eps -#}
    SET {{r}} CR1 ; SET {{k64}} CR0 ; SET {{s256}} {{c128}} ;
    ACTIVATE.QUANTIZE identity {{DSA}} {{QF}} {{cr.ws}} {{zero}} ;;
    INC {{k64}} 64 ; ADD {{s256}} {{s256}} {{c128}} ; SET {{kr}} CR14.L ;
    LD.MULT.CYCLIC {{zero}} {{cr.ws}} {{zero}} ;;
    LD.MULT R1 {{kr}} {{cr.k}} ;;
    INC {{kr}} 1 ; LD.MULT.CYCLIC {{kr}} {{cr.k}} {{s256}} ;
    MULT.RC.VE {{zero}} {{c128}} 0 {{zero}} {{DSA}} {{QF}} ; ACC.SUB.FIRST ;
    ACTIVATE.QUANTIZE identity {{DSA}} {{QF}} {{cr.ws}} {{r}} ;;
    LD.MULT.CYCLIC {{r}} {{cr.ws}} {{c128}} ;;
    LD.MULT R0 {{r}} {{cr.ws}} ;;
    MULT.RC.VE {{k64}} {{c128}} 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DSA}} {{QF}} ; ACC.SUB ;;
    INC {{r}} 1 ; MULT.RC.VE {{s256}} CR1 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT rsqrt {{DSA}} {{cr.ws}} {{r}} ;;
    LD.MULT.CYCLIC {{r}} {{cr.ws}} {{zero}} ; SET {{t}} CR0 ; SET {{gt}} CR0 ; SET {{wa}} CR0 ;;
    INC {{wa}} 7 ; ADD {{c384}} {{s256}} {{c128}} ; INC {{r}} 1 ;;
{#- ---- spread, per tile: ws 3 / 4 = rs / -mean in the channel lanes; a, bb -#}
tile:
    SET {{g}} {{gt}} ; SUB {{li}} {{zero}} CR1 ; SET {{gm}} CR10.H ;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;;
    DEC {{gm}} 2 ; SET {{tl}} CR13.L ; BGE.S {{t}} CR12.L spa ;;
    SUB {{tl}} {{c128}} CR1 ;;
{{ spread("a", 0, 3) }}
    ADD {{g}} {{gt}} {{c128}} ; SUB {{li}} {{zero}} CR1 ; SET {{gm}} CR10.H ;
    ACTIVATE.QUANTIZE identity {{DSA}} {{QF}} {{cr.ws}} {{r}} ;;
    DEC {{gm}} 2 ; INC {{r}} 1 ; MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;;
{{ spread("b", 128, 4) }}
    ACTIVATE.QUANTIZE identity {{DSA}} {{QF}} {{cr.ws}} {{r}} ; LD.MULT.CYCLIC {{t}} {{cr.gamma}} {{s256}} ;;
    DEC {{r}} 1 ; LD.MULT R0 {{r}} {{cr.ws}} ;;
    LD.MULT.CYCLIC {{t}} {{cr.beta}} {{s256}} ;
    MULT.RC.VV {{s256}} R0 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DSA}} {{QF}} {{cr.ws}} {{wa}} ;;
    LD.MULT.CYCLIC {{wa}} {{cr.ws}} {{c384}} ;;
    INC {{r}} 1 ; LD.MULT R0 {{r}} {{cr.ws}} ;;
    DEC {{r}} 1 ; MULT.RC.VV {{c384}} R0 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{wa}} 1 ; MULT.RC.VE {{s256}} CR1 0 {{zero}} {{DSA}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DSA}} {{QF}} {{cr.ws}} {{wa}} ;;
    INC {{wa}} 1 ; INC {{t}} 1 ; ADD {{gt}} {{gt}} CR12.H ; BLT.S {{t}} CR12.L tile ;;
{#- ---- apply: wa back to the first a row - 1, yb = -1, mask row 0 -#}
    SET {{wa}} CR0 ; SUB {{yp}} {{zero}} CR1 ; SET {{mp}} CR0 ;;
    INC {{wa}} 6 ; SUB {{yb}} {{zero}} CR1 ; SET {{d}} CR0 ; LD.MASK {{mp}} {{cr.k}} ;;
{%- for a in range(5) %}
    INC {{d}} 1 ; BEQ CR13.H {{d}} tr{{a}} ;;
{%- endfor %}
{%- for a in range(5) %}
{{ apply(a) }}
{%- endfor %}
