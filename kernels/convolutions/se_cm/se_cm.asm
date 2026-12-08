{#- ==========================================================================
    se_cm.asm -- squeeze-excite on cm planes, FP32: pool p[c] = mean of x[c] over the pixels, or fold wbs[o, c] = wb[o, c] sigmoid(z[c]) (bias kept) into pwconv2d_cm's weights

    The MBConv squeeze-excite (EfficientNet-B0 / B3 at 16..240 channels:
    NoMaD, RT-1) for the channel-major path (pwconv2d_cm, dwconv2d_cm,
    groupnorm_cm). One binary, two modes (fold, a CR):
      pool  x is a cm plane (pad ring zero, so the ring adds nothing); p
            ["channels"] (ceil(C / 128) rows, lane c % 128) is the token row
            gemm_tm's SE FCs take (tokens = 1).
      fold  z ["channels"] is FC2's output (gemm_tm, lanes past C zero);
            instead of scaling the depthwise output plane (C nb rows), the
            gate goes into the project conv's weights: wb is pwconv2d_cm's
            packed table (two rows an output channel, the bias at element
            C), wbs the same with column c times sigmoid(z[c]). The project
            then runs pwconv2d_cm on the UNscaled plane with wbs. Exact
            because the MBConv's SE output feeds only the project.
    LAYOUT and scratch: inv (pool) one row of 1 / (h w); e (fold) three rows:
    0.5 at element C of the pair (rows 0 / 1: sigmoid(0) = 0.5 there, so the
    bias multiplier is exactly 1) and row 2 = 1.0 at lane 0 when C = 128
    (the R1 row when z has one row); ws (fold) the two multiplier rows.

    MAPPING
      pool  the planes are one row stream: per row one word, x row (R_CYCLIC
            slot 0, the next row loaded by the same word) times 1 / (h w)
            (R0 lane 0), AGG.SUM into R_ACC lane c; per channel 1 word, per
            128-channel tile a store and a re-seed (R_ACC = 0: a loaded row
            times 0.0).
      fold  the multiplier rows R0, R1 = sigmoid(z) + e (an ACTIVATE.EXACT
            sigmoid and a reload, 7 words a row; R1 = e row 2 when C <= 128),
            then per weight row one word: MULT.RC.VV by R0 / R1, store.
    CYCLES  pool: 4 + C (nb + 1) + 2 T + [T > 1], T = ceil(C / 128).
            fold: 13 + 2 cout + 5 [C > 128].
    (test_se_cm pins both.) SLOT FLOOR: pool MULT + LOAD, one word a row
    (C nb) + 1 a channel (the lane change); fold LOAD, one a weight row.

    ABI (CR0 = 0, CR1 = 1): CR2 x | z, CR3 p | wbs, CR4 inv | wb, CR5 e,
    CR6 ws, CR7 fold, CR8 nb, CR9 nb - 1, CR10 min(C, 128) - 1, CR11 C - 1,
    CR12 C, CR13 C > 128, CR14 2 cout - 2. CR15.L = the default DS, QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set X = cr.z if fold else cr.x %}
{%- set P = cr.wbs if fold else cr.p %}
{%- set INV = cr.wb if fold else cr.inv %}
{%- set zero = "LR0" %}
{%- set c128 = "LR1" %}
{%- set xr = "LR2" %}      {#- pool: x row; fold: weight row -#}
{%- set li = "LR3" %}      {#- pool: channel (= AGG lane) -#}
{%- set cb = "LR4" %}      {#- pool: the channel's last row -#}
{%- set tb = "LR5" %}      {#- pool: the tile's last channel -#}
{%- set pt = "LR6" %}      {#- store row, pre-offset -1 -#}
{%- set r1 = "LR7" %}
    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{xr}} CR0 ; BNE {{cr.fold}} CR0 fold ;;
{#- ---- pool -#}
    INC {{c128}} 128 ; SET {{li}} CR0 ; SET {{cb}} {{cr.nbm1}} ; LD.MULT.CYCLIC {{xr}} {{X}} {{zero}} ;;
    SET {{tb}} {{cr.tb0}} ; SUB {{pt}} {{zero}} CR1 ; LD.MULT R0 {{zero}} {{INV}} ;;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
row:
    INC {{xr}} 1 ; LD.MULT.CYCLIC {{xr}} {{X}} {{zero}} ;
    MULT.RC.VE {{zero}} {{zero}} 0 {{zero}} {{DS}} {{QF}} ; AGG.SUM {{li}} {{DS}} ; BLT.S {{xr}} {{cb}} row ;;
    INC {{li}} 1 ; ADD {{cb}} {{cb}} {{cr.nb}} ; BLT.S {{li}} {{tb}} row ;;
    INC {{pt}} 1 ; ADD {{tb}} {{tb}} {{c128}} ; ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{P}} {{pt}} ;
    BGE.S {{li}} {{cr.cn}} done ;;
    MULT.RC.VE {{zero}} CR0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ; BLT.S {{tb}} {{cr.cm1}} row ;;
    SET {{tb}} {{cr.cm1}} ; B row ;;
{#- ---- fold: R0 / R1 = sigmoid(z) + e, then wbs = wb * R0 / R1 row by row -#}
fold:
    INC {{c128}} 128 ; LD.MULT.CYCLIC {{zero}} {{X}} {{zero}} ;;
    SUB {{pt}} {{zero}} CR1 ; SET {{r1}} CR1 ; LD.MULT.CYCLIC {{zero}} {{cr.e}} {{c128}} ;;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ; ACTIVATE.EXACT sigmoid {{DS}} {{cr.ws}} {{zero}} ;;
    LD.MULT.CYCLIC {{zero}} {{cr.ws}} {{zero}} ;;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.ws}} {{zero}} ;;
    LD.MULT R0 {{zero}} {{cr.ws}} ; BNE {{cr.big}} CR0 big ;;
    ADD {{r1}} {{r1}} CR1 ;;
    LD.MULT R1 {{r1}} {{cr.e}} ;;
prime:
    LD.MULT.CYCLIC {{xr}} {{INV}} {{zero}} ;;
pair:
    INC {{xr}} 1 ; INC {{pt}} 1 ; LD.MULT.CYCLIC {{xr}} {{INV}} {{zero}} ;
    MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{P}} {{pt}} ;;
    INC {{xr}} 1 ; INC {{pt}} 1 ; LD.MULT.CYCLIC {{xr}} {{INV}} {{zero}} ;
    MULT.RC.VV {{zero}} R1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{P}} {{pt}} ; BLT.S {{pt}} {{cr.lp}} pair ;;
    INC {{pt}} 1 ; MULT.RC.VV {{zero}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{P}} {{pt}} ;;
done:
    HALT ;;
big:
    LD.MULT.CYCLIC {{r1}} {{X}} {{zero}} ;;
    LD.MULT.CYCLIC {{r1}} {{cr.e}} {{c128}} ;;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ; ACTIVATE.EXACT sigmoid {{DS}} {{cr.ws}} {{r1}} ;;
    LD.MULT.CYCLIC {{r1}} {{cr.ws}} {{zero}} ;;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.ws}} {{r1}} ;;
    LD.MULT R1 {{r1}} {{cr.ws}} ; B prime ;;
