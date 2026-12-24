{#- ==========================================================================
    channel_scale_rows.asm -- out[t, c] = gate(s[c]) * x[t, c], gate none / sigmoid, FP32

    The excite of squeeze-excite: s = FC-expand(SiLU(FC-reduce(pool(x))))
    (global_avgpool_tm, then gemm_tm twice, tokens = 1), the sigmoid fused
    here; with gate 0 any per-channel rescale of a token- / pixel-major map.
    LAYOUT: x, out ["rows", "features"], row t * T + j (T = ceil(features /
      128) tiles), 0 past features; s [1, "features"], T rows; g scratch, T
      rows. In place: bind out's CR to x's table (each x row is read one word
      before its out row is written, never again).
    PASSES
      G  g[j] = gate(s[j] * 1.0), one word a tile (two copies, one per
         gate, picked by a branch in the first word; both run the same words).
      E  blocks of 2048 x rows (3 banks; one tile: all of them), so x and out
         are walked once, not once a tile; in a block
         tile j outer, rows inner: g[j] in R1 (one word a tile: the load
         slot streams x in every other word), then one word a row: x_t * R1,
         stored in the same word (ACTIVATE reads R_ACC forwarded), the next
         row loaded in that word.
    SLOT FLOOR: one LOAD and one MULT a row: met. CYCLES = 4 + T (rows + 1 +
      blocks) (setup, the block's end and HALT; G one word a tile; E one a
      tile of a block) + 2 a block past the first (+ 1: the last one's size),
      pinned by test_channel_scale_rows.py.
    FUSING INTO THE NEXT 1x1 CONV instead (w'[o, i] = w[o, i] g[i]) costs
      ceil(cout / 128) (cin + 1) words against rows * ceil(cin / 128) here:
      cheaper on RT-1's early 150 x 150 / 75 x 75 maps, dearer on the late
      ones; both are ~1% of the encoder (the report has the numbers).
    ABI: CR2 x  CR3 s  CR4 g  CR5 out  CR6 T  CR7 the x step to the next
      tile (.L a full block, .H the last)  CR8 a block's rows t - 1  CR9 = T -
      1 (.L) | gate (.H)  CR10 the last block's - 1 (.L) | a block's x rows - T
      (.H)  CR11 its first x row  CR12 where its last prefetch lands  CR15
      ds(128) | QF. G reads s row T (one past), a block's last tile prefetches
      its x row T (past x only when rows = 1).
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set TM1 = cr.modes ~ ".L" %}
{%- set GATE = cr.modes ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, mask shift -#}
{%- set k = "LR1" %}      {#- G: the s row in slot 0 -#}
{%- set p = "LR2" %}      {#- the x row loaded next -#}
{%- set q = "LR3" %}      {#- the g / out row stored -#}
{%- set lane = "LR4" %}   {#- rows done in the tile -#}
{%- set j = "LR5" %}      {#- tile -#}
{%- set n = "LR6" %}      {#- the block's rows - 1 -#}
{%- set bk = "LR7" %}     {#- its step to the next tile -#}

    SET {{Z}} CR0 ; SET {{k}} CR0 ; SET {{bk}} {{cr.h_bk}}.L ; LD.MULT.CYCLIC {{Z}} {{cr.s}} {{Z}} ; BNE {{GATE}} CR0.L g_sig ;;
{%- for fn, label in (("identity", "g_id"), ("sigmoid", "g_sig")) %}
{{label}}:
    ADD {{k}} {{k}} CR1 ; SET {{q}} {{k}} ; LD.MULT.CYCLIC {{k}} {{cr.s}} {{Z}} ;
    MULT.RC.VE {{Z}} CR1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.g}} {{q}} ;
    BLT.S {{k}} {{TM1}} {{label}} ;;
    SET {{p}} CR0 ; SET {{j}} CR0 ; SET {{n}} {{cr.nm1}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} {{ "; B tile " if fn == "identity" else "" }};;
{%- endfor %}
tile:
    SET {{lane}} CR1 ; LD.MULT R1 {{j}} {{cr.g}} ; BEQ {{n}} CR0 last ;;   {#- the branch reads lane before the INC -#}
body:
    INC {{lane}} 1 ; SET {{q}} {{p}} ; ADD {{p}} {{p}} {{cr.tiles}} ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.out}} {{q}} ;
    BLT.S {{lane}} {{n}} body ;;
last:
    SET {{q}} {{p}} ; ADD {{p}} {{p}} {{bk}} ; INC {{j}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R1 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.out}} {{q}} ;
    BLT.S {{j}} {{TM1}} tile ;;
    ADD {{p}} {{p}} {{cr.h_n}}.H ; SET {{j}} CR0 ; BLT.S {{p}} {{cr.pend}} block ;;
    HALT ;;
block:
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ; BLT.S {{p}} {{cr.lastf}} tile ;;
    SET {{n}} {{cr.h_n}}.L ; SET {{bk}} {{cr.h_bk}}.H ; B tile ;;
