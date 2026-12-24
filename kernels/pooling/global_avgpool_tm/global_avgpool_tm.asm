{#- ==========================================================================
    global_avgpool_tm.asm -- y[c] = (1 / pixels) SUM_p x[p, c], pixel-major, FP32

    The squeeze of squeeze-excite (RT-1's EfficientNet-B3 MBConv: pool ->
    FC reduce + SiLU -> FC expand + sigmoid -> channel scale) and a CNN's
    global average pool, on conv2d_tm's pixel-major map.
    LAYOUT: x ["pixels", "channels"], row p * T + j (T = ceil(channels / 128)
      tiles), 0 past channels; y [1, "channels"], T rows (gemm_tm's x for
      one token); inv = 1 / pixels in every lane (R0).
    ORDER: tile j outer, pixels inner, one word a row: x[p, j] * inv (R0),
      ACC.ADD (.FIRST at the tile's first pixel), the load of the next row in
      the same word; the tile's last word stores y[j] and loads x[0, j + 1].
      A tile's first word sets q = j (ACTIVATE reads its LR forwarded).
    SLOT FLOOR: one LOAD and one MULT a row (there is no vector add without
      a MULT): met. CYCLES = 4 + T * pixels (3 setup words, HALT), pinned by
      test_global_avgpool_tm.py.
    WHY NOT FUSED INTO THE PRODUCER: the depthwise conv (dwconv2d_tm) stores
      each output row through ACTIVATE; summing it there needs a second R_ACC
      (there is one) or a reload per row, the same MULT word a row as here.
    ABI: CR2 x  CR3 y  CR4 inv  CR5 = T (.L) | pixels (.H)  CR6 = 1, or
      with one tile pixels - 1  CR15 ds(128) | QF. The last tile prefetches row
      T (past x only when pixels = 1); one tile its last row again: row 1
      would stream x a second time.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set TL = cr.dims ~ ".L" %}      {#- tiles -#}
{%- set PP = cr.dims ~ ".H" %}      {#- pixels -#}
{%- set Z = "LR0" %}       {#- 0: R_CYCLIC slot 0, mask shift, inv's row -#}
{%- set one = "LR1" %}
{%- set p = "LR2" %}       {#- the x row loaded next -#}
{%- set c = "LR3" %}       {#- pixels done in the tile -#}
{%- set js = "LR4" %}      {#- tile -#}
{%- set q = "LR5" %}       {#- y row of the tile -#}
{%- set pm2 = "LR6" %}     {#- pixels - 2 -#}
{%- set jl = "LR7" %}      {#- tiles - 1 -#}

    SET {{Z}} CR0 ; SET {{js}} CR0 ; SET {{pm2}} {{PP}} ; LD.MULT.CYCLIC {{Z}} {{cr.x}} {{Z}} ;;
    DEC {{pm2}} 2 ; SET {{jl}} {{TL}} ; SET {{one}} CR1 ; LD.MULT R0 {{Z}} {{cr.inv}} ;;
    DEC {{jl}} 1 ; BEQ {{PP}} {{one}} p1 ;;
tile:
    ADD {{p}} {{js}} {{TL}} ; SET {{c}} CR1 ; SET {{q}} {{js}} ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S CR0 {{pm2}} last ;;
mid:
    ADD {{p}} {{p}} {{TL}} ; INC {{c}} 1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{c}} {{pm2}} mid ;;
last:
    ADD {{p}} {{js}} {{cr.next}} ; ADD {{js}} {{js}} CR1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;                    {#- x[0, j + 1] -#}
    MULT.RC.VV {{Z}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{q}} ;
    BLT.S {{js}} {{jl}} tile ;;
    HALT ;;
{#- pixels = 1: y = x * 1, one word a tile -#}
p1:
    ADD {{p}} {{js}} CR1 ; SET {{q}} {{js}} ; ADD {{js}} {{js}} CR1 ;
    LD.MULT.CYCLIC {{p}} {{cr.x}} {{Z}} ;
    MULT.RC.VV {{Z}} R0 0 {{Z}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{q}} ;
    BLT.S {{js}} {{jl}} p1 ;;
    HALT ;;
