{#- ==========================================================================
    spatial_softmax_tm.asm -- spatial softmax keypoints, FP32

    Diffusion Policy / robomimic's SpatialSoftmax on a pixel-major [H * W, C]
    map (conv2d_tm / gemm_tm's layout, channels in the lanes), per channel c:
        s[p, c] = softmax over the N = H * W pixels of x[p, c] / temperature
        E[x][c] = SUM_p s[p, c] * px[p],   E[y][c] = SUM_p s[p, c] * py[p]
    computed as num / den with e[p] = 2^(l2e * x[p] - l2e * max_p x) (l2e =
    log2(e) / temperature), den = SUM e[p], numx = SUM e[p] px[p], numy =
    SUM e[p] py[p], E = num * (1 / den): softmax_columns' passes, with the
    normalise pass replaced by the two weighted reductions.

    LAYOUT (a CR holds a table ID; every row offset is an LR):
      x    ["H * W", "channels"]: row p * tiles + j holds channels 128 j ..
           of pixel p = h * W + w (lanes past channels 0).
      pos  [2, "H * W"]: row 0 px[p] in lane p, row 1 py[p] (N <= 128), the
           host's constant grid (robomimic: linspace(-1, 1) over W, H).
      y    [2, "channels"]: rows 0 .. tiles - 1 E[x], rows tiles .. E[y]
           (= [1, 2C] token-major when 128 divides C).
      buf  row 0 l2e max, 1 1 / den, 2 numx, 3 numy, 4 .. 3 + N e[p].
    R0 = px, R1 = py (Ra lane p = px[p], 128 + p = py[p]): MULT.RC.VE's LR
    scalar select reads them by pixel index.
    LIMITS: 2 <= N = H * W <= 128 (kernel.toml's n_ok refuses the rest): a
    pixel's px / py are one lane of R0 / R1, and the passes need a first and
    a last pixel word.

    PASSES per tile j (k is the pixel; one MULT a word, at its floor):
      max   l2e * x[k] (MULT.RC.VE by the CR constant), ACC.MAX; N words + 1.
      exp   l2e * x[k] - m -> exp2 -> e[k]; 2 words a pixel + 1.
      den   SUM e[k] (* CR1), its last word stores 1 / den; N words.
      numx  SUM e[k] * px[k]; N words. Then R0 = 1 / den (1 word).
      numy  SUM e[k] * py[k]; N words.
      out   numx * (1 / den) -> y[j], numy * (1 / den) -> y[tiles + j],
            reloading R0 = px; 2 words.
      Each pass's last word loads the next pass's first row.

    CYCLES = 6 + tiles * (6 N + 5) (test_spatial_softmax_tm pins it). Diffusion
      Policy (3 x 3 map): 32 keypoints 65, 512 channels 242.

    ABI (CR0 = 0, CR1 = 1 hardwired): CR2 x, CR3 y, CR4 pos, CR5 buf, CR6 =
      tiles (.L) | N (.H), CR7 l2e (an FP32 constant), CR15 DS (.L) | QF (.H).
      The program sets every LR it reads.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set TL = cr.dims ~ ".L" %}       {#- tiles -#}
{%- set NN = cr.dims ~ ".H" %}       {#- N = H * W -#}
{%- set L2E = cr.l2e %}
{%- set zero = "LR0" %}
{%- set c128 = "LR1" %}
{%- set c256 = "LR2" %}
{%- set four = "LR3" %}    {#- buf row of e[0] -#}
{%- set one = "LR4" %}     {#- buf row of 1 / den -#}
{%- set two = "LR5" %}     {#- numx -#}
{%- set three = "LR6" %}   {#- numy -#}
{%- set j = "LR7" %}       {#- tile -#}
{%- set tl1 = "LR8" %}     {#- tiles - 1 -#}
{%- set yt = "LR9" %}      {#- tiles + j: the E[y] row -#}
{%- set p = "LR10" %}      {#- x row -#}
{%- set c = "LR11" %}      {#- pixel counter (branches read it a word late) -#}
{%- set q = "LR12" %}      {#- buf row of e -#}
{%- set ix = "LR13" %}     {#- Ra index of the pixel's px (k) or py (128 + k) -#}

    SET {{zero}} CR0 ; SET {{c128}} CR0 ; SET {{four}} CR0 ;;
    INC {{c128}} 128 ; INC {{four}} 4 ; SET {{one}} CR1 ;;
    ADD {{c256}} {{c128}} {{c128}} ; ADD {{two}} {{one}} {{one}} ; SET {{j}} CR0 ;
    LD.MULT R0 {{zero}} {{cr.pos}} ;;                         {#- R0 = px -#}
    ADD {{three}} {{two}} {{one}} ; SET {{tl1}} {{TL}} ; SET {{yt}} {{TL}} ;
    LD.MULT R1 {{one}} {{cr.pos}} ;;                          {#- R1 = py -#}
    DEC {{tl1}} 1 ; DEC {{yt}} 1 ;;

tile:
{#- ---- max: R_ACC = max_k l2e * x[k] -> buf[0] ------------------------------ -#}
    SET {{p}} {{j}} ; SET {{c}} {{three}} ; INC {{yt}} 1 ;
    LD.MULT.CYCLIC {{j}} {{cr.x}} {{zero}} ;;                 {#- slot 0 = x[0] -#}
    ADD {{p}} {{p}} {{TL}} ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{L2E}} 0 {{zero}} {{DS}} {{QF}} ; ACC.MAX.FIRST ;
    BGE.S {{two}} {{NN}} max_last ;;
max_mid:
    ADD {{p}} {{p}} {{TL}} ; INC {{c}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{zero}} {{L2E}} 0 {{zero}} {{DS}} {{QF}} ; ACC.MAX ;
    BLT.S {{c}} {{NN}} max_mid ;;                             {#- c = k + 2 -#}
max_last:
    LD.MULT.CYCLIC {{j}} {{cr.x}} {{zero}} ;                  {#- x[0] again -#}
    MULT.RC.VE {{zero}} {{L2E}} 0 {{zero}} {{DS}} {{QF}} ; ACC.MAX ;
    ACTIVATE.EXACT identity {{DS}} {{cr.buf}} {{zero}} ;;

{#- ---- exp: e[k] = exp2(l2e * x[k] - m) -> buf[4 + k] ------------------------ -#}
    SET {{q}} {{three}} ; SET {{c}} CR1 ; SET {{p}} {{j}} ;
    LD.MULT.CYCLIC {{zero}} {{cr.buf}} {{c128}} ;;            {#- slot 1 = m -#}
exp_a:
    INC {{q}} 1 ; ADD {{p}} {{p}} {{TL}} ;
    MULT.RC.VE {{zero}} {{L2E}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{c}} {{NN}} exp_last ;;                            {#- c = k + 1 -#}
    INC {{c}} 1 ; LD.MULT.CYCLIC {{p}} {{cr.x}} {{zero}} ;
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{DS}} {{cr.buf}} {{q}} ; B exp_a ;;
exp_last:
    LD.MULT.CYCLIC {{four}} {{cr.buf}} {{zero}} ;             {#- slot 0 = e[0] -#}
    MULT.RC.VE {{c128}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.SUB ;
    ACTIVATE.EXACT exp2 {{DS}} {{cr.buf}} {{q}} ;;

{#- ---- the three reductions over e[k]: a scalar src (CR1, or ix: px / py) ---- -#}
{%- macro reduce(name, src, ix0, fn, row, next_row, next_slot) %}
    ADD {{q}} {{four}} CR1 ; SET {{c}} {{three}} ; SET {{ix}} {{ix0}} ;
    LD.MULT.CYCLIC {{q}} {{cr.buf}} {{zero}} ;
    MULT.RC.VE {{zero}} {{src}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    BGE.S {{two}} {{NN}} {{name}}_last ;;
{{name}}_mid:
    INC {{q}} 1 ; INC {{c}} 1 ; INC {{ix}} 1 ; LD.MULT.CYCLIC {{q}} {{cr.buf}} {{zero}} ;
    MULT.RC.VE {{zero}} {{src}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    BLT.S {{c}} {{NN}} {{name}}_mid ;;                        {#- c = k + 2 -#}
{{name}}_last:
    INC {{ix}} 1 ; LD.MULT.CYCLIC {{next_row}} {{cr.buf}} {{next_slot}} ;
    MULT.RC.VE {{zero}} {{src}} 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.EXACT {{fn}} {{DS}} {{cr.buf}} {{row}} ;;
{%- endmacro %}
{{- reduce("den", "CR1", "CR0", "reciprocal", one, four, zero) }}
{{- reduce("numx", ix, "CR0", "identity", two, four, zero) }}
    LD.MULT R0 {{one}} {{cr.buf}} ;;                          {#- R0 = 1 / den -#}
{{- reduce("numy", ix, c128, "identity", three, two, c128) }}

{#- ---- out: E[x] -> y[j], E[y] -> y[tiles + j]; R0 = px again ---------------- -#}
    LD.MULT.CYCLIC {{three}} {{cr.buf}} {{c256}} ;
    MULT.RC.VV {{c128}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{j}} ;;
    INC {{j}} 1 ; LD.MULT R0 {{zero}} {{cr.pos}} ;
    MULT.RC.VV {{c256}} R0 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.EXACT identity {{DS}} {{cr.y}} {{yt}} ;
    BLT.S {{j}} {{tl1}} tile ;;
    HALT ;;
