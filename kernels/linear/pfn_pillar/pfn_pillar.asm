{#- ==========================================================================
    pfn_pillar.asm -- PointPillars' pillar feature net, FP32: per pillar
    y[o] = max over its max_points points p of relu(W f_p + b)[o], f_p the
    9 augmented features (x y z r, minus the point mean, minus the pillar
    centre), zero for the padding points past the pillar's n.

    ONE BINARY FOR EVERY SHAPE: pillars and cout are CRs; no Jinja branches.

    THE FOLD (pack.py, gen.py). With u = x - cx, v = y - cy the features are
    linear in (u, v, z, r) plus a per-pillar constant:
      W f + b = W' [u v z r] + c,   c = b + Wc s,   s = (cx, cx-mx, cy, cy-my, mz)
    so a real point costs 4 MACs a channel, not 9. A padding point (all 9
    features 0) gives b, which is not W' 0 + c; the host fills the lanes
    past n with copies of real points (the max cannot tell) and the padding
    enters as a floor: y = relu(max(max_p W' x_p + c, floor)), floor = b if
    n < max_points else -BIG. max then + c: R_ACC is seeded with
    f = floor - c, AGG.MAX folds each channel's max into it, + c.

    LAYOUT (rows)
      x    4 rows a pillar, row 4 P + k = u, v, z, r of its points, one a
           lane (all 128 lanes real or copies)
      st   1 row a pillar: s0..s4, 1, -s0..-s4, -BIG (full) or 0, n
           (pack.py pfn_stats, from the host's cx, cy, point mean, n)
      wb   6 rows (pack.py): rows 0, 1 = W' (element 4 o + k), rows 2..5 =
           the 64-element segments Wc0..Wc4, b, ones, 0
      cf   scratch, row 2 P = c, 2 P + 1 = f (phase A)
      z    scratch, z'_o = W' x (a channel's points in the lanes) at row 127 + o
      y    1 row a pillar, the cout channels in lanes 0 .. cout - 1, the rest 0

    PHASE A (12 words a pillar). R_CYCLIC = the 8 segments, R0 = the st row:
      c = b * 1 + SUM_k Wc_k s_k (6 MULT.RC.VE, window 64 k, scalar st[k]),
      f = SUM_k Wc_k (-s_k) + ones * (-BIG (1 - pad)) (6 more).
    PHASE B (5 cout + 2 words a pillar). R0, R1 = W' all the way.
      stage 1, per channel o, 4 words: MULT.RC.VE feature row k (R_CYCLIC
        slot k) by W'[o, k], ACC.ADD; the 4th stores z'_o (ACTIVATE
        identity). The words of o = 0 .. cout - 2 reload the pillar's
        feature rows (the same rows: the first channel needs them just in
        time); the last channel's words load f, c and z'_0 instead.
      S: R_ACC = f.  A_o: z'_o x 1.0, AGG.MAX into lane o (the load row
        128 + o of z'_{o+1}, % 128), cout words, z' through slot 2.
      E: R_ACC += c, ACTIVATE relu (cout lanes) -> y row P; loads the next
        pillar's feature row 0.
    SLOT FLOOR. MULT and ACC: 4 MACs + 1 AGG a (pillar, channel) is the
    mapping's floor (AGG needs z' in MULT_RES, so a word apart from the
    MACs); the +2 a pillar are the seed and + c words.
      cycles = 11 + 12 pillars + (5 cout + 2) pillars
      PointPillars (12,000 pillars, cout 64): 4,008,011 vs gemm_tm (in 9,
      out 64, bias, relu) over the 1.2 M points by its pinned formula
      (16,803,516) + at least one ACC.MAX word a point row and 4 a pillar
      (1,248,000): 18,051,516, 4.5x (test_pfn_pillar).

    ABI: CR2 x  CR3 st  CR4 wb  CR5 y  CR6 cf  CR7 z  CR8 pillars
      CR9 cout + 124  CR10 cout + 126  CR11 ds_out (.L ds(cout))  CR12 pillars - 1
      CR13 (.L 128, .H 256)  CR14 (.L 384, .H 126)  CR15 ds_qf
    Word rules: LR and COND read LRs at cycle start, the other slots after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC at cycle start.
========================================================================== -#}
{%- set ZERO = "LR0" %}    {#- 0: slot 0, mask_shift -#}
{%- set S1   = "LR1" %}    {#- 128 -#}
{%- set S2   = "LR2" %}    {#- 256 -#}
{%- set S3   = "LR3" %}    {#- 384 -#}
{%- set K126 = "LR4" %}    {#- 126 -#}
{%- set rc   = "LR5" %}    {#- phase A: segment window -#}
{%- set s    = "LR6" %}    {#- phase A: st element -#}
{%- set cfp  = "LR7" %}    {#- cf row -#}
{%- set stp  = "LR8" %}    {#- phase A: st row -#}
{%- set w    = "LR9" %}    {#- phase B: W' scalar 4 o + k -#}
{%- set xq   = "LR10" %}   {#- x row -#}
{%- set zp   = "LR11" %}   {#- z' store row 127 + o -#}
{%- set q    = "LR12" %}   {#- z' load row / AGG lane -#}
{%- set yp   = "LR13" %}   {#- y row -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.H" %}
{%- set OUT = "CR11.L" %}
{%- macro ve(win, src) -%}
MULT.RC.VE {{win}} {{src}} 0 {{ZERO}} {{DS}} {{QF}}
{%- endmacro %}

{#- ---- phase A: c and f of every pillar ---- -#}
    SET {{ZERO}} CR0 ;
    SET {{S1}} CR13.L ;
    SET {{S2}} CR13.H ;;
    SET {{S3}} CR14.L ;
    SET {{K126}} CR14.H ;
    SET {{stp}} CR0 ;;
    SET {{rc}} CR1 ;
    SET {{cfp}} CR0 ;
    LD.MULT R0 {{stp}} {{cr.st}} ;;                           {#- st row 0 -#}
    INC {{rc}} 1 ;
    DEC {{cfp}} 1 ;
    LD.MULT.CYCLIC {{rc}} {{cr.wb}} {{ZERO}} ;;               {#- the segments: wb rows 2 .. 5 -#}
{%- for slot in (S1, S2, S3) %}
    INC {{rc}} 1 ;
    LD.MULT.CYCLIC {{rc}} {{cr.wb}} {{slot}} ;;
{%- endfor %}
a_loop:
    SET {{rc}} CR0 ;
    SET {{s}} CR0 ;
    {{ve(rc, s)}} ;
    ACC.ADD.FIRST ;;                                          {#- c: Wc0 s0 -#}
{%- for i in range(4) %}
    INC {{rc}} 64 ;
    INC {{s}} 1 ;
    {{ve(rc, s)}} ;
    ACC.ADD ;;                                                {#- Wc{{i + 1}} s{{i + 1}} -#}
{%- endfor %}
    INC {{rc}} 64 ;
    INC {{s}} 1 ;
    INC {{cfp}} 1 ;
    {{ve(rc, s)}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.cf}} {{cfp}} ;;   {#- + b * 1: c -> row 2 P -#}
    SET {{rc}} CR0 ;
    INC {{s}} 1 ;
    {{ve(rc, s)}} ;
    ACC.ADD.FIRST ;;                                          {#- f: Wc0 (-s0) -#}
{%- for i in range(3) %}
    INC {{rc}} 64 ;
    INC {{s}} 1 ;
    {{ve(rc, s)}} ;
    ACC.ADD ;;
{%- endfor %}
    INC {{rc}} 64 ;
    INC {{s}} 1 ;
    INC {{stp}} 1 ;
    {{ve(rc, s)}} ;
    ACC.ADD ;;                                                {#- Wc4 (-s4) -#}
    INC {{rc}} 128 ;
    INC {{s}} 1 ;
    INC {{cfp}} 1 ;
    LD.MULT R0 {{stp}} {{cr.st}} ;
    {{ve(rc, s)}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.cf}} {{cfp}} ;
    BLT.S {{stp}} {{cr.pillars}} a_loop ;;                    {#- + ones * -BIG (1 - pad): f -> row 2 P + 1 -#}

{#- ---- phase B ---- -#}
    SET {{w}} CR1 ;
    SET {{xq}} CR0 ;
    SUB {{yp}} {{ZERO}} CR1 ;
    LD.MULT R0 {{ZERO}} {{cr.wb}} ;;                          {#- W' 0 .. 127 -#}
    SET {{zp}} {{K126}} ;
    ADD {{q}} {{K126}} CR1 ;
    SUB {{cfp}} {{ZERO}} CR1 ;
    LD.MULT R1 {{w}} {{cr.wb}} ;;                             {#- W' 128 .. 255 -#}
    DEC {{cfp}} 1 ;
    SUB {{w}} {{ZERO}} CR1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{ZERO}} ;;                {#- pillar 0's u -#}
s1_loop:
    INC {{w}} 1 ;
    INC {{xq}} 1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{S1}} ;
    {{ve(ZERO, w)}} ;
    ACC.ADD.FIRST ;;
    INC {{w}} 1 ;
    INC {{xq}} 1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{S2}} ;
    {{ve(S1, w)}} ;
    ACC.ADD ;;
    INC {{w}} 1 ;
    INC {{xq}} 1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{S3}} ;
    {{ve(S2, w)}} ;
    ACC.ADD ;;
    INC {{w}} 1 ;
    DEC {{xq}} 3 ;
    INC {{zp}} 1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{ZERO}} ;
    {{ve(S3, w)}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.z}} {{zp}} ;
    BLT.S {{zp}} {{cr.b1}} s1_loop ;;                         {#- z'_o; channels 0 .. cout - 2 -#}
    INC {{w}} 1 ;
    INC {{cfp}} 3 ;
    LD.MULT.CYCLIC {{cfp}} {{cr.cf}} {{ZERO}} ;
    {{ve(ZERO, w)}} ;
    ACC.ADD.FIRST ;;                                          {#- the last channel; f -> slot 0 -#}
    INC {{w}} 1 ;
    DEC {{cfp}} 1 ;
    LD.MULT.CYCLIC {{cfp}} {{cr.cf}} {{S1}} ;
    {{ve(S1, w)}} ;
    ACC.ADD ;;                                                {#- c -> slot 1 -#}
    INC {{w}} 1 ;
    LD.MULT.CYCLIC {{q}} {{cr.z}} {{S2}} ;
    {{ve(S2, w)}} ;
    ACC.ADD ;;                                                {#- z'_0 -> slot 2 -#}
    INC {{w}} 1 ;
    INC {{zp}} 1 ;
    {{ve(S3, w)}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.z}} {{zp}} ;;
    SUB {{w}} {{ZERO}} CR1 ;
    SET {{zp}} {{K126}} ;
    INC {{yp}} 1 ;
    {{ve(ZERO, "CR1")}} ;
    ACC.ADD.FIRST ;;                                          {#- S: R_ACC = f -#}
agg_loop:
    INC {{q}} 1 ;
    LD.MULT.CYCLIC {{q}} {{cr.z}} {{S2}} ;
    {{ve(S2, "CR1")}} ;
    AGG.MAX {{q}} {{DS}} ;
    BLT.S {{q}} {{cr.b2}} agg_loop ;;                         {#- A_o: lane o = max(z'_o, f_o) -#}
    INC {{xq}} 4 ;
    ADD {{q}} {{K126}} CR1 ;
    LD.MULT.CYCLIC {{xq}} {{cr.x}} {{ZERO}} ;
    {{ve(S1, "CR1")}} ;
    ACC.ADD ;
    ACTIVATE.QUANTIZE relu {{OUT}} {{QF}} {{cr.y}} {{yp}} ;
    BLT.S {{yp}} {{cr.plast}} s1_loop ;;                   {#- E: + c, relu -> y; next pillar's u -#}
    HALT ;;
