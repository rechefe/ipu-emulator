{#- ==========================================================================
    patchify_tm.asm -- ViT patch rows from a pixel-major image, patches[t,
    (ky, kx, c)] = img[py P + ky, px P + kx, c], t = py gw + px, FP32

    The on-chip im2col of every ViT patch embedding (SigLIP / DINOv2 /
    CLIP at 224 px, patch 14 or 16): stride = kernel, so the embedding is
    gemm_tm over these rows (in_features = P P C) with torch's Conv2d
    weight permuted to (out, ky, kx, c). One binary for every patch,
    image size and channel count (P C <= 127): all are CRs.

    LAYOUT (kernel.toml)
      img      ["height", "width * channels"]: image row y at rows y rw ..,
               rw = ceil(W C / 128), pixel x channel c at element x C + c
               (HWC, the camera's order; zero past W C).
      patches  ["tokens", "P P C"]: gemm_tm's x, row t ct + j, ct =
               ceil(P P C / 128), feature i = ky S + kx C + c, S = P C.
      masks    (scratch, pack.py) one R_MASK image a kernel row ky: slot 0
               the lanes segment ky covers in its patches row (A), slot 1
               those it spills into the next row (B), slot 2 none.

    MAPPING. Token t's kernel row ky is one run of S contiguous image
    elements (a segment) at row k0 + ky rw, lane m (k0, m: the token's
    first). Its two image rows load into one R_CYCLIC slot pair (0 / 256,
    alternating a segment, so the next segment loads under this one's
    MULTs), and one MULT.RC.VE x 1.0 shifts the whole segment to its
    feature lanes: the window starts at rc = pair + m - s (s: the
    segment's first lane in its patches row), the A mask keeps its lanes,
    ACC.ADD collects it, the same word stores the row. A segment that
    crosses a row end (s + S >= 128) takes a second word: the B mask, rc
    + 128, ACC.ADD.FIRST starts the next row (zero when it ends exactly
    there; the store then writes a row the next token rewrites, or the
    one overhead row past the last token).

    WORDS a token: 3 (row 0 mask, the first pair, R_ACC = 0 under mask
    slot 2), then per segment 3 (P body: A + the next segment's loads;
    S body: A, B + the loads), the last one 2 (the exit test is in word
    2), then 2 to advance (m += S, k0 += carry, yb += ct). A patch row's
    end adds 2, + 1 when its last token carried.
      CYCLES = 4 + tokens (3 P + 4) + gh (2 + cl)
    cl = [(gw - 1) S % 128 + S >= 128]; pinned by test_patchify_tm.py.
    224 x 224, P 14: 11,828 (46 a token); P 16: 10,238. The patch GEMM
    (gemm_tm, 588 -> 768 + bias, 256 tokens) is 913,161: +1.3%.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 img, CR3 patches, CR4 masks, CR5 (.L rw, .H S), CR6 (.L S - 128,
      .H 256 - S), CR7 (.L 384 - S, .H P - 1), CR8 (.L 128 - 2 S, .H 256 -
      2 S), CR9 (.L 128, .H 256), CR10 (.L gw, .H ct), CR11 P rw, CR12
      gh P rw, CR13 (.L 128 - S). DS CR15.L (every lane), QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R_CYCLIC / R_MASK at cycle start (load
    one word ahead). The dispatch tests the OLD s against a threshold that
    already counts this segment's step (s + S >= 128 - S, P body).
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set RW = cr.c_seg ~ ".L" %}
{%- set SEG = cr.c_seg ~ ".H" %}
{%- set SEG_S = cr.c_rc ~ ".L" %}      {#- S - 128: s's step after a crossing -#}
{%- set RC_P = cr.c_rc ~ ".H" %}       {#- 256 - S: rc's step, P body -#}
{%- set RC_S = cr.c_rcs ~ ".L" %}      {#- 384 - S: rc's step, S body -#}
{%- set LAST = cr.c_rcs ~ ".H" %}      {#- P - 1 -#}
{%- set THR_P = cr.c_thr ~ ".L" %}
{%- set THR_S = cr.c_thr ~ ".H" %}
{%- set C128 = cr.c_lane ~ ".L" %}
{%- set C256 = cr.c_lane ~ ".H" %}
{%- set GW = cr.c_tok ~ ".L" %}
{%- set CT = cr.c_tok ~ ".H" %}
{%- set NOCARRY = cr.c_m ~ ".L" %}     {#- 128 - S -#}
{%- set zero = "LR0" %}    {#- 0: mask shift -#}
{%- set ka = "LR1" %}      {#- the segment's first image row -#}
{%- set kb = "LR2" %}      {#- ka + 1 -#}
{%- set lb0 = "LR3" %}     {#- its R_CYCLIC slot pair: 0 / 256 -#}
{%- set lb1 = "LR4" %}     {#- lb0 + 128 -#}
{%- set rca = "LR5" %}     {#- A's window start, mod 512 -#}
{%- set rcb = "LR6" %}     {#- B's: rca + 128 -#}
{%- set s = "LR7" %}       {#- the segment's first lane in its patches row -#}
{%- set mk = "LR8" %}      {#- ky = the masks row -#}
{%- set yp = "LR9" %}      {#- the patches row -#}
{%- set c256 = "LR10" %}   {#- 256 (SUB needs an LR) -#}
{%- set k0 = "LR11" %}     {#- the token's first image row -#}
{%- set m = "LR12" %}      {#- the token's first lane -#}
{%- set px = "LR13" %}     {#- the token's column -#}
{%- set yb = "LR14" %}     {#- the token's first patches row -#}
{%- set krow = "LR15" %}   {#- the patch row's first image row -#}

{%- macro word_a() -%}
ADD {{ka}} {{ka}} {{RW}} ; SUB {{lb0}} {{c256}} {{lb0}} ;
    LD.MULT.CYCLIC {{ka}} {{cr.img}} {{lb0}} ;
    MULT.RC.VE {{rca}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.patches}} {{yp}}
{%- endmacro %}
{%- macro word_a_s() -%}
ADD {{ka}} {{ka}} {{RW}} ; SUB {{lb0}} {{c256}} {{lb0}} ; ADD {{rcb}} {{rca}} {{C128}} ;
    LD.MULT.CYCLIC {{ka}} {{cr.img}} {{lb0}} ;
    MULT.RC.VE {{rca}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.patches}} {{yp}}
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{c256}} {{C256}} ; SET {{px}} CR0 ;;
    SET {{m}} CR0 ; SET {{yb}} CR0 ; SET {{krow}} CR0 ;;
    SET {{k0}} CR0 ;;
tok:
    SET {{mk}} CR0 ; SET {{ka}} {{k0}} ; SET {{lb0}} CR0 ;
    LD.MASK {{mk}} {{cr.masks}} ;;
    ADD {{kb}} {{ka}} CR1 ; SET {{lb1}} {{C128}} ; SET {{s}} CR0 ;
    LD.MULT.CYCLIC {{ka}} {{cr.img}} {{lb0}} ;
    MULT.RC.VE {{lb0}} CR1 2 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    SET {{rca}} {{m}} ; SET {{yp}} {{yb}} ;
    LD.MULT.CYCLIC {{kb}} {{cr.img}} {{lb1}} ;;
p_body:
    {{ word_a() }} ;;
    ADD {{kb}} {{ka}} CR1 ; ADD {{lb1}} {{lb0}} {{C128}} ;
    LD.MULT.CYCLIC {{kb}} {{cr.img}} {{lb1}} ;
    BEQ {{mk}} {{LAST}} done ;;
    INC {{mk}} 1 ; ADD {{s}} {{s}} {{SEG}} ; ADD {{rca}} {{rca}} {{RC_P}} ;
    LD.MASK {{mk}} {{cr.masks}} ;
    BLT.S {{s}} {{THR_P}} p_body ;;
s_body:
    {{ word_a_s() }} ;;
s_b:
    ADD {{kb}} {{ka}} CR1 ; ADD {{lb1}} {{lb0}} {{C128}} ; INC {{yp}} 1 ;
    LD.MULT.CYCLIC {{kb}} {{cr.img}} {{lb1}} ;
    MULT.RC.VE {{rcb}} CR1 1 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{cr.patches}} {{yp}} ;
    BEQ {{mk}} {{LAST}} done ;;
    INC {{mk}} 1 ; ADD {{s}} {{s}} {{SEG_S}} ; ADD {{rca}} {{rca}} {{RC_S}} ;
    LD.MASK {{mk}} {{cr.masks}} ;
    BLT.S {{s}} {{THR_S}} p_body ;;
    {#- S after S: s_body's first word again, then its B word #}
    {{ word_a_s() }} ;
    B s_b ;;
done:
    INC {{px}} 1 ; ADD {{m}} {{m}} {{SEG}} ; ADD {{yb}} {{yb}} {{CT}} ;
    BLT.S {{m}} {{NOCARRY}} nocarry ;;
    SUB {{m}} {{m}} {{C128}} ; INC {{k0}} 1 ;
    BLT.S {{px}} {{GW}} tok ;;
nocarry:
    BLT.S {{px}} {{GW}} tok ;;
    SET {{px}} CR0 ; SET {{m}} CR0 ; ADD {{krow}} {{krow}} {{cr.prw}} ;;
    SET {{k0}} {{krow}} ;
    BLT.S {{krow}} {{cr.kend}} tok ;;
    HALT ;;
