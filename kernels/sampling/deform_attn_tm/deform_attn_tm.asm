{#- ==========================================================================
    deform_attn_tm.asm -- multi-scale deformable attention, out[q, 32 h + c] = SUM_l SUM_p w[q, h, l, p] bilinear(V_l[h, c], loc[q, h, l, p]), 8 heads x 32, 3 levels, 4 points, exact (grid_sample, align_corners=False, zero padding), FP32.

    A gather is ISA-blocked (no data-dependent address), so every sample is
    DENSE: per (query q, head h, level l) the sampling map over the level's
    H x W keys, S[y, x] = SUM_p a_p(y) tx_p(x), with tx_p(x) = tent(x + 0.5 -
    px_p) and a_p(y) = w_p tent(y + 0.5 - py_p), tent(d) = relu(1 - |d|): the
    bilinear weights, zero off the image (the zero padding). Then out =
    S . V^T as lane dot products (attn_v_hd's P.V). S is separable, so it is
    built from 24 tent rows a (q, h) and one rank-4 row a y; only the P.V
    pays the dense H W 32 MACs.

    Per query: pixel coordinates P (2 rows, element 2 e + axis of point e =
    (3 h + l) 4 + p, element 255 = -1): P = G off + Dx cx + Dy cy, G = Kx w +
    Ky h (cst rows, tables.py). Per (q, h, l):
    1. Tents, 6 MULT words each: D = A - s (A = i + 0.5, BIG past the level);
       M = max(D, -D) - 1 = |d| - 1; then relu(-M) for x, relu(-w M) for y
       (ACC.SUB.FIRST): tx_p and a_p rows (work 20..23, 24..27).
    2. Rows: C_y = SUM_p a_p(y) tx_p, 4 words a row (tx_p in the 4 R_CYCLIC
       slots, a_p(y) an element of R0 / R1, reloaded a word); lanes >= W 0.
    3. Tiles: the level's keys y W + x packed into 128-key tiles: row y is
       one shifted read of C_y (slots 0, 2 zero, rows alternate slots 1, 3:
       no masks), MULT.RC.VE rc = slot - pos, ACC.ADD, a store every row;
       a row crossing a tile end adds its spill to the next tile (rc + 128,
       ACC.ADD.FIRST). Zero pad rows past H finish the last tile. A word a
       row plus a word a tile.
    P.V per quad of heads: R_ACC lane 32 (h % 4) + c = SUM_tiles AGG(S tile
    (R0) * V^T row (c, tile)), 33 words a tile (32 MACs + the S load), the
    quad's 4 heads fill the output row: out row 2 q + quad.

    MEMORY (rows of 128 FP32): off [queries, 192] (sampling_offsets, 2 rows
    a query), ref [queries, 4] (cx, cy, w, h), attn [queries, 96] (softmax'd
    weights), v [256, tt 128] value^T: row c tt + tb_l + k // 128 lane k %
    128 holds key k = y W + x of level l (gemm_tm cm_out, a call a level at
    key_offset 128 tb_l), out [queries, 256]. work: P 0..1, G 2..3, D 4..11,
    M 12..19, TX 20..23, A 24..27, C_l at 29 + 138 l (H rows + zero pad),
    S at 443 + 32 (h % 4) .. (tt rows a head).

    ABI: off CR2, ref CR3, attn CR4, v CR5, out CR6, cst CR7, work CR8,
    CR9..CR11 = (W_l | H_l), CR12 = (T0 | T0 + T1), CR13 = (tt | queries),
    CR14 = (2 quads | 443 + 4 tt), CR15.L = 128-lane DS.

    LRs: LR0..LR3 = 0, 128, 256, 384 (slots; LR1 also 128); LR4 query;
    LR5 V^T row of the next tile; LR6 last P element used; LR7 last weight
    element used; LR8 quad; LR9 the head's S base (P.V: the out row);
    LR10..LR15 phase temporaries.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR15.L" %}
{%- set W = cr.work %}
{%- set CST = cr.cst %}
{%- macro level(l, lv, tb, tb_next) %}
    LD.MULT R0 LR0 {{ W }} ; SET LR15 CR1 ; SET LR10 CR0 ; SET LR11 CR0 ;;
    LD.MULT R1 LR15 {{ W }} ; INC LR10 3 ; INC LR11 11 ;;
{%- if l %}
    INC LR15 {{ 2 * l }} ; LD.MULT.CYCLIC LR15 {{ CST }} LR0 ;;
{%- else %}
    LD.MULT.CYCLIC LR15 {{ CST }} LR0 ;;
{%- endif %}
    INC LR15 1 ; LD.MULT.CYCLIC LR15 {{ CST }} LR1 ;;
    LD.MULT.CYCLIC LR0 {{ CST }} LR2 ;;
tent_d{{ l }}:
    INC LR6 1 ; INC LR10 1 ; MULT.RC.VE LR0 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    MULT.RC.VE LR2 LR6 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR10 ;;
    INC LR6 1 ; INC LR10 1 ; MULT.RC.VE LR1 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    MULT.RC.VE LR2 LR6 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR10 ;
    BLT.S LR10 LR11 tent_d{{ l }} ;;
    DEC LR10 7 ; INC LR11 1 ; SET LR12 CR0 ; LD.MULT.CYCLIC LR10 {{ W }} LR3 ;;
    INC LR12 11 ; SUB LR13 LR2 CR1 ;;
tent_m{{ l }}:
    INC LR12 1 ; MULT.RC.VE LR3 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC LR10 1 ; MULT.RC.VE LR3 LR13 0 LR0 {{ DS }} {{ QF }} ; ACC.MAX ;;
    LD.MULT.CYCLIC LR10 {{ W }} LR3 ; MULT.RC.VE LR2 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT identity {{ DS }} {{ W }} LR12 ; BLT.S LR10 LR11 tent_m{{ l }} ;;
    LD.MULT R0 LR4 {{ cr.attn }} ; DEC LR12 7 ; INC LR11 7 ;;
    LD.MULT.CYCLIC LR12 {{ W }} LR3 ; SET LR14 CR0 ;;
    INC LR14 23 ;;
tent_t{{ l }}:
    INC LR12 1 ; DEC LR14 3 ; INC LR7 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR3 ;
    MULT.RC.VE LR3 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB.FIRST ; ACTIVATE.EXACT relu {{ DS }} {{ W }} LR14 ;;
    INC LR12 1 ; INC LR14 4 ; LD.MULT.CYCLIC LR12 {{ W }} LR3 ;
    MULT.RC.VE LR3 LR7 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB.FIRST ; ACTIVATE.EXACT relu {{ DS }} {{ W }} LR14 ;
    BLT.S LR12 LR11 tent_t{{ l }} ;;
    LD.MULT.CYCLIC LR12 {{ W }} LR0 ; SET LR10 CR0 ; SET LR11 LR1 ; DEC LR14 3 ;;
    INC LR12 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR1 ; DEC LR11 1 ; SET LR13 {{ ["CR0", "LR1", "LR2"][l] }} ;;
    INC LR12 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR2 ; INC LR13 {{ 28 + 10 * l }} ;;
    INC LR12 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR3 ; ADD LR15 LR13 {{ lv }}.H ;;
    LD.MULT R0 LR14 {{ W }} ;;
    INC LR14 1 ; LD.MULT R1 LR14 {{ W }} ;;
row_c{{ l }}:
    INC LR14 1 ; INC LR11 1 ; INC LR13 1 ; LD.MULT R0 LR14 {{ W }} ;
    MULT.RC.VE LR0 LR10 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC LR14 1 ; LD.MULT R1 LR14 {{ W }} ; MULT.RC.VE LR1 LR11 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ;;
    DEC LR14 3 ; LD.MULT R0 LR14 {{ W }} ; MULT.RC.VE LR2 LR10 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ;;
    INC LR14 1 ; INC LR10 1 ; LD.MULT R1 LR14 {{ W }} ; MULT.RC.VE LR3 LR11 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ;
    ACTIVATE.EXACT identity {{ DS }} {{ W }} LR13 ; BLT.S LR13 LR15 row_c{{ l }} ;;
    INC LR13 1 ; SUB LR15 LR1 {{ lv }}.L ; SET LR11 CR0 ; LD.MULT.CYCLIC LR13 {{ W }} LR0 ;;
    SUB LR12 LR13 {{ lv }}.H ; SET LR14 LR9 ; LD.MULT.CYCLIC LR13 {{ W }} LR2 ;;
    SET LR13 LR9 ; ADD LR14 LR14 {{ tb_next }} ; LD.MULT.CYCLIC LR12 {{ W }} LR1 ;
    MULT.RC.VE LR0 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
{%- if l %}
    ADD LR13 LR13 {{ tb }} ; DEC LR14 1 ;;
{%- else %}
    DEC LR14 1 ;;
{%- endif %}
tile_even{{ l }}:
    SUB LR10 LR1 LR11 ; ADD LR11 LR11 {{ lv }}.L ; INC LR12 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR3 ;
    MULT.RC.VE LR10 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR13 ;
    BGE.S LR11 LR15 split_even{{ l }} ;;
tile_odd{{ l }}:
    SUB LR10 LR3 LR11 ; ADD LR11 LR11 {{ lv }}.L ; INC LR12 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR1 ;
    MULT.RC.VE LR10 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR13 ;
    BLT.S LR11 LR15 tile_even{{ l }} ;;
    ADD LR10 LR10 LR1 ; SUB LR11 LR11 LR1 ; INC LR13 1 ;
    MULT.RC.VE LR10 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ; BLT.S LR13 LR14 tile_even{{ l }} ;;
    B tiles_done{{ l }} ;;
split_even{{ l }}:
    ADD LR10 LR10 LR1 ; SUB LR11 LR11 LR1 ; INC LR13 1 ;
    MULT.RC.VE LR10 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ; BLT.S LR13 LR14 tile_odd{{ l }} ;;
tiles_done{{ l }}:
{%- endmacro %}
    SET LR0 CR0 ; SET LR1 CR0 ; SET LR4 CR0 ;;
    INC LR1 128 ;;
    ADD LR2 LR1 LR1 ;;
    ADD LR3 LR2 LR1 ;;
query_loop:
    LD.MULT R0 LR4 {{ cr.ref }} ; SET LR13 CR0 ; SET LR10 CR1 ; SET LR6 CR0 ;;
    INC LR13 7 ; ADD LR11 LR10 LR10 ; ADD LR15 LR4 LR4 ;;
    LD.MULT.CYCLIC LR13 {{ CST }} LR0 ; ADD LR12 LR11 LR10 ; DEC LR6 1 ; SET LR7 CR0 ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR1 ; DEC LR7 1 ; SET LR8 CR0 ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR2 ; SET LR5 CR0 ;
    MULT.RC.VE LR0 LR11 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR3 ;
    MULT.RC.VE LR1 LR12 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR11 ;;
    LD.MULT R1 LR15 {{ cr.off }} ;;
    LD.MULT.CYCLIC LR11 {{ W }} LR0 ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR1 ; MULT.RC.VV LR0 R1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR0 ; MULT.RC.VE LR2 LR0 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ;;
    INC LR15 1 ; LD.MULT R1 LR15 {{ cr.off }} ;
    MULT.RC.VE LR3 LR10 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR0 ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR2 ; MULT.RC.VE LR1 LR11 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR3 ;
    MULT.RC.VE LR0 LR12 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR12 ;;
    INC LR13 1 ; LD.MULT.CYCLIC LR13 {{ CST }} LR1 ; MULT.RC.VE LR2 LR0 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    LD.MULT.CYCLIC LR12 {{ W }} LR0 ; MULT.RC.VE LR3 LR10 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ;;
    MULT.RC.VE LR1 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ;;
    MULT.RC.VV LR0 R1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR10 ;;
quad_loop:
    SET LR9 LR3 ;;
    INC LR9 59 ;;
head_loop:
{{ level(0, cr.lv0, "", cr.te ~ ".L") }}
{{ level(1, cr.lv1, cr.te ~ ".L", cr.te ~ ".H") }}
{{ level(2, cr.lv2, cr.te ~ ".H", cr.tq ~ ".L") }}
    ADD LR9 LR9 {{ cr.tq }}.L ;;
    BLT.S LR9 {{ cr.qs }}.H head_loop ;;
    SET LR14 LR3 ; SET LR12 CR0 ; SET LR13 CR0 ;;
    INC LR14 59 ; DEC LR12 1 ; INC LR13 29 ;;
    LD.MULT R0 LR14 {{ W }} ; ADD LR15 LR14 {{ cr.tq }}.L ; ADD LR9 LR4 LR4 ;
    MULT.RC.VE LR0 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    DEC LR15 1 ; ADD LR9 LR9 LR8 ;;
pv_tile:
    LD.MULT.CYCLIC LR5 {{ cr.v }} LR0 ; SET LR10 LR5 ; SET LR11 LR12 ;;
pv_mac:
    ADD LR10 LR10 {{ cr.tq }}.L ; INC LR11 1 ; LD.MULT.CYCLIC LR10 {{ cr.v }} LR0 ;
    MULT.RC.VV LR0 R0 0 LR0 {{ DS }} {{ QF }} ; AGG.SUM LR11 {{ DS }} ; BLT.S LR11 LR13 pv_mac ;;
    INC LR11 1 ; INC LR14 1 ; INC LR5 1 ; LD.MULT R0 LR14 {{ W }} ;
    MULT.RC.VV LR0 R0 0 LR0 {{ DS }} {{ QF }} ; AGG.SUM LR11 {{ DS }} ; BLT.S LR14 LR15 pv_tile ;;
    ADD LR5 LR10 CR1 ; INC LR12 32 ; INC LR13 32 ;;
    ADD LR15 LR15 {{ cr.tq }}.L ; BLT.S LR13 LR1 pv_tile ;;
    ACTIVATE.EXACT identity {{ DS }} {{ cr.out }} LR9 ; INC LR8 1 ;;
    BLT.S LR8 {{ cr.qs }}.L quad_loop ;;
    INC LR4 1 ;;
    BLT.S LR4 {{ cr.tq }}.H query_loop ;;
    HALT ;;
