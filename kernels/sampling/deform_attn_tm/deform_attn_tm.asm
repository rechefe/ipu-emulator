{#- ==========================================================================
    deform_attn_tm.asm -- multi-scale deformable attention, out[q, 32 h + c] = SUM_l SUM_p w[q, h, l, p] bilinear(V_l[h, c], loc[q, h, l, p]), 8 heads x 32, L levels, P points, exact (grid_sample, align_corners=False, zero padding), FP32.

    A TEMPLATE KERNEL, NOT ONE BINARY FOR EVERY SHAPE: levels, points and
    ref_groups are Jinja parameters, one program per (L, P, g); queries and
    the level shapes are CRs. Forms: levels L 1..3, points
    P 1..8 (L P <= 15), ref_groups g (0: RT-DETR boxes, L P >= 9, the 17-word coordinate
    phase below; g >= 1: points, P = K off + SUM_r (Dx_r rx_r + Dy_r ry_r),
    ref r = l g + p % g, cst rows 16..). Work rows scale with P: D 4.., M,
    TX, A, zero row 4 + 6 P, C_l at 5 + 6 P + 138 l, S at 5 + 6 P + 138 L.
    Points 0..3 build the C rows as below (padded to an even word count);
    points 4..P-1 add to them in place, the old C row one more term (a
    MULT.VE of R0 / R1) a row.

    A gather is ISA-blocked (no data-dependent address), so every sample is
    DENSE: per (query q, head h, level l) the sampling map over the level's
    H x W keys, S[y, x] = SUM_p a_p(y) tx_p(x), with tx_p(x) = tent(x + 0.5 -
    px_p) and a_p(y) = w_p tent(y + 0.5 - py_p), tent(d) = relu(1 - abs(d)): the
    bilinear weights, zero off the image (the zero padding). Then out =
    S . V^T as lane dot products (attn_v_hd's P.V). S is separable, so it is
    built from 24 tent rows a (q, h) and one rank-4 row a y; only the P.V
    pays the dense H W 32 MACs.

    Per query: pixel coordinates P (2 rows, element 2 e + axis of point e =
    (3 h + l) 4 + p, element 255 = -1): P = G off + Dx cx + Dy cy, G = Kx w +
    Ky h (cst rows, tables.py). Per (q, h, l):
    1. Tents, 6 MULT words each: D = A - s (A = i + 0.5, BIG past the level);
       M = max(D, -D) - 1 = abs(d) - 1; then relu(-M) for x, relu(-w M) for y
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

    MEMORY (rows of 128 FP32; the sizes for L = 3, P = 4, boxes): off
    [queries, 192] (sampling_offsets, 16 L P: 2 rows a query), ref [queries,
    4] (cx, cy, w, h), attn [queries, 96] (softmax'd weights, 8 L P), v
    [256, tt 128] value^T: row c tt + tb_l + k // 128 lane k %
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
{%- set L = levels %}
{%- set P = points %}
{%- set G = ref_groups %}
{%- set BOX = G == 0 %}
{%- set NH = 1 if 16 * L * P <= 128 else 2 %}
{%- set NR = L * G %}
{%- set CB = 5 + 6 * P %}
{%- set SB = CB + 138 * L %}
{%- set SBK = [SB // 128, 3] | min %}
{%- set SBR = ["CR0", "LR1", "LR2", "LR3"][SBK] %}
{%- set SBD = SB - 128 * SBK %}
{%- set M0 = [P, 4] | min %}
{%- set M1 = P - M0 %}
{%- macro mv14(d) %}{% if d > 0 %}INC LR14 {{ d }} ; {% elif d < 0 %}DEC LR14 {{ -d }} ; {% endif %}{% endmacro %}
{#- rows(): the row loop of one point group. items: A_p / TX_p (p >= 0, TX in
    slot p % 4), -1 the previous group's C row (in place, LR12), -2 a pad word.
    Word k reads R(k % 2) and loads R(k % 2) with item (k + 2) % n. #}
{%- macro rows(label, items, a14) %}
{%- set n = items | length %}
{%- set ns = namespace(a=a14) %}
{{ label }}:
{%- for k in range(n) %}
{%- set i = items[k] %}
{%- set j = items[(k + 2) % n] %}
{%- set ops = [] %}
{%- if k == 0 %}{% set _ = ops.append("INC LR11 1") %}{% set _ = ops.append("INC LR13 1") %}{% endif %}
{%- if k == n - 1 %}{% set _ = ops.append("INC LR10 1") %}{% endif %}
{%- if j >= 0 and n > 2 %}
{%- if j - ns.a > 0 %}{% set _ = ops.append("INC LR14 " ~ (j - ns.a)) %}{% elif j - ns.a < 0 %}{% set _ = ops.append("DEC LR14 " ~ (ns.a - j)) %}{% endif %}
{%- set ns.a = j %}
{%- set _ = ops.append("LD.MULT R" ~ (k % 2) ~ " LR14 " ~ W) %}
{%- elif j == -1 %}
{%- set _ = ops.append("INC LR12 1") %}{% set _ = ops.append("LD.MULT R" ~ (k % 2) ~ " LR12 " ~ W) %}
{%- endif %}
{%- if i >= 0 %}
{%- set _ = ops.append("MULT.RC.VE LR" ~ (i % 4) ~ " LR" ~ (10 + k % 2) ~ " 0 LR0 " ~ DS ~ " " ~ QF) %}
{%- elif i == -1 %}
{%- set _ = ops.append("MULT.VE LR" ~ (k % 2) ~ " CR1 0 LR0 " ~ DS ~ " " ~ QF) %}
{%- endif %}
{%- if i != -2 %}{% set _ = ops.append("ACC.ADD.FIRST" if k == 0 else "ACC.ADD") %}{% endif %}
{%- if k == n - 1 %}{% set _ = ops.append("ACTIVATE.EXACT identity " ~ DS ~ " " ~ W ~ " LR13") %}{% set _ = ops.append("BLT.S LR13 LR15 " ~ label) %}{% endif %}
    {{ ops | join(" ; ") }} ;;
{%- endfor %}
{%- endmacro %}
{%- macro level(l, lv, tb, tb_next) %}
    LD.MULT R0 LR0 {{ W }} ; SET LR15 CR1 ; SET LR10 CR0 ; SET LR11 CR0 ;;
    LD.MULT R1 LR15 {{ W }} ; INC LR10 3 ; INC LR11 {{ 3 + 2 * P }} ;;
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
    DEC LR10 {{ 2 * P - 1 }} ; INC LR11 1 ; SET LR12 CR0 ; LD.MULT.CYCLIC LR10 {{ W }} LR3 ;;
    INC LR12 {{ 3 + 2 * P }} ; SUB LR13 LR2 CR1 ;;
tent_m{{ l }}:
    INC LR12 1 ; MULT.RC.VE LR3 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ;;
    INC LR10 1 ; MULT.RC.VE LR3 LR13 0 LR0 {{ DS }} {{ QF }} ; ACC.MAX ;;
    LD.MULT.CYCLIC LR10 {{ W }} LR3 ; MULT.RC.VE LR2 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB ;
    ACTIVATE.EXACT identity {{ DS }} {{ W }} LR12 ; BLT.S LR10 LR11 tent_m{{ l }} ;;
    LD.MULT R0 LR4 {{ cr.attn }} ; DEC LR12 {{ 2 * P - 1 }} ; INC LR11 {{ 2 * P - 1 }} ;;
    LD.MULT.CYCLIC LR12 {{ W }} LR3 ; SET LR14 CR0 ;;
    INC LR14 {{ 3 + 5 * P }} ;;
tent_t{{ l }}:
    INC LR12 1 ; {{ mv14(1 - P) }}INC LR7 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR3 ;
    MULT.RC.VE LR3 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB.FIRST ; ACTIVATE.EXACT relu {{ DS }} {{ W }} LR14 ;;
    INC LR12 1 ; INC LR14 {{ P }} ; LD.MULT.CYCLIC LR12 {{ W }} LR3 ;
    MULT.RC.VE LR3 LR7 0 LR0 {{ DS }} {{ QF }} ; ACC.SUB.FIRST ; ACTIVATE.EXACT relu {{ DS }} {{ W }} LR14 ;
    BLT.S LR12 LR11 tent_t{{ l }} ;;
{#- C rows, points 0..M0-1: TX in the R_CYCLIC slots, A rows in R0 / R1. #}
{%- set CL = ["CR0", "LR1", "LR2"][l] %}
{%- set addl15 = "ADD LR15 LR13 " ~ lv ~ ".H" %}
{%- for k in range([M0, 3] | max) %}
{%- set ops = [] %}
{%- if k < M0 %}{% if k %}{% set _ = ops.append("INC LR12 1") %}{% endif %}{% set _ = ops.append("LD.MULT.CYCLIC LR12 " ~ W ~ " LR" ~ k) %}{% endif %}
{%- if k == 0 %}{% set _ = ops.append("SET LR10 CR0") %}{% set _ = ops.append("SET LR11 LR1") %}{% if P > 1 %}{% set _ = ops.append("DEC LR14 " ~ (P - 1)) %}{% endif %}{% endif %}
{%- if k == 1 %}{% set _ = ops.append("DEC LR11 1") %}{% set _ = ops.append("SET LR13 " ~ CL) %}{% endif %}
{%- if k == 2 %}{% set _ = ops.append("INC LR13 " ~ (CB - 1 + 10 * l)) %}{% endif %}
{%- if k == 3 %}{% set _ = ops.append(addl15) %}{% endif %}
    {{ ops | join(" ; ") }} ;;
{%- endfor %}
{%- set it0 = range(M0) | list + ([-2] if M0 % 2 else []) %}
    {% if M0 < 4 %}{{ addl15 }} ; {% endif %}LD.MULT R0 LR14 {{ W }} ;;
{%- if it0[1] >= 0 %}
    INC LR14 1 ; LD.MULT R1 LR14 {{ W }} ;;
{%- endif %}
{%- set a0 = 1 if it0[1] >= 0 else 0 %}
{{- rows("row_c" ~ l, it0, a0) }}
{%- if M1 %}
{#- points 4..P-1 added to the C rows in place (the C row a MULT.VE term). #}
{%- for k in range(M1) %}
    INC LR12 1 ; LD.MULT.CYCLIC LR12 {{ W }} LR{{ k }}{% if k == 0 %} ; SUB LR11 LR1 CR1 ; SUB LR13 LR15 {{ lv }}.H{% endif %} ;;
{%- endfor %}
{%- set it1 = range(4, P) | list + [-1] %}
{%- set it1 = it1 + ([-2] if it1 | length % 2 else []) %}
    SET LR10 CR0 ; SUB LR12 LR15 {{ lv }}.H ; {{ mv14(4 - a0) }}LD.MULT R0 LR14 {{ W }} ;;
{%- if it1[1] >= 0 %}
    INC LR14 1 ; LD.MULT R1 LR14 {{ W }} ;;
{%- else %}
    INC LR12 1 ; LD.MULT R1 LR12 {{ W }} ;;
{%- endif %}
{{- rows("row_d" ~ l, it1, 5 if it1[1] >= 0 else 4) }}
{%- endif %}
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
{%- if not BOX and NH == 1 %}
    SET LR13 CR0 ; SET LR11 CR1 ;;
    INC LR13 15 ;;
    LD.MULT.CYCLIC LR13 {{ CST }} LR0 ;;
    MULT.RC.VE LR0 CR1 0 LR0 {{ DS }} {{ QF }} ; ACC.ADD.FIRST ; ACTIVATE.EXACT identity {{ DS }} {{ W }} LR11 ;;
{%- endif %}
query_loop:
{%- if BOX %}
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
{%- else %}
{%- set ns = namespace(g=0) %}
    LD.MULT R0 LR4 {{ cr.ref }} ; SET LR13 CR0 ; SET LR6 CR0 ; SET LR7 CR0 ;;
    INC LR13 16 ; DEC LR6 1 ; DEC LR7 1 ;;
    LD.MULT.CYCLIC LR13 {{ CST }} LR0 ; {{ "SET LR15 LR4" if NH == 1 else "ADD LR15 LR4 LR4" }} ; SET LR8 CR0 ; SET LR5 CR0 ;;
{%- for hf in range(NH) %}
{%- set items = ["k"] + ["d"] * (2 * NR) + (["m"] if hf else []) %}
    {% if hf %}INC LR15 1 ; {% endif %}LD.MULT R1 LR15 {{ cr.off }} ; SET LR12 CR0{% if NH == 2 and not hf %} ; SET LR11 CR1 ; SET LR14 CR0{% endif %} ;;
{%- for t in range(items | length) %}
{%- set ops = [] %}
{%- set slot = ns.g % 4 %}
{%- set nslot = (ns.g + 1) % 4 %}
{%- if t + 1 < items | length %}
{%- if items[t + 1] == "m" %}{% set _ = ops.append("LD.MULT.CYCLIC LR14 " ~ CST ~ " LR" ~ nslot) %}
{%- else %}{% set _ = ops.append("INC LR13 1") %}{% set _ = ops.append("LD.MULT.CYCLIC LR13 " ~ CST ~ " LR" ~ nslot) %}{% endif %}
{%- elif hf + 1 < NH %}{% set _ = ops.append("INC LR13 1") %}{% set _ = ops.append("LD.MULT.CYCLIC LR13 " ~ CST ~ " LR" ~ nslot) %}
{%- endif %}
{%- if NH == 2 and not hf and t == 0 %}{% set _ = ops.append("INC LR14 15") %}{% endif %}
{%- if items[t] == "k" %}{% set _ = ops.append("MULT.RC.VV LR" ~ slot ~ " R1 0 LR0 " ~ DS ~ " " ~ QF) %}
{%- elif items[t] == "d" %}{% if t > 1 %}{% set _ = ops.append("INC LR12 1") %}{% endif %}{% set _ = ops.append("MULT.RC.VE LR" ~ slot ~ " LR12 0 LR0 " ~ DS ~ " " ~ QF) %}
{%- else %}{% set _ = ops.append("MULT.RC.VE LR" ~ slot ~ " CR1 0 LR0 " ~ DS ~ " " ~ QF) %}{% endif %}
{%- set _ = ops.append("ACC.ADD.FIRST" if t == 0 else "ACC.ADD") %}
{%- if t + 1 == items | length %}{% set _ = ops.append("ACTIVATE.EXACT identity " ~ DS ~ " " ~ W ~ (" LR11" if hf else " LR0")) %}{% endif %}
    {{ ops | join(" ; ") }} ;;
{%- set ns.g = ns.g + 1 %}
{%- endfor %}
{%- endfor %}
{%- endif %}
quad_loop:
    SET LR9 {{ SBR }} ;;
    INC LR9 {{ SBD }} ;;
head_loop:
{%- set LVS = [cr.lv0, cr.lv1, cr.lv2] %}
{%- set TBS = ["", cr.te ~ ".L", cr.te ~ ".H"][:L] + [cr.tq ~ ".L"] %}
{%- for l in range(L) %}
{{ level(l, LVS[l], TBS[l], TBS[l + 1]) }}
{%- endfor %}
    ADD LR9 LR9 {{ cr.tq }}.L ;;
    BLT.S LR9 {{ cr.qs }}.H head_loop ;;
    SET LR14 {{ SBR }} ; SET LR12 CR0 ; SET LR13 CR0 ;;
    INC LR14 {{ SBD }} ; DEC LR12 1 ; INC LR13 29 ;;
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
