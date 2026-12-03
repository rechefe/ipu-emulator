{#- ==========================================================================
    softmax_groups_tm.asm -- softmax over contiguous groups of G lanes of token-major rows: y = (1 - u) softmax_G(x) + u / G, FP32

    DreamerV3's categorical latents (32 groups x 32 classes, unimix u =
    0.01), TD-MPC2's SimNorm (softmax over groups of 8 of the 512-d latent),
    any grouped / segmented softmax with G in {8, 16, 32, 64, 128}. Rows
    are token-major (samples in rows, features in the lanes, gemm_tm's y
    layout): x ["rows", "features"], row r * ct + t holds features 128 t
    .. (ct = ceil(features / 128)), features a multiple of G. A group never
    straddles a 128-lane tile, so the kernel walks TILES = rows * ct tiles,
    each 128 / G = n whole groups; padding lanes (0) form whole groups,
    whose (uniform) output is cropped.
        e = 2^(c x - c max_g),  y = e * keep / SUM_g e + floor
    c = exp2_scale (log2(e) for a plain softmax, a temperature folds in),
    keep = 1 - u passed as mix_keep = 1 / (1 - u) (it scales the sums, so
    the reciprocal is (1 - u) / SUM), floor = u / G (mix_floor). u = 0:
    mix_keep 1, mix_floor 0. One binary: every count and constant is a CR;
    the path (n) is a run-time branch.

    THE REDUCTION. There is no lane shuffle but the R_CYCLIC window (a
    MULT reads lanes rc_idx + i, any shift) and AGG (one sum / max of the
    first G lanes of MULT_RES into ONE lane a word). Two methods, the
    cheaper per G, both a pass a step over a batch of tiles (every word one
    load ahead, no store -> reload bubble inside a pass), every word a MULT
    word (MULT-bound):
    AGG path (G >= 32, n = 128 / G <= 4 groups a tile), batches of G tiles
      (one R_ACC lane per (tile, group)), words a tile:
        max   n: x * c from lane g G (rc_idx), AGG.MAX.FIRST -> lane f
        exp   1 + n: x * c (FIRST), then per group c max_g broadcast through
              mask slot g (MULT.EE, pad 0), ACC.SUB; exp2 -> e (y's rows)
        sum   n: e * keep from lane g G, AGG.SUM.FIRST; reciprocal -> stat
        norm  1 + n: ones * floor (FIRST), then per group e * rs_g through
              mask g, ACC.ADD -> y
      = 4 n + 2 words (G 32: 18, 64: 10, 128: 6). Mask row 0: slot g the
      lanes of group g, slot 7 every lane (the unmasked words).
    XOR path (G = 8, 16; L = log2 G levels): a butterfly all-reduce, level
      s: v'[i] = op(v[i], v[i XOR s]) = op(v, v[i + s] through mask "bit s
      clear", v[i - s] through mask "bit s set") (pad -inf for max, 0 for
      sum), 3 words a level; each level's rows go to lv and come back in the
      next level's pass:
        max   3 L (x * c first) -> c max_g in every lane of the group
        exp   2: x * c (FIRST), - max (R0); exp2 -> e
        sum   3 L (e * keep first); the last level stores the reciprocal
        norm  2: ones * floor (FIRST), + e * r (VV)
      = 6 L + 4 words (G 8: 22, 16: 28), batches of 64 tiles. Masks: row 0
      s = 1, 2, 4 clear / set in slots 0..5, row 1 s = 8 in slots 0 / 1
      (LD.MASK in the level's second prime word), slot 6 every lane.
    A reduction with its broadcast costs 3 L words (XOR) against 2 n (AGG):
    G 8: 9 vs 32 (and 16 masks: impossible), G 16: 12 vs 16 (AGG at n = 8
    would also leave no all-lanes slot), G 32: 15 vs 8. The max is the
    exact group max, so e <= 1, the group's largest e = 1: no overflow, SUM
    >= 1, for any spread (large_logits: N(0, 200)).

    CYCLES (test_softmax_groups_tm pins them), T = tiles:
      AGG  3 + log2 n + 9 B + floor(T / G) + T (4 n + 2) + 1,  B = ceil(T / G)
      XOR  8 + (4 L + 7) B + floor(T / 64) + T (6 L + 4),      B = ceil(T / 64)
    (setup + dispatch; per batch its header (+1 for a full batch), the
    passes' prime words and the footer; the HALT). Measured: DreamerV3 z
    (16 envs, 32 x 32) 2350; TD-MPC2 SimNorm (563 x 512, G 8) 50271.

    ABI: CR2 x, CR3 y (also e), CR4 lv (XOR levels: rows 0 .. 63 and 64 ..
    127), CR5 stat (row 0 c max, row 1 reciprocal sums), CR6 masks, CR7
    ones, CR8 exp2_scale, CR9 mix_keep, CR10 mix_floor (MULT constants),
    CR11 tiles, CR12 cap (batch tiles), CR13 (.L G | .H n), CR14 (.L
    ds(G) | .H ds(128) with pad -inf), CR15.L ds(128); QF CR0.L.
========================================================================== -#}
{%- set DS = "CR15.L" %}
{%- set QF = "CR0.L" %}
{%- set M = DS ~ " " ~ QF %}
{%- set X = cr.x %}{%- set Y = cr.y %}{%- set LV = cr.lv %}{%- set STAT = cr.stat %}
{%- set C = cr.exp2_scale %}{%- set KEEP = cr.mix_keep %}{%- set FLOOR = cr.mix_floor %}
{%- set CAP = cr.cap %}
{%- set GH = cr.gsel ~ ".L" %}{%- set NH = cr.gsel ~ ".H" %}
{%- set DSG = cr.dsg ~ ".L" %}{%- set DSN = cr.dsg ~ ".H" %}
{%- set ZERO = "LR0" %}{%- set S128 = "LR1" %}{%- set b0 = "LR2" %}{%- set rem = "LR3" %}{%- set bt = "LR4" %}
{%- set capl = "LR5" %}{%- set ip = "LR6" %}{%- set op = "LR7" %}{%- set k = "LR8" %}{%- set mp = "LR9" %}
{%- set f = "LR9" %}{%- set rc = "LR10" %}{%- set yp = "LR11" %}{%- set one = "LR12" %}
{%- set xp = "LR6" %}{%- set ep = "LR7" %}
{%- set sp = "LR13" %}{%- set sm = "LR14" %}

{#- The batch: bt = min(cap, rem) tiles from b0. -#}
{%- macro header(p) %}
{{ p }}batch:
    SET {{ bt }} {{ rem }} ; {{ caller() }} BLT.S {{ rem }} {{ CAP }} {{ p }}bs ;;
    SET {{ bt }} {{ CAP }} ;;
{{ p }}bs:
{%- endmacro %}

{%- macro footer(p) %}
    ADD {{ b0 }} {{ b0 }} {{ bt }} ; SUB {{ rem }} {{ rem }} {{ bt }} ;;
    BLT.S {{ ZERO }} {{ rem }} {{ p }}batch ;;
    HALT ;;
{%- endmacro %}

{#- ---- AGG path, n groups a tile (n a Jinja constant of the copy) ---- -#}
{#- One reduction pass (max / sum): n words a tile, AGG into lane f. -#}
{%- macro agg_pass(p, n, tab, ptr, kconst, agg, store, srow) %}
{{ p }}:
{%- for g in range(n) %}
{%- set lr = [] %}
{%- if n > 1 %}{%- set _ = lr.append("INC.MODP2 " ~ rc ~ " " ~ GH ~ " 7") %}{%- endif %}
{%- set _ = lr.append("INC " ~ f ~ " 1") %}
{%- if g == 0 %}{%- set _ = lr.append("INC " ~ ptr ~ " 1") %}{%- endif %}
{%- if g == n - 1 and n > 1 %}{%- set _ = lr.append("INC " ~ k ~ " 1") %}{%- endif %}
{%- if n == 1 %}{%- set _ = lr.append("INC " ~ k ~ " 1") %}{%- endif %}
    {{ lr | join(" ; ") }} ;
    MULT.RC.VE {{ rc if n > 1 else ZERO }} {{ kconst }} 7 {{ ZERO }} {{ M }} ; {{ agg }} {{ f }} {{ DSG }}
{%- if g == n - 1 %} ;
    LD.MULT.CYCLIC {{ ptr }} {{ tab }} {{ ZERO }} ; ACTIVATE.EXACT {{ store }} {{ DS }} {{ STAT }} {{ srow }} ;
    BLT.S {{ k }} {{ bt }} {{ p }}
{%- endif %} ;;
{%- endfor %}
{%- endmacro %}

{%- macro agg_path(n) %}
{%- set p = "m" ~ n ~ "_" %}
{%- call header(p) %}SUB {{ rc }} {{ S128 }} {{ GH }} ; SUB {{ f }} {{ ZERO }} CR1 ;{% endcall %}
    SET {{ xp }} {{ b0 }} ; SET {{ k }} CR1 ; LD.MULT.CYCLIC {{ xp }} {{ X }} {{ ZERO }} ;;
{{- agg_pass(p ~ "max", n, X, xp, C, "AGG.MAX.FIRST", "identity", ZERO) }}
    LD.MULT R0 {{ ZERO }} {{ STAT }} ; SET {{ xp }} {{ b0 }} ; SUB {{ f }} {{ ZERO }} CR1 ; SET {{ k }} CR1 ;;
    LD.MULT.CYCLIC {{ xp }} {{ X }} {{ ZERO }} ; SUB {{ ep }} {{ b0 }} CR1 ;;
{{ p }}exp:
    MULT.RC.VE {{ ZERO }} {{ C }} 7 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; INC {{ xp }} 1 ;;
{%- for g in range(n) %}
    INC {{ f }} 1 ;
{%- if g == n - 1 %} INC {{ ep }} 1 ; INC {{ k }} 1 ;{% endif %}
{%- if g == 0 %} LD.MULT.CYCLIC {{ xp }} {{ X }} {{ ZERO }} ;{% endif %}
    MULT.EE {{ f }} CR1 {{ g }} {{ ZERO }} {{ M }} ; ACC.SUB
{%- if g == n - 1 %} ; ACTIVATE.EXACT exp2 {{ DS }} {{ Y }} {{ ep }} ; BLT.S {{ k }} {{ bt }} {{ p }}exp{% endif %} ;;
{%- endfor %}
    SET {{ ep }} {{ b0 }} ; SUB {{ f }} {{ ZERO }} CR1 ; SET {{ k }} CR1 ; LD.MULT.CYCLIC {{ ep }} {{ Y }} {{ ZERO }} ;;
{{- agg_pass(p ~ "sum", n, Y, ep, KEEP, "AGG.SUM.FIRST", "reciprocal", one) }}
    LD.MULT R0 {{ one }} {{ STAT }} ; SET {{ ep }} {{ b0 }} ; SUB {{ yp }} {{ b0 }} CR1 ; SET {{ k }} CR1 ;;
    LD.MULT.CYCLIC {{ ep }} {{ Y }} {{ ZERO }} ; SUB {{ f }} {{ ZERO }} CR1 ;;
{{ p }}norm:
    MULT.VE {{ S128 }} {{ FLOOR }} 7 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; INC {{ ep }} 1 ;;
{%- for g in range(n) %}
    INC {{ f }} 1 ;
{%- if g == n - 1 %} INC {{ yp }} 1 ; INC {{ k }} 1 ; LD.MULT.CYCLIC {{ ep }} {{ Y }} {{ ZERO }} ;{% endif %}
    MULT.RC.VE {{ ZERO }} {{ f }} {{ g }} {{ ZERO }} {{ M }} ; ACC.ADD
{%- if g == n - 1 %} ; ACTIVATE.EXACT identity {{ DS }} {{ Y }} {{ yp }} ; BLT.S {{ k }} {{ bt }} {{ p }}norm{% endif %} ;;
{%- endfor %}
{{- footer(p) }}
{%- endmacro %}

{#- ---- XOR path (G = 8: levels 1 2 4; G = 16: 1 2 4 8) ---- -#}
{#- One butterfly level over the batch: in rows (from in0) -> out rows (from
    out0). Prime: the pointers and the first row; then the shift pair (s, -s:
    set at the first level of a reduction, doubled after) and, when the level
    changes the mask row (8 is on row 1), LD.MASK. Mask slots: row 0 s = 1,
    2, 4 at 0 / 1, 2 / 3, 4 / 5; row 1 s = 8 at 0 / 1; slot 6 all lanes. -#}
{%- macro level(p, tab, in0, otab, out0, s, kconst, acc, dsx, store, mrow) %}
    SET {{ ip }} {{ in0 }} ; SUB {{ op }} {{ out0 }} CR1 ; SET {{ k }} CR0 ; LD.MULT.CYCLIC {{ ip }} {{ tab }} {{ ZERO }} ;;
{%- if s == 1 %}
    SET {{ sp }} CR1 ; SUB {{ sm }} {{ ZERO }} CR1
{%- else %}
    ADD {{ sp }} {{ sp }} {{ sp }} ; ADD {{ sm }} {{ sm }} {{ sm }}
{%- endif %}
{%- if mrow %} ; LD.MASK {{ mrow }} {{ cr.masks }}{% endif %} ;;
{{ p }}:
    MULT.RC.VE {{ ZERO }} {{ kconst }} 6 {{ ZERO }} {{ dsx }} {{ QF }} ; {{ acc }}.FIRST ; INC {{ ip }} 1 ; INC {{ k }} 1 ;;
    MULT.RC.VE {{ sp }} {{ kconst }} {{ {1: 0, 2: 2, 4: 4, 8: 0}[s] }} {{ ZERO }} {{ dsx }} {{ QF }} ; {{ acc }} ;;
    INC {{ op }} 1 ; LD.MULT.CYCLIC {{ ip }} {{ tab }} {{ ZERO }} ;
    MULT.RC.VE {{ sm }} {{ kconst }} {{ {1: 1, 2: 3, 4: 5, 8: 1}[s] }} {{ ZERO }} {{ dsx }} {{ QF }} ; {{ acc }} ;
    ACTIVATE.EXACT {{ store }} {{ DS }} {{ otab }} {{ op }} ; BLT.S {{ k }} {{ bt }} {{ p }} ;;
{%- endmacro %}

{#- A reduction: levels 1 .. G / 2 ping-ponging lv rows A (0) / B (cap),
    the first reading `tab` from b0, the last landing in A. -#}
{%- macro reduction(p, nl, tab, kconst, acc, dsx, last) %}
{%- for li in range(nl) %}
{%- set s = 2 ** li %}
{%- set src = (tab, b0) if li == 0 else (LV, (ZERO if (nl - li) % 2 == 0 else capl)) %}
{%- set dst = ZERO if (nl - 1 - li) % 2 == 0 else capl %}
{%- set mrow = (ZERO if li == 0 else (one if s == 8 else "")) %}
{{- level(p ~ s, src[0], src[1], LV, dst, s, kconst if li == 0 else "CR1", acc, dsx, last if li == nl - 1 else "identity", mrow) }}
{%- endfor %}
{%- endmacro %}

{%- macro xor_path(nl) %}
{%- set p = "x" ~ nl ~ "_" %}
{{ p }}go:
    SET {{ capl }} {{ CAP }} ;;
{%- call header(p) %}{% endcall %}
{{- reduction(p ~ "max", nl, X, C, "ACC.MAX", DSN, "identity") }}
    SET {{ ip }} {{ b0 }} ; SUB {{ op }} {{ b0 }} CR1 ; SET {{ k }} CR0 ; LD.MULT.CYCLIC {{ ip }} {{ X }} {{ ZERO }} ;;
    SUB {{ mp }} {{ ZERO }} CR1 ;;
{{ p }}exp:
    MULT.RC.VE {{ ZERO }} {{ C }} 6 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; INC {{ mp }} 1 ; INC {{ ip }} 1 ; INC {{ k }} 1 ;
    LD.MULT R0 {{ mp }} {{ LV }} ;;
    INC {{ op }} 1 ; LD.MULT.CYCLIC {{ ip }} {{ X }} {{ ZERO }} ;
    MULT.VE {{ ZERO }} CR1 6 {{ ZERO }} {{ M }} ; ACC.SUB ; ACTIVATE.EXACT exp2 {{ DS }} {{ Y }} {{ op }} ;
    BLT.S {{ k }} {{ bt }} {{ p }}exp ;;
{{- reduction(p ~ "sum", nl, Y, KEEP, "ACC.ADD", DS, "reciprocal") }}
    SET {{ ip }} {{ b0 }} ; SUB {{ op }} {{ b0 }} CR1 ; SET {{ k }} CR0 ; LD.MULT.CYCLIC {{ ip }} {{ Y }} {{ ZERO }} ;;
    SUB {{ mp }} {{ ZERO }} CR1 ;;
{{ p }}norm:
    MULT.VE {{ S128 }} {{ FLOOR }} 6 {{ ZERO }} {{ M }} ; ACC.ADD.FIRST ; INC {{ mp }} 1 ; INC {{ ip }} 1 ; INC {{ k }} 1 ;
    LD.MULT R0 {{ mp }} {{ LV }} ;;
    INC {{ op }} 1 ; LD.MULT.CYCLIC {{ ip }} {{ Y }} {{ ZERO }} ;
    MULT.RC.VV {{ ZERO }} R0 6 {{ ZERO }} {{ M }} ; ACC.ADD ; ACTIVATE.EXACT identity {{ DS }} {{ Y }} {{ op }} ;
    BLT.S {{ k }} {{ bt }} {{ p }}norm ;;
{{- footer(p) }}
{%- endmacro %}

    SET {{ ZERO }} CR0 ; SET {{ S128 }} CR0 ; SET {{ b0 }} CR0 ;;
    INC {{ S128 }} 128 ; SET {{ rem }} {{ cr.tiles }} ; SET {{ one }} CR1 ; LD.MASK {{ ZERO }} {{ cr.masks }} ;;
    ADD LR5 {{ one }} {{ one }} ; LD.MULT R1 {{ ZERO }} {{ cr.ones }} ; BEQ {{ NH }} CR1 m1_batch ;;
    ADD LR6 LR5 LR5 ; BEQ {{ NH }} LR5 m2_batch ;;
    ADD LR7 LR6 LR6 ; BEQ {{ NH }} LR6 m4_batch ;;
    BEQ {{ NH }} LR7 x4_go ;;
{{ xor_path(3) }}
{{ xor_path(4) }}
{{ agg_path(1) }}
{{ agg_path(2) }}
{{ agg_path(4) }}
