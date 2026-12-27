{#- ==========================================================================
    splice_lanes.asm -- y[r] = [a[r, START : START + TAKE] | b[r]], FP32

    LAYOUT: token-major, features in the lanes: a, b and y hold token r in rows
      r CT .. r CT + CT - 1, y 0 past its last feature.
    TOKEN: straight-line. Its rows, a's then b's, go to R_CYCLIC's four slots in
      turn, one a word. A y row is the window of 128 lanes at its first feature,
      over two rows loaded one after the other: read (times 1.0) a word after
      the later of them is loaded, before a fourth row past the first replaces
      it, and stored in the same word. The y row a and b share takes two words,
      added: each part's window under R_MASK's slot of its lanes (1 a's, 2 b's).
      The mask makes the other lanes 0 whatever they hold: a's window may reach a
      slot the first token has not loaded, and NaN times 0 would be NaN.
    CYCLES: 5 + rows WORDS, WORDS = the token's: at most 3 past its loads or stores
      (pinned by test_splice_lanes.py).
    ABI: CR2 a  CR3 b  CR4 y  CR5 masks  CR6 = the row before a's first, the step
      from a token's last row to the next's first  CR7 = START % 128 - 128 | b's
      first window - 128  CR8 = y rows - 2  CR9 = ds(a's last lanes) | ds(y's)
      CR15 ds(128) | QF.
========================================================================== -#}
{%- set DS = cr.ds_qf ~ ".L" %}
{%- set QF = cr.ds_qf ~ ".H" %}
{%- set Z = "LR0" %}      {#- 0: slot 0, mask shift -#}
{%- set slot = ["LR0", "LR1", "LR2", "LR3"] %}   {#- R_CYCLIC's slots: 0, 128, 256, 384 -#}
{%- set pa = "LR4" %}     {#- a's row -#}
{%- set pb = "LR5" %}     {#- b's row -#}
{%- set q = "LR6" %}      {#- y's row -#}
{%- set wa = "LR7" %}     {#- a's window -#}
{%- set wb = "LR8" %}     {#- b's window -#}
{%- set shared = take % 128 > 0 and join %}   {#- a y row holds both -#}
{%- set n = n_a + ct_b %}
{%- set y_a = (take + 127) // 128 %}
{#- the token's windows: (of b, the last row loaded for it, whether it ends a y row) -#}
{%- set windows = [] %}
{%- for j in range(y_a) %}
{%- set need = [j + (1 if start % 128 else 0), n_a - 1] | min %}
{%- set _ = windows.append((false, need, not (shared and j == y_a - 1))) %}
{%- endfor %}
{%- for k in range(ct_y - take // 128 if join else 0) %}
{%- set _ = windows.append((true, n_a + ([k, ct_b - 1] | min), true)) %}
{%- endfor %}
{%- set at = [] %}        {#- each window's word -#}
{%- for _b, need, _end in windows %}
{%- set _ = at.append([need + 1, (at[-1] + 1) if at else 0] | max) %}
{%- endfor %}

    SET {{Z}} CR0 ; SET {{slot[1]}} CR0 ; SET {{pa}} {{cr.pa}}.L ;;
    INC {{slot[1]}} 128 ; SUB {{q}} {{Z}} CR1 ; SUB {{pb}} {{Z}} CR1 ;;
    ADD {{slot[2]}} {{slot[1]}} {{slot[1]}} ;;
    ADD {{slot[3]}} {{slot[2]}} {{slot[1]}}{% if join %} ; LD.MASK {{Z}} {{cr.masks}}{% endif %} ;;
token:
{%- for t in range(at[-1] + 1) %}
{%- set ops = [] %}
{%- if t == 0 %}
{%- set _ = ops.append("ADD " ~ pa ~ " " ~ pa ~ " " ~ cr.pa ~ ".H ; SET " ~ wa ~ " " ~ cr.first ~ ".L ; SET " ~ wb ~ " " ~ cr.first ~ ".H") %}
{%- elif t < n %}
{%- set _ = ops.append("INC " ~ (pa if t < n_a else pb) ~ " 1") %}
{%- endif %}
{%- if t in at %}
{%- set of_b, need, ends = windows[at.index(t)] %}
{%- set _ = ops.append("INC " ~ (wb if of_b else wa) ~ " 128") %}
{%- if ends %}{% set _ = ops.append("INC " ~ q ~ " 1") %}{% endif %}
{%- endif %}
{%- if t < n %}
{%- set _ = ops.append("LD.MULT.CYCLIC " ~ ((pa ~ " " ~ cr.a) if t < n_a else (pb ~ " " ~ cr.b)) ~ " " ~ slot[t % 4]) %}
{%- endif %}
{%- if t in at %}
{%- set i = at.index(t) %}
{%- set of_b, need, ends = windows[i] %}
{%- set joins = shared and i == y_a %}
{%- set mask = 2 if joins else (0 if ends else 1) %}
{%- set lanes = cr.ds_a ~ ".H" if i == windows | length - 1 else (cr.ds_a ~ ".L" if i == y_a - 1 else DS) %}
{%- set _ = ops.append("MULT.RC.VE " ~ (wb if of_b else wa) ~ " CR1 " ~ mask ~ " " ~ Z ~ " " ~ lanes ~ " " ~ QF) %}
{%- set _ = ops.append("ACC.ADD" if joins else "ACC.ADD.FIRST") %}
{%- if ends %}{% set _ = ops.append("ACTIVATE.EXACT identity " ~ lanes ~ " " ~ cr.y ~ " " ~ q) %}{% endif %}
{%- endif %}
{%- if t == at[-1] %}{% set _ = ops.append("BLT.S " ~ q ~ " " ~ cr.last ~ ".L token") %}{% endif %}
    {{ ops | join(" ; ") }} ;;
{%- endfor %}
    HALT ;;
