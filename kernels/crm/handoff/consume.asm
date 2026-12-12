{#- consume.asm -- y[i] = relu(mid[i] * u), one row per iteration: handoff's stage 2.

    Design notes
    - mid is stage 1's output (produce.asm), read where stage 1 wrote it: the
      in-place handoff (issue #327). This stage writes no row of mid.
    - The loop is ../rows.asm.j2's scaled_rows: MULT.VE by the MULT constant in
      {{ cr.u }}, ACC (first add), then ACTIVATE.QUANTIZE relu stores row LR1 of y.
    - mid is read once and y written once, both in rising row order.
-#}
{% import "rows.asm.j2" as loops -%}
    SET                 LR0 CR0 ;
    SET                 LR1 CR0 ;;
{{ loops.scaled_rows("row_loop", cr.mid, cr.u, "relu", cr.y, cr.rows, cr.qf) }}
    HALT ;;
