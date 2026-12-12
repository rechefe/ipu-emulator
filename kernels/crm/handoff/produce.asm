{#- produce.asm -- mid[i] = x[i] * s, one row per iteration: handoff's stage 1.

    Design notes
    - It writes mid, the table stage 2 (consume.asm) reads as its input in
      place: the rows stay where this stage left them (issue #327).
    - The loop is ../rows.asm.j2's scaled_rows: MULT.VE by the MULT constant in
      {{ cr.s }}, ACC (first add), then ACTIVATE.QUANTIZE identity stores row
      LR1 of mid (quantized to the case's QF in NX8).
    - x is read once and mid written once, both in rising row order.
-#}
{% import "rows.asm.j2" as loops -%}
    SET                 LR0 CR0 ;
    SET                 LR1 CR0 ;;
{{ loops.scaled_rows("row_loop", cr.x, cr.s, "identity", cr.mid, cr.rows, cr.qf) }}
    HALT ;;
