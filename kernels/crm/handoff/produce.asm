{#- produce.asm -- mid[i] = x[i] * s, one row per iteration: handoff's stage 1.

    Design notes
    - It writes mid, the table stage 2 (consume.asm) reads as its input in
      place: the rows stay where this stage left them (issue #327).
    - MULT.VE multiplies the row in R0 by the MULT constant in {{ cr.s }}; the
      product goes through ACC (first add) and ACTIVATE.QUANTIZE identity
      stores it at row LR1 of mid (quantized to the case's QF in NX8).
    - x is read once and mid written once, both in rising row order.
-#}
    SET                 LR0 CR0 ;
    SET                 LR1 CR0 ;;
row_loop:
    LD.MULT             R0 LR1 {{ cr.x }} ;;
    MULT.VE             LR0 {{ cr.s }} 0 LR0 CR15.L {{ cr.qf }}.L ;
    ACC.ADD.FIRST ;;
    ACTIVATE.QUANTIZE   identity CR15.L {{ cr.qf }}.L {{ cr.mid }} LR1 ;;
    INC                 LR1 1 ;;
    BLT.S               LR1 {{ cr.rows }} row_loop ;;
    HALT ;;
