{#- consume.asm -- y[i] = relu(mid[i] * u), one row per iteration: handoff's stage 2.

    Design notes
    - mid is stage 1's output (produce.asm), read where stage 1 wrote it: the
      in-place handoff (issue #327). This stage writes no row of mid.
    - MULT.VE by the MULT constant in {{ cr.u }}, ACC (first add), then
      ACTIVATE.QUANTIZE relu stores row LR1 of y.
    - mid is read once and y written once, both in rising row order.
-#}
    SET                 LR0 CR0 ;
    SET                 LR1 CR0 ;;
row_loop:
    LD.MULT             R0 LR1 {{ cr.mid }} ;;
    MULT.VE             LR0 {{ cr.u }} 0 LR0 CR15.L {{ cr.qf }}.L ;
    ACC.ADD.FIRST ;;
    ACTIVATE.QUANTIZE   relu CR15.L {{ cr.qf }}.L {{ cr.y }} LR1 ;;
    INC                 LR1 1 ;;
    BLT.S               LR1 {{ cr.rows }} row_loop ;;
    HALT ;;
