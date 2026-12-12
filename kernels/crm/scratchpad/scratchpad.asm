{#- scratchpad.asm -- y[i] = relu(u * s * x[(i * step) % rows]), through a scratch table.

    Design notes
    - The write loop stores pad[i] = x[i] * s for i in 0..rows-1, in rising
      order; the read loop then reads pad back in the order
      (i * step) % rows and stores y[i] = relu(pad[(i * step) % rows] * u).
      pad is a scratchpad table (issue #327): written, then read in an order
      unrelated to the one it was written in, both within this one kernel, so
      kernel.toml declares it whole_run.
    - Each row: LD.MULT into R0, MULT.VE by a MULT constant with ACC.ADD.FIRST,
      then ACTIVATE.QUANTIZE stores the accumulator (quantized to the case's QF
      in NX8).
    - The read row LR2 steps by step (< rows) and wraps by adding -rows once.

    LRs (each set by the program): LR0 = 0 (MULT element and mask shift);
    LR1 = the row written (pad, then y); LR2 = the row of pad read.
-#}
    SET                 LR0 CR0 ;
    SET                 LR1 CR0 ;;
write_loop:
    LD.MULT             R0 LR1 {{ cr.x }} ;;
    MULT.VE             LR0 {{ cr.s }} 0 LR0 CR15.L {{ cr.qf }}.L ;
    ACC.ADD.FIRST ;;
    ACTIVATE.QUANTIZE   identity CR15.L {{ cr.qf }}.L {{ cr.pad }} LR1 ;;
    INC                 LR1 1 ;;
    BLT.S               LR1 {{ cr.rows }} write_loop ;;

    SET                 LR1 CR0 ;
    SET                 LR2 CR0 ;;
read_loop:
    LD.MULT             R0 LR2 {{ cr.pad }} ;;
    MULT.VE             LR0 {{ cr.u }} 0 LR0 CR15.L {{ cr.qf }}.L ;
    ACC.ADD.FIRST ;;
    ACTIVATE.QUANTIZE   relu CR15.L {{ cr.qf }}.L {{ cr.y }} LR1 ;;
    INC                 LR1 1 ;
    ADD                 LR2 LR2 {{ cr.step }} ;;
    BLT.S               LR2 {{ cr.rows }} no_wrap ;;
    ADD                 LR2 LR2 {{ cr.minus_rows }} ;;
no_wrap:
    BLT.S               LR1 {{ cr.rows }} read_loop ;;
    HALT ;;
