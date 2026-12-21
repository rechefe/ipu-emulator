{#- window_matmul.asm -- y[i * tiles + t] = a[i, :k] @ w[t * stride : t * stride + k], in NX8 and FP32.

    The template of the crm registry entries (issue #327): one program whose
    weight table w is streamed through MULT.RC.VE window by window, so the
    shape alone sets how the program walks w's rows. Every value counts rows.

    a: (m, k), one XMEM row per row of A; element j of row i is A[i][j].
    w: (rows_w, 128), rows_w = (tiles - 1) * stride + k: window t is rows
       t * stride .. t * stride + k - 1, its row j the weights of element j.
    y: (m * tiles, 128): row i * tiles + t is A[i] times window t.

    Per row i of a: R0 = A[i]; per window t: R_CYCLIC slot 0 = w[t * stride + j]
    and MULT.RC.VE broadcasts A[i][j] (R0 at fixed_idx j) across it, for j in
    0..k-1, accumulating into R_ACC, and ACTIVATE.QUANTIZE stores the row. As
    in matmul_small, MULT reads R_CYCLIC from the cycle-start snapshot, so each
    row is loaded one word before its multiply, and the last multiply of a
    window loads the row after the window, t * stride + k (unused).

    How w is walked, row by row ([tables] in kernel.toml):
    - stride < k: the windows overlap; window t + 1 starts k - stride rows
      below the highest row reached (that prefetch row), a jump back of
      k - stride.
    - stride = k: back to back, one rising stream (the prefetch row is the next
      window's first).
    - stride > k: rows between windows are skipped; stride = 2048 and k = 128
      read the first 129 rows of every other 1024-row page.
    - m > 1: each row of a streams all of w again: m repetitions.
    - The last window's prefetch reads row rows_w: one overhead row.

    LRs (each set by the program): LR0 = row of a and its limit LR1 = m;
    LR4 = row of w loaded; LR5 = fixed_idx j, LR6 = k - 1; LR7 = row of y;
    LR8 = the current window's first row minus 1; LR9 = window t, LR10 =
    tiles; LR11 = stride; LR15 = 0 (R_CYCLIC slot and mask shift).
-#}
    SET                 LR0 CR0 ;
    SET                 LR15 CR0 ;;
    SET                 LR7 CR0 ;;
    SET                 LR1 {{ cr.m }} ;;
    SET                 LR6 {{ cr.k_last }} ;;
    SET                 LR10 {{ cr.tiles }} ;;
    SET                 LR11 {{ cr.stride }} ;;

row_loop:
    LD.MULT             R0 LR0 {{ cr.a }} ;;
    SET                 LR8 {{ cr.minus_one }} ;;
    SET                 LR9 CR0 ;;

tile_loop:
    ADD                 LR4 LR8 CR1 ;
    SET                 LR5 {{ cr.minus_one }} ;;                   {#- LR4 = the window's first row -#}
    LD.MULT.CYCLIC      LR4 {{ cr.w }} LR15 ;;                      {#- load row j = 0 -#}
    ADD                 LR4 LR4 CR1 ;
    ADD                 LR5 LR5 CR1 ;;                              {#- LR4 -> row j = 1; LR5 -> 0 -#}

    MULT.RC.VE          LR15 LR5 0 LR15 CR15.L {{ cr.qf }}.L ;
    ACC.ADD.FIRST ;
    LD.MULT.CYCLIC      LR4 {{ cr.w }} LR15 ;
    BNE                 LR5 LR6 k_loop_pre ;;
    B                   after_k_loop ;;

k_loop_pre:
    ADD                 LR4 LR4 CR1 ;
    ADD                 LR5 LR5 CR1 ;;                              {#- LR4 -> next row; LR5 -> j just loaded -#}

k_loop:
    MULT.RC.VE          LR15 LR5 0 LR15 CR15.L {{ cr.qf }}.L ;
    ACC.ADD ;
    LD.MULT.CYCLIC      LR4 {{ cr.w }} LR15 ;
    BNE                 LR5 LR6 k_loop_pre ;;

after_k_loop:
    ACTIVATE.QUANTIZE   identity CR15.L {{ cr.qf }}.L {{ cr.y }} LR7 ;;
    INC                 LR7 1 ;
    ADD                 LR8 LR8 LR11 ;
    INC                 LR9 1 ;;
    BLT.S               LR9 LR10 tile_loop ;;
    INC                 LR0 1 ;;
    BLT.S               LR0 LR1 row_loop ;;
    HALT ;;
