{#- Bilinear resize, token-major FP32: torch F.interpolate(mode="bilinear").

    Per output row oy, two passes (tables.py lays out the scratch s):
      vertical   T'[ix] = wy0 x[uc, ix] + wy1 x[uc + 1, ix], every input
                 column and tile, 2 words a row (v_loop), into s;
      horizontal y[oy, ox] = wa T'[m] + wb T'[m + 1], 2 words an output a
                 tile, the two taps resident in R_CYCLIC.
    Both axes: N(o) = A o + B, u = floor(N / D) (walk.py). Vertical: uc =
    clamp(u, 0, h_in - 2), advanced by row_loop's while (P = N, Q = D (uc + 1)).
    Horizontal: m = u + 1 indexes T' (T'[0] and T'[w_in + 1] are zero rows);
    the next output starts a new interval iff r >= D - A (r = N mod D), so
    each block's first word picks the second word: w2i (same taps) or w2t
    (load T'[m + 2] over the old left tap, r -= D). The slot roles alternate
    with m, so the loop is written twice: parity 0 (left tap in slot 0) and
    parity 1 (left tap in slot 256). Horizontal weights sit in R0 lanes
    1 + 2 j, 2 + 2 j for 63 outputs a chunk; an exit word a chunk loads the next.

    ABI: CR2 x, CR3 y, CR4 s; CR5 = (ct, A); CR6 = (-D, D - A);
    CR7 = (rem0, st0); CR8 = (first chunk limit, v_loop limit);
    CR9 = (last chunk row, h_in - 2); CR10 = (nv, wct); CR11 = (Ay, Dy);
    CR12 = (By, ky0); CR13 = (kx0, ky0 + h_out); CR15 = (DS, QF).

    LR0 = 0; LR1 = 256; LR2 weight index (v: x pointer y0); LR3 y pointer
    (v: x pointer y1); LR4 r (v: T' store pointer); LR5 T' load pointer
    (v: 1, wy1's index); LR6 chunk limit; LR7 chunk row; LR8 tile;
    LR9 oy * wct - ct; LR10 x row of uc; LR11 P; LR12 Q; LR13 Ky row;
    LR14 uc; LR15 = 125, a full chunk's limit.
-#}
    SET LR0 CR0 ; SET LR1 CR0 ; SET LR15 CR0 ;;
    INC LR1 255 ; INC LR15 125 ; SET LR10 CR0 ;;
    INC LR1 1 ; SET LR11 CR12.L ; SET LR12 CR11.H ;;
    SET LR13 CR12.H ; SET LR14 CR0 ; SUB LR9 LR0 CR5.L ;;
row_loop:
    BLT.S LR11 LR12 row_go ;;
    BGE.S LR14 CR9.H row_go ;;
    ADD LR12 LR12 CR11.H ; ADD LR10 LR10 CR10.L ; INC LR14 1 ; B row_loop ;;
row_go:
    SET LR2 LR10 ; ADD LR3 LR10 CR10.L ; SET LR5 CR1 ; LD.MULT R0 LR13 CR4 ;;
    SET LR4 CR7.H ; SET LR8 CR0 ; LD.MULT.CYCLIC LR2 CR2 LR0 ;;
    LD.MULT.CYCLIC LR3 CR2 LR1 ;;
v_loop:
    INC LR2 1 ; MULT.RC.VE LR0 LR0 0 LR0 CR15.L CR15.H ; ACC.ADD.FIRST ;
    LD.MULT.CYCLIC LR2 CR2 LR0 ;;
    INC LR3 1 ; INC LR4 1 ; MULT.RC.VE LR1 LR5 0 LR0 CR15.L CR15.H ; ACC.ADD ;
    ACTIVATE.EXACT identity CR15.L CR4 LR4 ; LD.MULT.CYCLIC LR3 CR2 LR1 ;
    BLT.S LR4 CR8.H v_loop ;;
    MULT.RC.VE LR0 LR0 0 LR0 CR15.L CR15.H ; ACC.ADD.FIRST ;;
    INC LR4 1 ; MULT.RC.VE LR1 LR5 0 LR0 CR15.L CR15.H ; ACC.ADD ;
    ACTIVATE.EXACT identity CR15.L CR4 LR4 ;;
h_start:
    SET LR5 LR8 ; SET LR4 CR7.L ; SET LR2 LR0 ; LD.MULT.CYCLIC LR5 CR4 LR0 ;;
    ADD LR5 LR5 CR5.L ; SET LR6 CR8.L ; SET LR7 CR13.L ; LD.MULT.CYCLIC LR5 CR4 LR1 ;;
    ADD LR3 LR9 LR8 ; INC LR8 1 ; LD.MULT R0 LR7 CR4 ;;
w1_0:
    INC LR2 1 ; ADD LR3 LR3 CR5.L ; ADD LR4 LR4 CR5.H ;
    MULT.RC.VE LR0 LR2 0 LR0 CR15.L CR15.H ; ACC.ADD.FIRST ; BGE.S LR4 CR6.H w2t_0 ;;
    INC LR2 1 ; MULT.RC.VE LR1 LR2 0 LR0 CR15.L CR15.H ; ACC.ADD ;
    ACTIVATE.EXACT identity CR15.L CR3 LR3 ; BLT.S LR2 LR6 w1_0 ;;
    INC LR7 1 ; SET LR2 LR0 ; SET LR6 LR15 ; LD.MULT R0 LR7 CR4 ; BLT.S LR7 CR9.L w1_0 ;;
    B tile_end ;;
w2t_0:
    INC LR2 1 ; ADD LR4 LR4 CR6.L ; ADD LR5 LR5 CR5.L ; LD.MULT.CYCLIC LR5 CR4 LR0 ;
    MULT.RC.VE LR1 LR2 0 LR0 CR15.L CR15.H ; ACC.ADD ;
    ACTIVATE.EXACT identity CR15.L CR3 LR3 ; BGE.S LR2 LR6 exit_t0 ;;
w1_1:
    INC LR2 1 ; ADD LR3 LR3 CR5.L ; ADD LR4 LR4 CR5.H ;
    MULT.RC.VE LR1 LR2 0 LR0 CR15.L CR15.H ; ACC.ADD.FIRST ; BGE.S LR4 CR6.H w2t_1 ;;
    INC LR2 1 ; MULT.RC.VE LR0 LR2 0 LR0 CR15.L CR15.H ; ACC.ADD ;
    ACTIVATE.EXACT identity CR15.L CR3 LR3 ; BLT.S LR2 LR6 w1_1 ;;
    INC LR7 1 ; SET LR2 LR0 ; SET LR6 LR15 ; LD.MULT R0 LR7 CR4 ; BLT.S LR7 CR9.L w1_1 ;;
    B tile_end ;;
w2t_1:
    INC LR2 1 ; ADD LR4 LR4 CR6.L ; ADD LR5 LR5 CR5.L ; LD.MULT.CYCLIC LR5 CR4 LR1 ;
    MULT.RC.VE LR0 LR2 0 LR0 CR15.L CR15.H ; ACC.ADD ;
    ACTIVATE.EXACT identity CR15.L CR3 LR3 ; BLT.S LR2 LR6 w1_0 ;;
    INC LR7 1 ; SET LR2 LR0 ; SET LR6 LR15 ; LD.MULT R0 LR7 CR4 ; BLT.S LR7 CR9.L w1_0 ;;
    B tile_end ;;
exit_t0:
    INC LR7 1 ; SET LR2 LR0 ; SET LR6 LR15 ; LD.MULT R0 LR7 CR4 ; BLT.S LR7 CR9.L w1_1 ;;
tile_end:
    BLT.S LR8 CR5.L h_start ;;
    ADD LR9 LR9 CR10.H ; ADD LR11 LR11 CR11.L ; INC LR13 1 ;;
    BLT.S LR13 CR13.H row_loop ;;
    HALT ;;
