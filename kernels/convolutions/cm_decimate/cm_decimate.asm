{#- ==========================================================================
    cm_decimate.asm -- stride-2 decimation of a cm plane, cm -> cm, FP32: y[c, io, jo] = x[c, 2 io, 2 jo], ho = ceil(h / 2), wo = ceil(w / 2), the output ring (pad_out) stored zero

    The stride-2 exit of a cm depthwise: dwconv2d_cm at stride 1, then this,
    gives torch's stride-2 'same' depthwise (padding (k - 1) / 2) as a cm
    plane, so a stride-2 MBConv block stays channel-major (no cm_tm_convert).

    LAYOUT cm plane (dwconv2d_cm's "cm_plane"): channel c is nb rows, pixel
    (i, j) at element (i + pad) pitch + pad + j, pitch = w + pad; y the same
    with ho, wo, pad_out (pito = wo + pad_out, nbo rows a channel).

    PASS 1 (2 words a Z row): the whole x stream decimated by 2, Z[d] =
    x[2 d + par] (par = the parity of every sample, (pad pitch + pad) % 2):
    one MULT.RC.VE x 1.0 a 128-row of x, ACC.STRIDE 64 on|on_inv off into
    R_ACC lanes 0..63 (x row 2 z) and 64..127 (2 z + 1), one store a z row.
    Output row io of channel c is then Z elements Zs .. Zs + wo - 1, Zs = c
    nb 64 + io pitch + c0, c0 = (pad pitch + pad - par) / 2.
    PASS 2 (4 words a row): row io of y starts at plane element E = (io +
    pad_out) pito + pad_out, s = E - 128 (y block); its two Z rows (zrow =
    Zs // 128 and the next, R_CYCLIC slots zrow % 4) and its R_MASK row
    (slot 0 lanes [s, s + wo) of the block, slot 1 the lanes spilling into
    the next, slot 2 every lane, slot 3 none) are loaded, then one MULT.RC.VE
    window at R_CYCLIC element Zs - s (masked slot 0) ACC.ADDs the row into
    R_ACC. A row past the block's end stores it and starts the next with
    the window + 128 (slot 1, ACC.ADD.FIRST); a row starting past it first
    flushes (store, then a slot-3 MULT zeroes R_ACC: ring blocks store 0).

    CYCLES: walk.py replays the program word by word (test_cm_decimate pins
    it against the emulator): 2 a Z row (ceil(channels nb / 2) of them) +
    per output row 4 (+1 a spill, +1 a Z carry) + 2 a flushed block +
    channel and setup terms. Words per row bind (LOAD: mask + 2 Z rows).

    ABI (CR0 = 0, CR1 = 1): CR2 x, CR3 y, CR4 z (scratch), CR5 m (R_MASK
    rows, one an output row), CR6 nz - 1, CR7 (par | s0), CR8 (128 - wo |
    pito), CR9 ((pitch - pito) % 512 | pitch % 128), CR10 (pitch // 128 |
    128 (pitch // 128 - 1) % 512), CR11 (ho - 1 | channels - 1), CR12 (cs |
    (cz - cs) % 512), CR13 (cz | (c0 - s0 - pitch + pito) % 512), CR14 (c0
    | 0); cs = nbo 128 - ho pito, cz = nb 64 - ho pitch (the channel-end
    jumps less the row steps). CR15.L = the default DS.

    LRs: 0 zero, 1 two (ACC.STRIDE offset 64), 2 the window (pass 1 the
    x slot), 3 the Z row (pass 1 the x row), 4 the z row (pass 1), 5 s,
    6 Zs % 128, 7 the Z row's slot, 8 the y row (pre-offset -1), 9 io,
    10 the channel, 11 128, 12 pito - 128.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R0/R1/R_CYCLIC/R_MASK at cycle start.
========================================================================== -#}
{%- set DQ = "CR15.L CR0.L" %}
{%- macro MV(rc, slot) %}MULT.RC.VE {{ rc }} CR1 {{ slot }} LR0 {{ DQ }}{% endmacro %}
{%- macro ST(tab, row) %}ACTIVATE.QUANTIZE identity {{ DQ }} {{ tab }} {{ row }}{% endmacro %}
{%- macro PASS1(hs, lbl) %}
{{ lbl }}:
    INC.MODP2 LR2 LR11 9 ; INC LR3 1 ; INC LR4 1 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR2 ;
    {{ MV("LR2", 2) }} ; ACC.STRIDE 64 {{ hs }} off LR0 ;;
    INC.MODP2 LR2 LR11 9 ; INC LR3 1 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR2 ;
    {{ MV("LR2", 2) }} ; ACC.STRIDE 64 {{ hs }} off LR1 ; {{ ST(cr.z, "LR4") }} ; BLT.S LR4 {{ cr.zl }} {{ lbl }} ;;
{%- endmacro %}
    SET LR0 CR0 ; SET LR11 CR0 ; SET LR1 CR0 ;;
    INC LR11 128 ; INC LR1 2 ; SUB LR3 LR0 CR1 ; LD.MASK LR0 {{ cr.m }} ;;
    SUB LR7 LR0 LR11 ; SUB LR2 LR0 LR11 ; SUB LR4 LR0 CR1 ;;
{%- for i in range(4) %}
    INC LR3 1 ; INC.MODP2 LR7 LR11 9 ; LD.MULT.CYCLIC LR3 {{ cr.x }} LR7 ;{% if i == 3 %} BNE {{ cr.ps }}.L CR0 p1o ;{% endif %};
{%- endfor %}
{{ PASS1("on", "p1e") }}
init:
    SET LR5 {{ cr.ps }}.H ; SET LR2 {{ cr.zr }}.H ; SET LR6 {{ cr.cz0 }}.L ;;
    SET LR3 CR1 ; SET LR7 CR0 ; SUB LR8 LR0 CR1 ; {{ MV("LR2", 3) }} ; ACC.ADD.FIRST ;;
    SUB LR10 LR0 CR1 ; SET LR12 {{ cr.tp }}.H ;;
    SUB LR12 LR12 LR11 ; BEQ CR0 CR0 cek ;;
row:
    INC LR9 1 ; INC.MODP2 LR2 {{ cr.dr }}.L 9 ; DEC LR3 1 ; LD.MASK LR9 {{ cr.m }} ; BLT.S LR6 LR11 w2 ;;
    INC LR3 1 ; INC.MODP2 LR7 LR11 9 ; SUB LR6 LR6 LR11 ;;
w2:
    LD.MULT.CYCLIC LR3 {{ cr.z }} LR7 ; BLT.S LR5 LR11 w3 ;;
fl:
    INC LR8 1 ; SUB LR5 LR5 LR11 ; INC.MODP2 LR2 LR11 9 ; {{ ST(cr.y, "LR8") }} ;;
    {{ MV("LR2", 3) }} ; ACC.ADD.FIRST ; BGE.S LR5 LR11 fl ;;
w3:
    INC.MODP2 LR7 LR11 9 ; INC LR3 1 ; ADD LR6 LR6 {{ cr.dr }}.H ; LD.MULT.CYCLIC LR3 {{ cr.z }} LR7 ;
    BLT.S {{ cr.tp }}.L LR5 spill ;;
    ADD LR3 LR3 {{ cr.qs }}.L ; INC.MODP2 LR7 {{ cr.qs }}.H 9 ; ADD LR5 LR5 {{ cr.tp }}.H ;
    {{ MV("LR2", 0) }} ; ACC.ADD ; BLT.S LR9 {{ cr.hc }}.L row ;;
ce:
    ADD LR5 LR5 {{ cr.cj }}.L ; INC.MODP2 LR2 {{ cr.cj }}.H 9 ; ADD LR6 LR6 {{ cr.zr }}.L ;;
cek:
    SUB LR9 LR0 CR1 ; BLT.S LR6 LR11 ce3 ;;
    SUB LR6 LR6 LR11 ; INC LR3 1 ; INC.MODP2 LR7 LR11 9 ; BEQ CR0 CR0 cek ;;
ce3:
    INC LR10 1 ; BLT.S LR10 {{ cr.hc }}.H row ;;
    SUB LR5 LR5 {{ cr.ps }}.H ;;
fin:
    INC LR8 1 ; SUB LR5 LR5 LR11 ; {{ ST(cr.y, "LR8") }} ;;
    {{ MV("LR2", 3) }} ; ACC.ADD.FIRST ; BGE.S LR5 LR11 fin ;;
    HALT ;;
spill:
    INC LR8 1 ; ADD LR3 LR3 {{ cr.qs }}.L ; INC.MODP2 LR7 {{ cr.qs }}.H 9 ;
    {{ MV("LR2", 0) }} ; ACC.ADD ; {{ ST(cr.y, "LR8") }} ;;
    INC.MODP2 LR2 LR11 9 ; ADD LR5 LR5 LR12 ; {{ MV("LR2", 1) }} ; ACC.ADD.FIRST ; BLT.S LR9 {{ cr.hc }}.L row ;;
    BEQ CR0 CR0 ce ;;
{{ PASS1("on_inv", "p1o") }}
    BEQ CR0 CR0 init ;;
