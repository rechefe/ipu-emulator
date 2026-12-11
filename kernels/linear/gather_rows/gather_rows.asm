{#- ==========================================================================
    gather_rows.asm -- y[i] = table[idx[i]] for up to 15 host-known row
    indices a call (token ids, fixed tables), or the scatter y[idx[i]] =
    x[i] (accumulate: y[idx[i]] += x[i], duplicates in order), FP32

    The embedding lookup of a VLM (SmolVLA D 960, OpenVLA D 4096): the host
    knows the token ids, so they come in CRs, one 16-bit half each; the host
    loops calls of up to 15. One binary for every vocabulary, width, count
    and mode: all are CRs. The ISA moves no data into an LR or a CR, so an
    index computed in XMEM cannot become an address here: onehot_gather is
    the on-chip route.

    LAYOUT (kernel.toml), token-major rows of D features, ct = ceil(D / 128)
    XMEM rows a row (zero past D):
      gather   table [vocab, D] -> y [count, D]: y row i ct + j = table row
               idx_i ct + j.
      scatter  x [count, D] -> out [vocab, D]: out row idx_i ct + j = x row
               i ct + j (+ out's own row with accumulate). out starts as the
               region holds it (zero in a fresh test region; a resident table
               in a chain); rows no index names are not touched.

    INDICES. idx_0 comes as nb0 = (idx_0 - 32768) ct (CR7, 32-bit); idx_1 ..
    idx_14 as halves h = idx - 32768 (CR8 .. CR14, .L then .H), so a half's
    sign extension covers 0 .. 65535. The LR slot has no multiply: index i's
    copy loop adds h_(i+1) into nb once a word, ct words, so nb holds the
    next index's (idx - 32768) ct when it starts; its first row is nb +
    32768 ct (CR4). The blocks are unrolled over the 15 halves (the only
    Jinja loop, over a constant).

    MAPPING. A copy word loads chunk k into R_CYCLIC slot 0 while its MULT
    (x 1.0, reading the slot at cycle start) passes chunk k - 1 to ACC and
    the AAQ stores it: one word a 128-lane load / store pair. Gather / scatter
    index i: a start word (row pointer, loop end, h; chunk 0's load), ct - 1
    copy words, an end word (the last chunk's store, the count test); ct = 1
    skips the loop. Scatter-add: two words a chunk (out's row, then x's next
    row; x + out summed in ACC, stored over out's row), then a tail word.
      CYCLES  gather, scatter   3 + count (ct + 1)
              scatter-add       4 + count (2 ct + 1)
    pinned by test_gather_rows.py. 50 tokens = 4 calls (15, 15, 15, 5):
    SmolVLA D 960 (ct 8) 462 cycles, OpenVLA D 4096 (ct 32) 1,662.

    LIMITS. idx < 65536 (16-bit halves), vocab ct <= 2^20 rows (the XMEM
    offset field), count <= 15 a call, D <= 65536.

    ABI (CR0 = 0, CR1 = 1 hardwired; kernel.toml [abi]):
      CR2 table | x, CR3 y | out, CR4 32768 ct (- 1 scatter), CR5 the loop
      end's bias, CR6 (.L the count test's limit, .H ct - 2), CR7 nb0, CR8 ..
      CR14 the halves, CR15 (.L DS every lane, .H mode 0 gather / 1 scatter
      / 2 scatter-add). QF CR0.L.

    Word rules: LR and COND read LRs at cycle start, LOAD/MULT/ACC/AAQ after
    the word's LR writes; MULT reads R_CYCLIC at cycle start.
========================================================================== -#}
{%- set K = 15 %}
{%- set DS = "CR15.L" %}
{%- set MODE = "CR15.H" %}
{%- set QF = "CR0.L" %}
{%- set SRC = "CR2" %}     {#- table (gather) | x (scatter) -#}
{%- set DST = "CR3" %}     {#- y (gather) | out (scatter) -#}
{%- set BIAS = "CR4" %}
{%- set ENDB = "CR5" %}
{%- set LIM = "CR6.L" %}
{%- set CTM2 = "CR6.H" %}
{%- set hs = [cr.h12 ~ ".L", cr.h12 ~ ".H", cr.h34 ~ ".L", cr.h34 ~ ".H",
               cr.h56 ~ ".L", cr.h56 ~ ".H", cr.h78 ~ ".L", cr.h78 ~ ".H",
               cr.h910 ~ ".L", cr.h910 ~ ".H", cr.h1112 ~ ".L", cr.h1112 ~ ".H",
               cr.h1314 ~ ".L", cr.h1314 ~ ".H"] %}
{%- set zero = "LR0" %}    {#- 0: R_CYCLIC slot, mask shift -#}
{%- set p = "LR1" %}       {#- gather: table row | scatter: x row -#}
{%- set q = "LR2" %}       {#- gather: y row | scatter: out row -#}
{%- set nb = "LR3" %}      {#- the next index's (idx - 32768) ct, built -#}
{%- set end = "LR4" %}     {#- the copy loop's last test value -#}

{%- macro copy(load_lr, load_cr, store_lr) -%}
LD.MULT.CYCLIC {{load_lr}} {{load_cr}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{DST}} {{store_lr}}
{%- endmacro %}
{%- macro pass_last(store_lr) -%}
MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{DST}} {{store_lr}}
{%- endmacro %}

    SET {{zero}} CR0 ; SET {{nb}} {{cr.nb0}} ;
    BNE {{MODE}} CR0 scat ;;
    SUB {{q}} {{zero}} CR1 ;;
{%- for i in range(K) %}
{%- set h = hs[i] if i < K - 1 else none %}
g{{i}}:
    ADD {{p}} {{nb}} {{BIAS}} ; ADD {{end}} {{nb}} {{ENDB}} ;{% if h %} SET {{nb}} {{h}} ;{% endif %}
    LD.MULT.CYCLIC {{p}} {{SRC}} {{zero}} ;
    BLT.S {{CTM2}} CR0 g{{i}}_x ;;
g{{i}}_l:
    INC {{p}} 1 ; INC {{q}} 1 ;{% if h %} ADD {{nb}} {{nb}} {{h}} ;{% endif %}
    {{ copy(p, SRC, q) }} ;
    BLT.S {{p}} {{end}} g{{i}}_l ;;
g{{i}}_x:
    INC {{q}} 1 ;
    {{ pass_last(q) }} ;
    {% if i < K - 1 %}BGE.S {{q}} {{LIM}} done{% else %}B done{% endif %} ;;
{%- endfor %}
scat:
    SET {{p}} CR0 ;
    BEQ {{MODE}} CR1 s0 ;;
    {#- scatter-add: out's row (W1), then x's next row (W2), a tail word -#}
    ADD {{q}} {{nb}} {{BIAS}} ; ADD {{end}} {{nb}} {{ENDB}} ; SET {{nb}} CR0 ;
    LD.MULT.CYCLIC {{p}} {{SRC}} {{zero}} ;;
{%- for i in range(K) %}
{%- set h = hs[i] if i < K - 1 else none %}
a{{i}}:
    INC {{q}} 1 ;{% if h %} ADD {{nb}} {{nb}} {{h}} ;{% endif %}
    LD.MULT.CYCLIC {{q}} {{DST}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD.FIRST ;;
    INC {{p}} 1 ;
    LD.MULT.CYCLIC {{p}} {{SRC}} {{zero}} ;
    MULT.RC.VE {{zero}} CR1 0 {{zero}} {{DS}} {{QF}} ; ACC.ADD ;
    ACTIVATE.QUANTIZE identity {{DS}} {{QF}} {{DST}} {{q}} ;
    BLT.S {{q}} {{end}} a{{i}} ;;
    ADD {{q}} {{nb}} {{BIAS}} ; ADD {{end}} {{nb}} {{ENDB}} ; SET {{nb}} CR0 ;
    BGE.S {{p}} {{LIM}} done ;;
{%- endfor %}
{%- for i in range(K) %}
{%- set h = hs[i] if i < K - 1 else none %}
s{{i}}:
    ADD {{q}} {{nb}} {{BIAS}} ; ADD {{end}} {{nb}} {{ENDB}} ;{% if h %} SET {{nb}} {{h}} ;{% endif %}
    LD.MULT.CYCLIC {{p}} {{SRC}} {{zero}} ;
    BLT.S {{CTM2}} CR0 s{{i}}_x ;;
s{{i}}_l:
    INC {{p}} 1 ; INC {{q}} 1 ;{% if h %} ADD {{nb}} {{nb}} {{h}} ;{% endif %}
    {{ copy(p, SRC, q) }} ;
    BLT.S {{q}} {{end}} s{{i}}_l ;;
s{{i}}_x:
    INC {{q}} 1 ; INC {{p}} 1 ;
    {{ pass_last(q) }}{% if i < K - 1 %} ;
    BGE.S {{p}} {{LIM}} done{% endif %} ;;
{%- endfor %}
done:
    HALT ;;
