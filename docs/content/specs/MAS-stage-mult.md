# Multiply Stage

## 1. Purpose

The MULT (Multiply) stage performs the following tasks:

- **Dequantize:** Converts each NX8 input element to FP32, with the format
  from the quantization format (`qf`) and the scale of its row.
- **Multiply:** Multiplies 128 pairs of FP32 elements. The operands come from
  `R0`/`R1`, `R_CYCLIC` or a scalar. Each product is an FP32 value.
- **Mask:** Replaces the products of masked elements with a pad value. The mask
  comes from `R_MASK`.
- **Load:** Owns the load instructions (`LDR_MULT_REG`, `LDR_CYCLIC_MULT_REG`,
  `LDR_MULT_MASK_REG`). Writes the load data from XMEM into one of the stage
  registers: `R0`, `R1`, one slot of `R_CYCLIC` or `R_MASK`. A load into `R0`,
  `R1` or `R_CYCLIC` also writes the `qf` of the row.

## 2. Block Diagram

```mermaid
flowchart LR
    LD["load_data"]:::io
    IN["op_mult, op_load,<br>operands_mult, operands_load,<br>qf, ds, aaq_bus, acc_bus"]:::io

    subgraph REGS["Stage registers (written at T+1)"]
        RA["R0 / R1<br>+ metadata, qf"]:::reg
        RC["R_CYCLIC<br>+ metadata, qf per slot"]:::reg
        RMASK["R_MASK<br>8 x 128-bit"]:::reg
    end

    LDW["Stage 1<br>Load Write"]:::blk
    CHK["Stage 1<br>qf check<br>and clamp"]:::blk
    SEL["Stage 1<br>Operand Select"]:::blk
    MB["Stage 1<br>Mask Build<br>(slot, shift, AND)"]:::blk

    subgraph L1["T+1"]
        OPS["operands a, b<br>2 x 128 x NX8<br>+ qf, metadata"]:::reg
        MSK["mask<br>128-bit"]:::reg
        P1["pipe:<br>op_mult, mask_type,<br>aaq_bus, acc_bus,<br>events (9 bits)"]:::reg
    end

    MUL["Stage 2<br>Unpack to FP16 (1+8+7)<br>Multiply, Normalize<br>Pad"]:::blk

    subgraph L2["T+2"]
        RES["mult_res<br>128 x 24 bits<br>(FP32 [31:8])"]:::reg
        P2["aaq_bus, acc_bus"]:::reg
        CAUSE["cause<br>(sticky)"]:::reg
    end

    LD --> LDW
    IN --> CHK
    CHK -- "stored qf" --> LDW
    LDW --> RA
    LDW --> RC
    LDW --> RMASK
    IN --> SEL
    RA --> SEL
    RC --> SEL
    IN --> MB
    RMASK --> MB
    SEL --> OPS
    MB --> MSK
    IN --> P1
    CHK -- "events" --> P1
    OPS --> MUL
    MSK --> MUL
    P1 --> MUL
    MUL --> RES
    P1 --> P2
    P1 -- "OR" --> CAUSE
    CAUSE -- "OR" --> CAUSE

    classDef io fill:none,stroke:none
    classDef blk fill:#2e9e8c,stroke:#1a7060,color:#fff
    classDef reg fill:#e6b800,stroke:#b38a00,color:#000
```

MULT has two pipeline stages. Each yellow column is one register level; an
instruction that enters at cycle `T` drives `mult_res` at `T+2`.

| Stage | Logic | Register level after it |
|-------|-------|-------------------------|
| 1 `[T, T+1[` | Reads `R0`, `R1`, `R_CYCLIC` and `R_MASK`. Operand select (`Ra`, `R_CYCLIC` window, `CR` constant). Mask build (`R_MASK` slot, `mask_shift` shift-and-AND with the partition vectors of `num_partitions`, AND with the active elements of `ds`). Operand checks: `qf` of a load (single fields and fit), `CR` constant, `rc_off`, `mask_shift`, reserved `op_mult`, out-of-range `valid_elements` and `valid_partitions`; decodes the 9 event bits and builds the stored `qf` (sections 3.1.3, 3.1.5). Load write. | `T+1`: the two operands `a` and `b` as NX8 (2 x 128 x 8 bits) with their `qf` and metadata, the 128-bit mask, `op_mult`, `mask_type`, `aaq_bus`, `acc_bus` and the 9 event bits. The load updates `R0`, `R1`, `R_CYCLIC` or `R_MASK`. |
| 2 `[T+1, T+2[` | Per lane: decode of the special codes, unpack of each operand to FP16 (1 + 8 + 7 bits, clamp codes normalized), 8 x 8 mantissa multiply, normalize, product overflow and flush to zero (below). Pad: where the mask bit is `0`, the pad value of `mask_type`. Arithmetic events (`MULT_OVERFLOW`, `MULT_NAN_RESULT`). OR of all the event bits into `cause`. | `T+2`: `mult_res`, `aaq_bus`, `acc_bus` and the sticky `cause` register. |

**Register read and write timing.** Stage 1 reads every stage register, and a
load writes every stage register at `T+1`, at the end of stage 1. The MULT of a
word reads the values from before the load of the same word, and the next word
sees the load ([IPU ARCH 6.3](ARCH-ipu-top.md#63-register-read-timing)). A word
can hold a LOAD-slot instruction (`op_load`) and a MULT-slot instruction (`op_mult`)
([IPU ARCH 5](ARCH-ipu-top.md#5-instruction-word)), so both run in stage 1 in the
same cycle.

**Operands at `T+1`.** Operand select turns every MULT form into a lane-wise
`a[i] x b[i]`: a scalar (`CR` constant or one `Ra` element) is broadcast to the
128 lanes. Operand `a` comes from `R0`/`R1` or `R_CYCLIC`; operand `b` comes
from `R_CYCLIC` or a `CR` constant (section 4.1). The operands cross the `T+1`
register as NX8, the narrowest point (2 x 128 x 8 bits; FP32 would be 4 times
wider). Their formats cross as one stored `qf` (9 bits) and one metadata
(9 bits) per row: one row for `Ra`, at most two rows for an `R_CYCLIC` window
(with the first lane of the second row), and the fields of a `CR` constant
(section 3.1.3). Stage 2 selects the format of each lane.

**Multiply (stage 2).** Each lane first unpacks both NX8 operands to an "FP16"
of 1 sign bit, 8 exponent bits (the FP32 exponent field) and 7 mantissa bits
with a hidden 1. Every NX8 element fits: `fm` is at most 7. A clamp code (the
"subnormals" of NX8, `0.M`) is normalized at the unpack, so every operand is
`1.m` (section 4.1). Then:

```text
sign     = Sa ^ Sb
exponent = ea + eb - 127                    // biased FP32 exponent of the product
mantissa = (1.ma) x (1.mb)                  // 8 x 8 = 16 bits, in [1, 4)
```

The product is in `[1, 4)`, so it normalizes with a shift of 0 or 1 and keeps
at most 15 fraction bits: 1 sign + 8 exponent + 15 fraction = 24 bits. A normal
result is exact and needs no rounding. The product can leave the FP32 normal
range:

| Product | Result |
|---------|--------|
| Above the largest FP32 value | `+inf` or `-inf` |
| Below `2^-126` | `±0`: MULT does not produce subnormals (flush to zero) |

In the normal range this equals the ARCH definition (each operand converted to
FP32, then an FP32 multiply) because every operand converts to FP32 exactly: a row from AaQ, and a
host row or `CR` constant whose scale is chosen as AaQ chooses it (`s` = the FP32
exponent field of the value), keeps `s - Exp` within the FP32 range.

**`cause`.** The operand checks need only the operands, so stage 1 decodes the
9 event bits (section 3.3) and writes the clamped `qf` of a load with the row.
The event bits cross the `T+1` register, and stage 2 ORs them, with its own 2
arithmetic events, into the sticky `cause` register (section 4.3). `cause` is updated at `T+2`, with
`mult_res`.

**`ds`.** Stage 1 uses `valid_partitions`, `num_partitions` and
`valid_elements` for the mask build (section 2.1). Only `mask_type`
(`ds[11:10]`, 2 bits) crosses the `T+1` register, for the pad (section 3.1.4).

### 2.1 Element Masking

Every MULT instruction masks its result
([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)): where the
mask bit of lane `i` is `1`, `mult_res[i]` is the product; where it is `0`,
`mult_res[i]` is the pad value of `mask_type`. The mask is the shifted `R_MASK`
slot ANDed with the active elements of `ds`
([IPU ARCH 8.3](ARCH-ipu-top.md#83-active-elements)). It is built in stage 1 and
applied in stage 2:

| Step | Stage | Inputs | Logic |
|------|-------|--------|-------|
| 1. Slot select | 1 | `R_MASK`, `mask_offset` | 8:1 mux of 128 bits: `M = R_MASK.slot[mask_offset]`. Reads `R_MASK` before the load of the same word (section 2). |
| 2. Shift | 1 | `M`, `num_partitions` | Two chains of 3 steps: left `(M << 1) & partition_vector`, right `(M >> 1) & inverse_partition_vector`. The vectors are constants, chosen by a 4:1 mux on `num_partitions`. |
| 3. Shift select | 1 | The 7 masks, `mask_shift` | 7:1 mux: right 3, 2, 1, `M`, left 1, 2, 3 for `mask_shift` = `-3`-`+3`. A reserved `mask_shift` (`3'b111`) selects `M` and sets `MASK_SHIFT_RESERVED`. The result is `S`. |
| 4. Active elements | 1 | `valid_partitions`, `num_partitions`, `valid_elements` | `A[i] = 1` for the first `valid_elements` lanes of each of the first `valid_partitions` partitions (below). Runs in parallel with steps 1-3: it needs only `ds`. |
| 5. AND | 1 | `S`, `A` | `mask = S & A`: 128 ANDs. |
| Register | `T+1` | | The 128-bit mask and `mask_type` (2 bits). |
| 6. Pad select | 2 | `mask_type` | 4:1 mux of one FP32 constant (table below). |
| 7. Apply | 2 | The mask, the 128 products, the pad | 128 x 2:1 mux: `mult_res[i] = mask[i] ? product[i] : pad`. |
| Register | `T+2` | | `mult_res`. |

![Element masking: mask_offset selects an R_MASK slot, two shift chains make every shift, mask_shift selects one](assets/mult-masking.svg)

The picture shows steps 1-3. Steps 4 and 5 AND its output with the active
elements `A`.

```text
// stage 1
M     = R_MASK.slot[mask_offset]                    // 128 bits
shift = (mask_shift == 3'b111) ? 0 : mask_shift - 3 // -3 .. +3
mask  = M
repeat |shift| times:
    if shift > 0: mask = (mask << 1) & partition_vector          // towards higher lanes
    if shift < 0: mask = (mask >> 1) & inverse_partition_vector  // towards lower lanes

group_size = 128 >> num_partitions                  // 128, 64, 32, 16
for i in 0..127:                                    // IPU ARCH 8.3
    A[i] = (i / group_size < valid_partitions) and (i % group_size < valid_elements)
mask  = mask & A

// stage 2
for i in 0..127:
    mult_res[i] = mask[i] ? product[i] : pad_value
```

**Partition vectors.** The AND after each one-lane shift clears the bit that
crossed into the next partition, so a mask bit never leaves its partition. Each
vector is `1` except at the partition edges (`1^n` is `n` ones, lane `0` first):

| `num_partitions` | Lanes per partition | `partition_vector` (`0` at the first lane of each partition) | `inverse_partition_vector` (`0` at the last lane) |
|------------------|---------------------|------------------------------------------------------------|---------------------------------------------------|
| `0` (1) | `128` | `1^128` | `1^128` |
| `1` (2) | `64` | `0 1^63 0 1^63` | `1^63 0 1^63 0` |
| `2` (4) | `32` | `(0 1^31)` x 4 | `(1^31 0)` x 4 |
| `3` (8) | `16` | `(0 1^15)` x 8 | `(1^15 0)` x 8 |

**Active elements.** The partitions are counted from lane `0` (the leftmost):
only the first `valid_partitions` partitions are active, and in each of them
only the first `valid_elements` lanes. For example, `num_partitions = 2` (4
partitions of 32), `valid_partitions = 3` and `valid_elements = 10` give
`A = 1` at lanes `0`-`9`, `32`-`41` and `64`-`73`; partition 3 (`96`-`127`) is
all `0`.

`A` needs no per-lane comparator: one thermometer decode of `valid_elements`
gives `E[j] = (j < valid_elements)` for `j = 0..127`, one of `valid_partitions`
gives `P[p] = (p < valid_partitions)` for `p = 0..7`, and each lane picks, by a
4:1 mux on `num_partitions`, `A[i] = E[i % group_size] & P[i / group_size]`
(constant wiring for each `num_partitions`).

**Out-of-range `ds`.** The ARCH allows `valid_elements` up to `group_size` and
`valid_partitions` up to the number of partitions (`1 << num_partitions`):

| Value | MULT uses | `cause` |
|-------|-----------|---------|
| `valid_elements > group_size` | `valid_elements = group_size`: every lane of an active partition | `VALID_ELEMENTS_ABOVE_GROUP` |
| `valid_partitions > 1 << num_partitions` | `valid_partitions = 1 << num_partitions`: every partition | `VALID_PARTITIONS_ABOVE_NUM` |

The comparisons already give this result for a larger value, so the clamp
needs no logic in the mask path: only the two compares for the `cause` bits.
`valid_elements = 0` or `valid_partitions = 0` masks every lane and sets no
`cause` bit.

**Pad value.**

| `mask_type` | Pad value | `mult_res[i]` (FP32) |
|-------------|-----------|------|
| `0` | `0` | `24'h00_0000` (`32'h0000_0000`) |
| `1` | `+inf` | `24'h7F_8000` (`32'h7F80_0000`) |
| `2` | `-inf` | `24'hFF_8000` (`32'hFF80_0000`) |
| `3` | `NaN` | `24'h7F_C000` (`32'h7FC0_0000`, quiet `NaN`) |

The mask build is wiring, ANDs, muxes and two thermometer decoders, with no
arithmetic, so it fits in stage 1 next to the operand select. Only 130 bits cross the `T+1` register (the
mask and `mask_type`), not the 1024 bits of `R_MASK`. `R_MASK` is all ones
after reset, so a kernel that never loads it keeps every active product.

### 2.2 NX8 Element Codes

Stage 2 unpacks every NX8 operand to the internal "FP16": 1 sign bit, an 8-bit
exponent `e` (the FP32 exponent field) and a 7-bit mantissa `m` with a hidden 1
(section 4.1). This section lists every code of an element and what it unpacks
to ([IPU ARCH 7.1](ARCH-ipu-top.md#71-nx8-element-format)).

An element is 8 bits, packed from the MSB as `{S?, Exp, M, 0-pad}`:

```text
fe   = exp_format (static) or 1 / 2 by dynamic_exponent (dynamic)   // section 3.1.3
fm   = num_bits - fe - sign                                         // 0-7
Emax = 2^fe - 1
```

`Exp` is subtracted from the scale, so a larger `Exp` is a smaller value:
`Exp = 0` holds the largest values and `Exp = Emax` the smallest.

| Code | `S` | `Exp` | `M` | Value | Unpack to FP16 |
|------|-----|-------|-----|-------|----------------|
| `±inf` | any | `0` | all ones (`2^fm - 1`) | `±inf` | `inf` flag, `e = 8'hFF`, `m = 0` |
| Direct (normal) | any | `0`-`Emax-1`, except the `inf` code | any | `(-1)^S x 2^(s - 127 - Exp) x 1.M` | `e = s - Exp`, `m = M` (left-aligned) |
| Clamp ("subnormal") | any | `Emax` | `!= 0` | `(-1)^S x 2^(s - 127 - (Emax - 1)) x 0.M` | Normalized: `lz` = leading zeros of `M`, `e = s - (Emax - 1) - (lz + 1)`, `m = M << (lz + 1)` |
| Zero | `0` (or no `S`) | `Emax` | `0` | `0` | `zero` flag |
| `NaN` | `1` | `Emax` | `0` | `NaN` (`-0`) | `NaN` flag (FP16 code **TBD**); the product is `NaN` (`24'h7F_C000`) |

- **Direct codes** have a hidden 1. `Exp = 0` with `M` not all ones is the top
  binade, the largest finite values. With `s <= 254`, every direct code is a
  normal FP16 and FP32 value.
- **Clamp codes** are the "subnormals" of NX8, as FP32 field `0` is for FP32:
  they use the exponent of the smallest direct code (`Emax - 1`) and drop the
  hidden 1, so they fill the gap between `0` and the smallest direct value. They
  are the only codes that the unpack normalizes. The AaQ encoder writes them in
  its clamp branch ([AaQ Stage ARCH 4.3.2.2](ARCH-stage-aaq-str.md#4322-exponent-and-mantissa-encoding)).
- **Zero and `NaN`** share `Exp = Emax, M = 0`. `NaN` is `-0`, so it exists only
  in a signed format. In an unsigned format, `Exp = Emax, M = 0` is always zero.
- **`inf`** takes the place of the largest direct value,
  `1.11...1 x 2^(s - 127)`. The ARCH special-values table makes it `inf`; the
  ARCH value formula would read it as that finite value
  ([IPU ARCH 7.1](ARCH-ipu-top.md#71-nx8-element-format), TBD for Jacob). MULT
  follows the table.

**Example: unsigned `e2`, `num_bits = 5`, so `fm = 3` and `Emax = 3`:**

| `Exp` | `M` | Code | Value |
|-------|-----|------|-------|
| `0` | `111` | `inf` | `inf` |
| `0` | `110` | Direct | `1.110 x 2^(s - 127)`, the largest finite value |
| `0` | `000` | Direct | `1.000 x 2^(s - 127)` |
| `2` | `000` | Direct | `1.000 x 2^(s - 129)`, the smallest direct value |
| `3` | `111` | Clamp | `0.111 x 2^(s - 129)`, the largest clamp value |
| `3` | `001` | Clamp | `0.001 x 2^(s - 129)` = `1.0 x 2^(s - 132)`, the smallest nonzero value |
| `3` | `000` | Zero | `0` |

**`fm = 0`** (for example signed `e5m0` in 6 bits, or `num_bits = fe + sign`
after `FORMAT_TOO_NARROW`, section 3.1.3). `M` has no bits, so:

- `Exp = 0` is only the `inf` code: "`M` all ones" holds for an empty field. The
  format has no finite value at `Exp = 0`.
- `Exp = Emax` is only zero (or `NaN`): `M != 0` cannot happen, so there are no
  clamp codes.
- `Exp = 1`-`Emax-1` are the direct values `2^(s - 127 - Exp)`.
- With `fe = 1` as well (`e1m0`), `Emax = 1` leaves no direct code: the only
  values are `0`, `inf` and, if signed, `-inf` and `NaN`.

A `CR` constant uses the same codes, with `fe = exp_format`, `num_bits = 8` and
`fm = 8 - fe - sign` (section 3.1.5).

## 3. Interfaces

`R0`, `R1`, `R_CYCLIC` (with their metadata and stored `qf`) and `R_MASK` are
**internal** to MULT. Only the LOAD-slot instructions write them, and only the
MULT-slot instructions read them.

This section follows the [Multiply Stage ARCH](ARCH-stage-mult.md).

### 3.0 Black Box Diagram

```
                   ┌──────────────────────┐
          clk ────>│                      │
        rst_n ────>│                      │
      op_mult ────>│                      │
      op_load ────>│                      │
operands_mult ────>│     MULT Stage       ├──> mult_res
operands_load ────>│  (owns R0, R1,       ├──> aaq_bus
    load_data ────>│   R_CYCLIC, R_MASK)  ├──> acc_bus
           qf ────>│                      ├──> cause
           ds ────>│                      │
      aaq_bus ────>│                      │
      acc_bus ────>│                      │
                   └──────────────────────┘
```

The widths of each signal are in sections 3.1 and 3.2.

### 3.1 Inputs

| Name | Type and Direction | Description |
|------|--------------------|-------------|
| `clk` | `input logic` | Clock signal. |
| `rst_n` | `input logic` | Asynchronous reset, active low. Asserts asynchronously; the top level deasserts it synchronously to `clk`. See section 4.4. |
| `op_mult` | `input logic [OP_MULT_W-1:0]` | The MULT-slot operation (section 3.1.1). |
| `op_load` | `input logic [OP_LOAD_W-1:0]` | The LOAD-slot operation, in the same word as `op_mult` (section 3.1.1). |
| `operands_mult` | `input logic [OPERANDS_MULT_W-1:0]` | The operands of the MULT-slot instruction, resolved by CTRL. Section 3.1.5. |
| `operands_load` | `input logic [OPERANDS_LOAD_W-1:0]` | The operands of the LOAD-slot instruction, resolved by CTRL. Separate from `operands_mult`: both instructions run in the same cycle. Section 3.1.5. |
| `aaq_bus` | `input logic [AAQ_BUS_W-1:0]` | The AAQ slot and its operands. MULT passes it on unchanged. **TBD:** `AAQ_BUS_W`. |
| `acc_bus` | `input logic [ACC_BUS_W-1:0]` | The ACC slot and its operands. MULT passes it on unchanged. **TBD:** `ACC_BUS_W`. |
| `load_data` | `input logic [1032:0]` | One XMEM row: 128 elements of 8 bits and 9 metadata bits (128 x 8 + 9 = 1033 bits). Section 3.1.2. |
| `qf` | `input logic [8:0]` | The quantization format of the row that a load writes: the 9 bits that MULT uses from a 16-bit half of a `CR`, selected by CTRL. Used only by `LDR_MULT_REG` and `LDR_CYCLIC_MULT_REG`. Section 3.1.3. |
| `ds` | `input logic [15:0]` | The data structure: a 16-bit half of a `CR`. Section 3.1.4. |

If an out-of-range `qf`, `constant` or `operands_mult` field reaches MULT, MULT uses
a legal value in its place and sets a `cause` bit (sections 3.1.3, 3.1.5 and
3.3).

#### 3.1.1 Opcode Encoding

`NOP` is `0` in both opcodes. The other operations keep the order of
`instruction_spec.py`. The ARCH load mnemonics (`LDR_*`) are the emulator's
`LD.*` ([Multiply Stage ARCH 5](ARCH-stage-mult.md#5-disagreements-with-the-emulator)).

> **Note:** the generated package `ipu_instr_pkg` (`mult_inst_opcode_t`,
> `load_inst_opcode_t`) does not match this table yet: it derives the opcodes
> from the position in `instruction_spec.py`, where `NOP` is `3` in both slots.
> Moving `NOP` to the first entry of the LOAD and MULT slots there gives this
> encoding.

##### `op_mult`

| `op_mult` | Operation |
|-----------|-----------|
| `0` | `NOP` |
| `1` | `MULT.RC.VV` |
| `2` | `MULT.RC.VE` |
| `3` | `MULT.RC.VS` |
| `4` | `MULT.VE` |
| `5` | `MULT.EE` |
| `6`-`7` | Reserved: MULT treats it as `NOP` and sets `OP_RESERVED` (section 3.3). |

##### `op_load`

| `op_load` | Operation |
|-----------|-----------|
| `0` | `NOP` |
| `1` | `LDR_MULT_REG` (`LD.MULT`) |
| `2` | `LDR_CYCLIC_MULT_REG` (`LD.MULT.CYCLIC`) |
| `3` | `LDR_MULT_MASK_REG` (`LD.MASK`) |

#### 3.1.2 `load_data`

One XMEM row ([IPU ARCH 7.2](ARCH-ipu-top.md#72-row-layout)): 128 NX8
elements and the vector metadata.

| Bits | Field | Description |
|------|-------|-------------|
| `[1023:0]` | Elements | 128 x 8 bits. Element `i` is at `[8i+7:8i]`. |
| `[1031:1024]` | `scale` | Metadata bits `[7:0]`. Scale shared by the whole vector, `e8m0`. |
| `[1032]` | `dynamic_exponent` | Metadata bit `[8]`. `e1` (`0`) or `e2` (`1`): the exponent width chosen in dynamic quantization. `0` in static quantization. |

Metadata bits `[15:9]` of the row are not used, so MULT gets only 9 metadata
bits.

#### 3.1.3 `qf`

The `qf` operand names a 16-bit half of a `CR`: `CRn.L` (bits `[15:0]`) or
`CRn.H` (bits `[31:16]`)
([IPU ARCH 8.1](ARCH-ipu-top.md#81-quantization-format-qf)). MULT uses only 9
of the 16 bits, so CTRL sends only those on the 9-bit `qf` port:

| `qf` port | From the `CR` half | Field | Ignored bits of the `CR` half |
|-----------|--------------------|-------|-------------------------------|
| `[8]` | `[12]` | `dynamic` | `[15:13]` |
| `[7]` | `[8]` | `sign` | `[11:9]` |
| `[6:4]` | `[6:4]` | `exp_format` | `[7]` |
| `[3:0]` | `[3:0]` | `num_bits` | None |

A load into `R0`, `R1` or an `R_CYCLIC` slot writes the `qf` of the row
together with the row. MULT checks and clamps `qf` at load time, in stage 1:

| Bits | Field | Description | MULT handling |
|------|-------|-------------|---------------|
| `[8]` | `dynamic` | `0` = static, `1` = dynamic. | Used as is. |
| `[7]` | `sign` | `0` = unsigned, `1` = signed. | Used as is. |
| `[6:4]` | `exp_format` | Exponent width `fe` of a static format: `1`-`7` = `e1`-`e7`. `fe + sign` is at most `num_bits`. | With `dynamic = 0`, `3'b000` is treated as `1` (`e1`) and sets a `cause` bit. With `dynamic = 1`, `exp_format` is not used and sets no `cause` bit. |
| `[3:0]` | `num_bits` | Total element width `W`: `1`-`8`. | A value above `8` is treated as `8`, and `0` is treated as `1`. Both set a `cause` bit. |

**Exponent width `fe`:**

| `dynamic` | `fe` |
|-----------|------|
| `0` | The `exp_format` value. |
| `1` | `1` if `dynamic_exponent = 0`, `2` if `dynamic_exponent = 1`. |

A dynamic format allows any `sign` and any `num_bits >= 2 + sign`.

**A format that does not fit.** The ARCH requires `fe + sign <= num_bits`, so
that the mantissa width `fm = num_bits - fe - sign` is not negative. For a
dynamic format, where `fe` is `1` or `2` per row, it requires
`2 + sign <= num_bits`. MULT checks it after the clamps of the single fields
(table above). A `qf` that does not fit keeps its `sign` and `exp_format`; MULT
widens the element so that `fm = 0` and sets `FORMAT_TOO_NARROW`:

```text
need     = dynamic ? 2 + sign : exp_format + sign   // at most 8
num_bits = max(num_bits, need)
```

For example, signed `exp_format = 5` with `num_bits = 4` is stored as signed
`e5m0` in 6 bits. A `CR` constant needs no check: its `num_bits` is `8`, and
`fe + sign` is at most `8`.

**Stored `qf`.** `R0`, `R1` and each of the 4 `R_CYCLIC` slots keep a 9-bit
stored `qf` (6 copies), written with the row and already clamped. It has the
layout of the `qf` port:

| Bits | Field | From `qf` | Values |
|------|-------|-----------|--------|
| `[8]` | `dynamic` | `[8]` | `0`, `1` |
| `[7]` | `sign` | `[7]` | `0`, `1` |
| `[6:4]` | `exp_format` | `[6:4]`, `0` → `1` | `1`-`7` |
| `[3:0]` | `num_bits` | `[3:0]`, `0` → `1`, above `8` → `8`, then at least `fe + sign` (`2 + sign` if dynamic) | `1`-`8` |

Stage 2 never sees an out-of-range format.

**Which `qf` an element uses.** Each element converts with the stored `qf` and
the metadata of the row that holds it
([Multiply Stage ARCH 3.1](ARCH-stage-mult.md#31-element-format)):

| Element | Row that supplies the `qf` and the metadata |
|---------|---------------------------------------------|
| `Ra[j]`, `j < 128` | `R0` |
| `Ra[j]`, `j >= 128` | `R1` |
| `R_CYCLIC[j]` | Slot `j / 128` of `R_CYCLIC` |

The two operands of a multiplication can have different `qf` values, so each of
the two converters of a lane gets its own format. An `R_CYCLIC` window of 128
elements covers at most 2 slots, so the `qf` and the metadata of its elements
change at most once, at the slot boundary. Each lane chooses between the first
slot of the window and the next slot. The same select picks the `qf`, the
`scale` and the `dynamic_exponent`.

A `CR` constant does not use a `qf`: it converts with its own fields
([IPU ARCH 8.4](ARCH-ipu-top.md#84-nx-constant)).

#### 3.1.4 `ds`

The `ds` operand names a 16-bit half of a `CR` (`CRn.L` or `CRn.H`)
([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)).

| Bits | Field | Description | MULT handling |
|------|-------|-------------|---------------|
| `[15:12]` | `valid_partitions` | Number of valid groups: `1`-`num_partitions`. The rightmost `num_partitions - valid_partitions` groups are masked. | Active elements of the mask (section 2.1). A value above the number of partitions is treated as the number of partitions and sets `VALID_PARTITIONS_ABOVE_NUM`; `0` masks every lane. |
| `[11:10]` | `mask_type` | The value MULT writes into masked elements. | Selects the pad value (table below). |
| `[9:8]` | `num_partitions` | Number of groups, coded `0`-`3` = `1`, `2`, `4`, `8`. One group is one line of 128 elements, two groups are two lines of 64 elements. | Selects the partition vectors of the mask shift and the group size of the active elements. |
| `[7:0]` | `valid_elements` | Number of valid elements in a group: `0`-`128 / num_partitions`. | Active elements of the mask (section 2.1). A value above the group size is treated as the group size and sets `VALID_ELEMENTS_ABOVE_GROUP`. |

MULT uses all 16 bits of `ds`. `valid_partitions`, `num_partitions` and
`valid_elements` build the mask in stage 1; `mask_type` selects the pad in
stage 2, so only its 2 bits cross the `T+1` register.

| `mask_type` | Pad value |
|-------------|-----------|
| `0` | `0` |
| `1` | `+inf` |
| `2` | `-inf` |
| `3` | `NaN` |

#### 3.1.5 `operands_mult` and `operands_load` Layout

`operands_mult` and `operands_load` hold the operands of the MULT-slot and the
LOAD-slot instructions, resolved by CTRL: MULT gets the value of each `LR` and
`CR` operand, never the register number. A word can hold both instructions, so
each has its own port:

| Port | Width | Layout depends on |
|------|-------|-------------------|
| `operands_mult` | `OPERANDS_MULT_W` = 35 | `op_mult` |
| `operands_load` | `OPERANDS_LOAD_W` = 2 | `op_load` |

Each port is a **union**: each opcode uses the same bits for its own fields.
Bits that an opcode does not use are don't-care. A field that several opcodes
use is at the same position in all of them.

`qf` and `ds` are not in these ports: they have their own ports (sections 3.1.3
and 3.1.4). The XMEM address operands of the loads (`offset`, `base`) are not
sent: CTRL reads XMEM and MULT gets only `load_data`.

##### `operands_load`

| `op_load` | Fields | Used bits |
|-----------|--------|-----------|
| `NOP`, `LDR_MULT_MASK_REG` | None | 0 |
| `LDR_MULT_REG` | `dest` `[0]` | 1 |
| `LDR_CYCLIC_MULT_REG` | `slot` `[1:0]` | 2 |

| Bits | Field | Source | Values |
|------|-------|--------|--------|
| `[0]` | `dest` | Immediate | `0` = `R0`, `1` = `R1`. |
| `[1:0]` | `slot` | `LR` (`index`) | The `R_CYCLIC` slot, `0`-`3`: the `index` value `0`, `128`, `256` or `384` divided by 128. |

**`R_MASK` layout.** `LDR_MULT_MASK_REG` writes all of `R_MASK` from
`load_data[1023:0]`. Byte `i` of the row (`load_data[8i+7:8i]`) holds the 8 mask
bits of lane `i`, one per slot: bit `k` of byte `i` is lane `i` of slot `k`.

```text
for i in 0..127:                    // lane = byte of the row
    for k in 0..7:                  // slot = bit of the byte
        R_MASK.slot[k][i] = load_data[8*i + k]
```

| `load_data` bit | Slot | Lane |
|-----------------|------|------|
| `[0]` (byte 0, bit 0) | `0` | `0` |
| `[1]` (byte 0, bit 1) | `1` | `0` |
| `[7]` (byte 0, bit 7) | `7` | `0` |
| `[8]` (byte 1, bit 0) | `0` | `1` |
| `[8i + k]` | `k` | `i` |

The mask bits of a lane sit in the byte of that lane, as the element of lane
`i` sits in byte `i` of a data row (section 3.1.2).

##### `operands_mult`

| `op_mult` | Fields | Used bits |
|-----------|--------|-----------|
| `NOP` | None | 0 |
| `MULT.RC.VV` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `rc_base` `[10:6]`, `rc_off` `[13:11]`, `ra` `[14]` | 15 |
| `MULT.RC.VE` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `rc_base` `[10:6]`, `rc_off` `[13:11]`, `src_is_cr` `[14]`, `src` `[34:15]` | 35 |
| `MULT.RC.VS` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `rc_base` `[10:6]`, `rc_off` `[13:11]` | 14 |
| `MULT.VE` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `ra` `[14]`, `constant` `[34:15]` | 27 |
| `MULT.EE` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `ra_idx` `[13:6]`, `constant` `[34:15]` | 34 |

`MULT.RC.VE` is the widest opcode, so it sets the width of `operands_mult`.

| Bits | Field | Source | Values |
|------|-------|--------|--------|
| `[2:0]` | `mask_offset` | Immediate | `0`-`7`: the `R_MASK` slot. |
| `[5:3]` | `mask_shift` | `LR` | `0`-`6` = shift `-3`-`+3` (value = code - 3). `7` is reserved: MULT uses `0` (no shift) and sets `MASK_SHIFT_RESERVED`. |
| `[10:6]` | `rc_base` | `LR` (`rc_idx`) | `0`-`31`: the `R_CYCLIC` start index is `16 x rc_base + rc_off`, modulo 512. |
| `[13:11]` | `rc_off` | `LR` (`rc_idx`) | `0`-`6` = offset `-3`-`+3` (value = code - 3). `7` is reserved: MULT uses `0` and sets `RC_OFF_RESERVED`. |
| `[14]` | `ra` | Immediate (`MULT.RC.VV`) or `LR` (`ra_idx` of `MULT.VE`) | `0` = `R0`, `1` = `R1`. |
| `[14]` | `src_is_cr` | Register type of `src` | `0`: `src` is an `Ra` index (an `LR` value). `1`: `src` is a `CR` constant. |
| `[34:15]` | `src` | `LR` or `CR` | `src_is_cr = 0`: only the 8 LSBs are used: `src[7:0]` (`operands_mult[22:15]`) is the `Ra` element index, `0`-`255`, and `[34:23]` are don't-care. The scalar converts with the `qf` and metadata of its row: `R0` for an index below 128, `R1` otherwise. `src_is_cr = 1`: all 20 bits are a `constant` (below). |
| `[13:6]` | `ra_idx` | `LR` | `0`-`255`: the `Ra` element. Bit `[13]` (index bit 7) selects `R0` or `R1`. |
| `[34:15]` | `constant` | `CR` | The fields of an NX Constant that MULT uses (below). |

The `R_CYCLIC` start index sent as `rc_base` and `rc_off` covers the starts that
the ARCH allows: a multiple of 16, or a value at most 3 from one
([Multiply Stage ARCH 3.2](ARCH-stage-mult.md#32-operand-addressing)). For
example, `rc_base = 0` with `rc_off = -3` is the start 509. `rc_base` is the
coarse rotation by 16 elements and `rc_off` the fine shift of up to 3.

##### `constant`

A `CR` constant is 32 bits in the NX Constant layout, 24 of them used
([IPU ARCH 8.4](ARCH-ipu-top.md#84-nx-constant)). CTRL sends the 20 bits that
MULT uses:

| Bits of `constant` | Field | From the `CR` | MULT handling |
|--------------------|-------|---------------|---------------|
| `[7:0]` | `value` | `[7:0]` | The NX8 element, `num_bits = 8`, static. |
| `[15:8]` | `scale` | `[15:8]` | The scale `s` of the element. |
| `[18:16]` | `exp_format` | `[18:16]` (bit `[19]` is not sent) | `3'b000` is treated as `1` (`e1`) and sets `EXP_FORMAT_ZERO`. |
| `[19]` | `sign` | `[20]` (bits `[23:21]` are not sent) | `0` = unsigned, `1` = signed. |

MULT converts the constant as one element of a row with
`qf = {dynamic = 0, sign, exp_format, num_bits = 8}`, `scale` and
`dynamic_exponent = 0`, so the scalar uses the same NX8 decode as the vector
elements.

### 3.2 Outputs

| Name | Type and Direction | Description |
|------|--------------------|-------------|
| `mult_res` | `output logic [NUM_ELEMENTS-1:0][MULT_RES_W-1:0]` | The multiply result: 128 elements of 24 bits, to the ACC stage. Each element is bits `[31:8]` of an FP32 value: 1 sign, 8 exponent and the top 15 fraction bits. The 8 fraction LSBs are always `0` (no subnormals, section 4.1), so they are not sent: ACC reads `{mult_res[i], 8'h00}` as FP32. |
| `aaq_bus` | `output logic [AAQ_BUS_W-1:0]` | The `aaq_bus` input, unchanged. |
| `acc_bus` | `output logic [ACC_BUS_W-1:0]` | The `acc_bus` input, unchanged. |
| `cause` | `output logic [CAUSE_MULT_W-1:0]` | Sticky event flags, one bit per event (section 3.3). `CAUSE_MULT_W = 11`. |

### 3.3 Cause

MULT detects the arithmetic events of its products (`MULT_OVERFLOW`,
`MULT_NAN_RESULT`) and the out-of-range values that reach it: a `qf` of a load
(`LDR_MULT_REG`, `LDR_CYCLIC_MULT_REG`), a `CR` constant, the reserved codes
of `rc_off` and `mask_shift`, and a reserved `op_mult`. An event never halts. MULT uses a legal value in
place of the out-of-range field (sections 3.1.3 and 3.1.5).

`cause` is a **sticky** register in MULT: each cycle, MULT ORs the events of the
instruction into it, and a set bit stays set. Only `rst_n` clears it. `cause` is
wired to the controller that reads it.

| Bit | Event | Set when |
|-----|-------|----------|
| `[0]` | `NUM_BITS_ABOVE_8` | `qf.num_bits` (`qf[3:0]`) is above `8` in a load. MULT stores `8`. |
| `[1]` | `NUM_BITS_ZERO` | `qf.num_bits` (`qf[3:0]`) is `0` in a load. MULT stores `1`. |
| `[2]` | `EXP_FORMAT_ZERO` | `qf.exp_format` bits `[6:4]` are `3'b000` in a load with `dynamic = 0`, or `constant.exp_format` is `3'b000`. MULT uses `1` (`e1`). |
| `[3]` | `RC_OFF_RESERVED` | `rc_off` is `3'b111`. MULT uses offset `0`. |
| `[4]` | `MASK_SHIFT_RESERVED` | `mask_shift` is `3'b111`. MULT uses shift `0`. |
| `[5]` | `OP_RESERVED` | `op_mult` is `6` or `7`. MULT runs a `NOP`. |
| `[6]` | `MULT_OVERFLOW` | A product of two finite operands is above the largest FP32 value (`exponent >= 255`) and becomes `+inf` or `-inf`, in a lane whose mask bit is `1`. A product that flushes to `±0` sets no bit. |
| `[7]` | `MULT_NAN_RESULT` | A product is `NaN` and neither operand is `NaN` (`±inf x 0`), in a lane whose mask bit is `1`. |
| `[8]` | `FORMAT_TOO_NARROW` | The `qf` of a load does not fit: `fe + sign > num_bits` (static) or `2 + sign > num_bits` (dynamic). MULT stores `num_bits = fe + sign` or `2 + sign` (section 3.1.3). |
| `[9]` | `VALID_ELEMENTS_ABOVE_GROUP` | `ds.valid_elements` is above `group_size` (`128 >> num_partitions`) in a MULT instruction. MULT uses `group_size` (section 2.1). |
| `[10]` | `VALID_PARTITIONS_ABOVE_NUM` | `ds.valid_partitions` is above the number of partitions (`1 << num_partitions`) in a MULT instruction. MULT uses the number of partitions (section 2.1). |

### 3.4 Parameters

| Name | Value | Description |
|------|-------|-------------|
| `NUM_ELEMENTS` | `128` | Elements in `mult_res` ([IPU ARCH 13](ARCH-ipu-top.md#13-parameters)). |
| `MULT_RES_W` | `24` | Width of a `mult_res` element: FP32 bits `[31:8]` (section 3.2). |
| `OP_MULT_W` | `3` | Width of `op_mult` (section 3.1.1). |
| `OP_LOAD_W` | `2` | Width of `op_load` (section 3.1.1). |
| `OPERANDS_MULT_W` | `35` | Width of `operands_mult` (section 3.1.5). |
| `OPERANDS_LOAD_W` | `2` | Width of `operands_load` (section 3.1.5). |
| `AAQ_BUS_W` | TBD | Width of `aaq_bus`. |
| `ACC_BUS_W` | TBD | Width of `acc_bus`. |
| `LOAD_DATA_W` | `1033` | Width of `load_data`: 128 x 8 element bits and 9 metadata bits (section 3.1.2). |
| `QF_STORED_W` | `9` | Width of the stored `qf` of `R0`, `R1` and each `R_CYCLIC` slot (section 3.1.3). |
| `CAUSE_MULT_W` | `11` | Width of `cause`: bits `[0]`-`[10]` (section 3.3). |

## 4. Datapath and Timing

MULT has two pipeline stages. An instruction that enters at cycle `T` drives
`mult_res`, `aaq_bus`, `acc_bus` and `cause` at `T+2`.

Stage 1 does everything that reads or writes the stage registers (`R0`, `R1`,
`R_CYCLIC`, `R_MASK`): the operand select, the mask build, the operand checks
and the load write. Stage 2 works only on what crosses the `T+1` register: the
multiply and the pad.

> **TBD:** the number of stages may change after synthesis. Stage 2 (decode,
> unpack, multiply, normalize, pad) is the longer path.

The pipeline is drawn in section 2.

### 4.1 Stages

| Stage | Cycle | Work |
|-------|-------|------|
| 1 | `T` → `T+1` | Decode of `op_mult`, `op_load`, `operands_mult` and `operands_load`. The operand checks (section 3.3): each replaces an out-of-range value with a legal one and raises its `cause` bit. Operand select of `a` and `b`. Mask build (section 2.1). Load write: `R0`, `R1`, an `R_CYCLIC` slot (with metadata and stored `qf`) or `R_MASK`, updated at `T+1`. |
| 2 | `T+1` → `T+2` | Per lane: decode of the special codes of `a[i]` and `b[i]`, unpack to FP16 (clamp codes normalized), 8 x 8 mantissa multiply, normalize, product overflow and flush to zero. Pad (section 2.1). The arithmetic events for `cause`. |

**Every read of a stage register is in stage 1.** A load writes its register at
the end of stage 1, so the MULT of the same word reads the value from before the
load, and the MULT of the next word, one cycle later, reads the new value
([IPU ARCH 6.3](ARCH-ipu-top.md#63-register-read-timing)). MULT needs no
forwarding.

**Operand select.** Stage 1 turns every MULT form into a lane-wise
`a[i] x b[i]`, `i = 0..127`:

Operand `a` comes only from `R0`/`R1` (`Ra`) or `R_CYCLIC`, and operand `b`
only from `R_CYCLIC` or the `CR` constant. Each operand mux has two sources, and
multiplication is commutative, so the order does not change the product:

| `op_mult` | `a[i]` | `b[i]` |
|-----------|--------|--------|
| `MULT.RC.VV` | `Ra[128 x ra + i]` | `R_CYCLIC[start + i]` |
| `MULT.RC.VE`, `src_is_cr = 0` | `Ra[src]`, the same for every `i` | `R_CYCLIC[start + i]` |
| `MULT.RC.VE`, `src_is_cr = 1` | `R_CYCLIC[start + i]` | The constant, the same for every `i` |
| `MULT.RC.VS` | `R_CYCLIC[start + i]` | `R_CYCLIC[start + i]` |
| `MULT.VE` | `Ra[128 x ra + i]` | The constant, the same for every `i` |
| `MULT.EE` | `Ra[ra_idx]`, the same for every `i` | The constant, the same for every `i` |

| Operand | Sources | Format at `T+1` |
|---------|---------|-----------------|
| `a` | `R0`/`R1` (vector or one element), `R_CYCLIC` window | One row (`Ra`), or two rows and the first lane of the second row (`R_CYCLIC`) |
| `b` | `R_CYCLIC` window, `CR` constant | Two rows and the first lane of the second row (`R_CYCLIC`), or the fields of the constant |

`start = (16 x rc_base + rc_off) mod 512`. The `R_CYCLIC` window is a
rotation in two steps: a coarse one by `16 x rc_base` (32 positions) and a fine
one by `rc_off` (`-3`-`+3`), not a general 512-to-128 rotator.

**Formats at `T+1`.** `a` and `b` cross the `T+1` register as NX8, with the
format of each source row: one stored `qf` (9 bits) and one metadata word
(9 bits) per row. An `Ra` vector or element uses one row (`R0` or `R1`). An
`R_CYCLIC` window uses at most two rows, with the first lane that belongs to the
second row (7 bits). A constant uses its own fields (section 3.1.5), in the same
18 bits as one row. Each operand has two format slots and a 7-bit boundary:
2 x (2 x 18 + 7) = 86 bits for both. Stage 2 selects the format of each
lane.

**Unpack.** Stage 2 selects the format of each lane and unpacks each operand
to FP16: sign `S`, an 8-bit exponent `e` (the FP32 exponent field) and a 7-bit
mantissa `m` with a hidden 1. `M` is left-aligned in `m`, and its unused LSBs
are `0`:

| NX8 code | `e` | `m` |
|----------|-----|-----|
| Direct (`Exp < Emax`) | `s - Exp` | `M` |
| Clamp (`Exp = Emax`, `M != 0`) | `s - (Emax - 1) - (lz + 1)` | `M` shifted left by `lz + 1`: the first `1` becomes the hidden `1` |
| Zero, `NaN`, `±inf` | Special flags (section 2.2, table below) | - |

`lz` is the number of leading zeros of `M` (`fm` bits). For example, with
`fm = 3`, `0.010 x 2^(s-129)` has `lz = 1` and becomes `1.000 x 2^(s-131)`.
The two unpacks of a lane (7-bit leading-zero count and shift each) run in
parallel before the multiplier, so the multiplier always gets `1.m x 1.m`.

**Multiply.** Each lane multiplies the two FP16 values (section 2):

```text
sign     = Sa ^ Sb
exponent = ea + eb - 127 + n                // biased FP32 exponent; n = 1 if the product is >= 2
mantissa = (1.ma) x (1.mb)                  // 8 x 8 = 16 bits, in [1, 4)
```

The product normalizes with a shift of 0 or 1 (`n`) and has at most 15 fraction
bits: 1 sign + 8 exponent + 15 fraction = 24 bits. `exponent` needs 10 bits
(signed) before the range check. The 24 bits are `mult_res[i]`: bits `[31:8]`
of the FP32 result, whose 8 fraction LSBs are always `0`.

| Case | Result |
|------|--------|
| A `NaN` operand | `NaN` (`24'h7F_C000`) |
| `±inf x 0` | `NaN` (`24'h7F_C000`) |
| `±inf x` nonzero, `±inf x ±inf` | `±inf`, sign `Sa ^ Sb` |
| `0 x` finite | `±0`, sign `Sa ^ Sb` (IEEE: `0 x -2.0 = -0`) |
| Finite, `exponent` in `1`-`254` | Exact: `{sign, exponent[7:0], 15-bit fraction}`, no rounding |
| Finite, `exponent >= 255` | `±inf`: `{sign, 8'hFF, 15'h0}`, never a `NaN` code |
| Finite, `exponent <= 0` (below `2^-126`) | `±0`, sign `Sa ^ Sb`: flush to zero, no subnormal |

### 4.2 Output

`mult_res` is a register of its own in the `T+2` column. Stage 2 feeds it with
the padded products (section 2.1):

```text
if op_mult_q1 is a MULT operation:          // not NOP, not reserved
    mult_res_d[i] = mask_q1[i] ? product[i] : pad_value
else:                                       // NOP or reserved op_mult
    mult_res_d = mult_res_q                 // holds the previous result
mult_res_q <= mult_res_d
```

`op_mult_q1` and `mask_q1` are `op_mult` and the mask after the `T+1`
register.

`aaq_bus` and `acc_bus` pass through two register levels, unchanged.

### 4.3 Cause Timing

All the events of an instruction reach the sticky `cause` register together,
at `T+2`:

| Found in | Bits | Path to the `cause` register |
|----------|------|------------------------------|
| Stage 1 | `NUM_BITS_ABOVE_8`, `NUM_BITS_ZERO`, `EXP_FORMAT_ZERO`, `RC_OFF_RESERVED`, `MASK_SHIFT_RESERVED`, `OP_RESERVED`, `FORMAT_TOO_NARROW`, `VALID_ELEMENTS_ABOVE_GROUP`, `VALID_PARTITIONS_ABOVE_NUM` | The `T+1` register, then `cause` |
| Stage 2 | `MULT_OVERFLOW`, `MULT_NAN_RESULT` | Straight into `cause` |

```text
cause <= cause | {stage 2 events, stage 1 events from T+1}
```

The stage 2 events are checked only in the lanes whose mask bit is `1`: the
product of a masked lane is replaced by the pad value and never reaches
`mult_res`.

### 4.4 Reset

`rst_n` is asynchronous and active low. The control and state registers are
reset; the data registers are not.

| Register | Reset value |
|----------|-------------|
| `R_MASK` | All ones (every lane keeps its product, [Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)) |
| `cause` | `0` |
| `op_mult` at `T+1` | `0` (`NOP`) |
| The 9 stage 1 event bits at `T+1` | `0` |
| The mask and `mask_type` at `T+1` | `0` |
| `R0`, `R1`, `R_CYCLIC`: elements, metadata and stored `qf` | Not reset |
| The operands `a`, `b` and their formats at `T+1` | Not reset |
| `mult_res` | Not reset |
| `aaq_bus` and `acc_bus` at `T+1` and `T+2` | Not reset |

The data registers need no reset: until a load writes `R0`, `R1` or
`R_CYCLIC`, a MULT that reads them computes garbage from garbage, and the
reset `op_mult` makes the first cycles `NOP`s. `mult_res` holds its value in a
`NOP` cycle (section 4.2), so it stays undefined until the first MULT
instruction reaches stage 2, and the ACC stage must not use it before then.

`aaq_bus` and `acc_bus` are not reset: they carry the AAQ and ACC slots, not
MULT state, and MULT only delays them by two register levels.

The stage 1 event bits at `T+1` are reset so that the first clock edge ORs no
garbage into `cause`.

## 5. Disclaimers

- The LOAD slot and the MULT slot each execute once per word, both in the MULT
  stage, in the same cycle.
- Stage order: CTRL → **MULT** → ACC → AaQ
  ([IPU ARCH 6.1](ARCH-ipu-top.md#61-stages)).
- `NOP` changes no state. The registers keep their values, and `mult_res` holds
  the previous result (section 4.2).
- MULT never reads the `CR` and `LR` files. CTRL resolves every operand value
  (`qf`, `ds`, `LR` values, `CR` constants) and sends it on the `qf` and `ds`
  ports and in `operands_mult` and `operands_load` (section 3.1).
- The multiply is exact only if every operand converts to FP32 exactly: the
  scale of a host-written row and of a `CR` constant is chosen as AaQ chooses it
  (`s` = the FP32 exponent field of the value) (section 2).
- MULT does not produce subnormal products: a product below `2^-126` is `±0`
  (flush to zero). An FP32 multiply per the ARCH would give a subnormal there
  (section 4.1).
- `mult_res` sends 24 bits per element, FP32 bits `[31:8]`, not the 32 bits of
  the ARCH: without subnormals the 8 fraction LSBs are always `0`. ACC appends
  `8'h00` (section 3.2).
- The mask is the shifted `R_MASK` slot ANDed with the active elements of `ds`
  (`valid_partitions`, `valid_elements`,
  [IPU ARCH 8.3](ARCH-ipu-top.md#83-active-elements)). The
  [Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking) builds the
  mask from `R_MASK` only (section 2.1).

## 6. Data and Register Model

| Register | Size | Written by | Read by |
|----------|------|------------|---------|
| `R0`, `R1` | 128 elements x 8 bits each, with 9 metadata bits and a 9-bit stored `qf` | `LDR_MULT_REG` | `MULT.RC.VV`, `MULT.RC.VE` (`Ra[src]`), `MULT.VE`, `MULT.EE` |
| `R_CYCLIC` | 512 elements x 8 bits in 4 slots of 128, each slot with 9 metadata bits and a 9-bit stored `qf` | `LDR_CYCLIC_MULT_REG` | `MULT.RC.VV`, `MULT.RC.VE`, `MULT.RC.VS` |
| `R_MASK` | 8 slots x 128 bits | `LDR_MULT_MASK_REG` | Every MULT instruction (section 2.1) |
| `mult_res` | 128 elements x 24 bits (FP32 bits `[31:8]`), `NUM_ELEMENTS` ([IPU ARCH 13](ARCH-ipu-top.md#13-parameters)) | Every MULT instruction | The ACC stage |

- Each `mult_res` element is the top 24 bits of an FP32 value (IEEE-754 single
  precision): `{mult_res[i], 8'h00}` is the FP32 value. It can be a normal
  value, `±0`, `±inf` or `NaN` (`24'h7F_C000`), never a subnormal
  (section 4.1).
- `Ra` is `R0` and `R1` as one array of 256 elements: `Ra[j]` is `R0[j]` for
  `j < 128` and `R1[j - 128]` otherwise.
- An `R_CYCLIC` window is 128 consecutive elements from `start`, modulo 512, so
  it can wrap from element 511 to element 0 and cover two slots.
- Each element converts with the stored `qf` and metadata of the row that holds
  it; a `CR` constant converts with its own fields (section 3.1.3).
- After reset, `R_MASK` is all ones, and `R0`, `R1`, `R_CYCLIC` and `mult_res`
  are undefined until written (section 4.4).

## 7. Multiply ISA

The MULT and LOAD slots are resolved by CTRL and forwarded down the pipeline.
The stage does not read the CR/LR register files itself (see the
[Control Stage spec](ARCH-stage-ctrl.md), section 3.2). The opcode values are in
section 3.1.1.

**Instructions in this section:**

| Instruction | Purpose |
|-------------|---------|
| [`NOP`](#71-nop-no-operation) | Do nothing. |
| [`LDR_MULT_REG`](#72-ldr_mult_reg-load-r0-or-r1) | Load one XMEM row into `R0` or `R1`. |
| [`LDR_CYCLIC_MULT_REG`](#73-ldr_cyclic_mult_reg-load-an-r_cyclic-slot) | Load one XMEM row into one slot of `R_CYCLIC`. |
| [`LDR_MULT_MASK_REG`](#74-ldr_mult_mask_reg-load-r_mask) | Load one XMEM row into `R_MASK`. |
| [`MULT.RC.VV`](#75-multrcvv-r_cyclic-vector-x-ra-vector) | `R_CYCLIC` vector x `R0` or `R1`. |
| [`MULT.RC.VE`](#76-multrcve-r_cyclic-vector-x-scalar) | `R_CYCLIC` vector x a scalar from `Ra` or a `CR`. |
| [`MULT.RC.VS`](#77-multrcvs-r_cyclic-vector-square) | `R_CYCLIC` vector x itself. |
| [`MULT.VE`](#78-multve-ra-vector-x-cr-scalar) | `Ra` vector x a `CR` scalar. |
| [`MULT.EE`](#79-multee-ra-element-x-cr-scalar-broadcast) | One `Ra` element x a `CR` scalar, broadcast to all 128 elements. |

In every `MULT` Operation below, `x` converts each NX8 operand to FP32 and
multiplies the two FP32 values. An `Ra` or `R_CYCLIC` element converts with the
`qf` and the metadata of its row ([Multiply Stage ARCH 3.1](ARCH-stage-mult.md#31-element-format)). A `CR` constant converts with
its own fields ([IPU ARCH 8.4](ARCH-ipu-top.md#84-nx-constant)). `apply_mask` is [Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking).

Sections 7.1-7.9 are the ARCH text
([Multiply Stage ARCH 4](ARCH-stage-mult.md#4-multiply-isa)). Each one ends with
a **Hardware Mapping** subsection: how the instruction maps to the decisions of
this MAS (opcode, `operands` bits, pipeline stage, `cause` bits). In the ARCH
text, `x` is the lane multiply of section 4.1 and `apply_mask` is section 2.1.

---

### 7.1 `NOP`: No Operation

No operation for the MULT slot.

#### Syntax

```text
NOP
```

#### Operands

None.

#### Example

```text
NOP;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_mult` | `0` (section 3.1.1). A reserved `op_mult` (`6`-`7`) also runs as `NOP` and sets `OP_RESERVED`. |
| `op_load` | The LOAD-slot `NOP` is `op_load = 0`: no register is written. |
| `operands_mult`, `operands_load` | Don't-care. |
| Stages | No work. `mult_res_d = mult_res_q`: `mult_res` holds the previous result (section 4.2). |
| `cause` | None (except `OP_RESERVED` for a reserved `op_mult`). |

---

### 7.2 `LDR_MULT_REG`: Load R0 or R1

Loads one XMEM row into `R0` or `R1`, with its vector metadata. Also writes the
`qf` of the row.

#### Syntax

```text
LDR_MULT_REG dest, offset, base, qf
```

#### Operands

| Name | Type | Details |
|------|------|---------|
| `dest` | [`Imm`](../reference/isa/operand-types.md#multstagereg) | `R0` or `R1`. The register that is written. |
| `offset` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Row offset in XMEM. |
| `base` | [`CrIdx`](../reference/isa/operand-types.md#cridx) | `CR0`-`CR15`. Holds the table ID (`0`-`15`) of the table that is read ([IPU ARCH 9](ARCH-ipu-top.md#9-memory-model)). |
| `qf` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies the NX8 format of the loaded row ([IPU ARCH 8.1](ARCH-ipu-top.md#81-quantization-format-qf)). |

#### Operation

```text
dest    = XMEM[{base, offset}]   // 128 elements + metadata (IPU ARCH 7.2)
dest.qf = qf                     // IPU ARCH 8.1
```

#### Example

```text
LDR_MULT_REG R0, LR0, CR0, CR14.L;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_load` | `1` (section 3.1.1). |
| `operands_load` | `dest` `[0]`: `0` = `R0`, `1` = `R1` (section 3.1.5). `offset` and `base` are not sent: CTRL reads XMEM. |
| Other inputs | `load_data` (section 3.1.2), `qf` (section 3.1.3). |
| Stages | Stage 1: the `qf` check and clamp, then the write of the elements, the metadata (`scale`, `dynamic_exponent`) and the 9-bit stored `qf` into `R0` or `R1`, at `T+1`. The MULT of the same word reads the old value; the next word reads the new one (section 4.1). |
| `cause` | `NUM_BITS_ABOVE_8`, `NUM_BITS_ZERO`, `EXP_FORMAT_ZERO`, `FORMAT_TOO_NARROW` (section 3.3). |

---

### 7.3 `LDR_CYCLIC_MULT_REG`: Load an R_CYCLIC Slot

Loads one XMEM row into one 128-element slot of `R_CYCLIC`, with its vector
metadata. Also writes the `qf` of the row. The other slots keep their values.

#### Syntax

```text
LDR_CYCLIC_MULT_REG offset, base, index, qf
```

#### Operands

| Name | Type | Details |
|------|------|---------|
| `offset` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Row offset in XMEM. |
| `base` | [`CrIdx`](../reference/isa/operand-types.md#cridx) | `CR0`-`CR15`. Holds the table ID (`0`-`15`) of the table that is read ([IPU ARCH 9](ARCH-ipu-top.md#9-memory-model)). |
| `index` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15` whose value is `0`, `128`, `256` or `384`. The first element of the written slot. |
| `qf` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies the NX8 format of the loaded row ([IPU ARCH 8.1](ARCH-ipu-top.md#81-quantization-format-qf)). |

#### Operation

```text
R_CYCLIC[index .. index + 127]    = XMEM[{base, offset}]   // 128 elements + metadata (IPU ARCH 7.2)
R_CYCLIC[index .. index + 127].qf = qf                     // one qf for the slot (IPU ARCH 8.1)
```

#### Example

```text
LDR_CYCLIC_MULT_REG LR0, CR0, LR1, CR14.L;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_load` | `2` (section 3.1.1). |
| `operands_load` | `slot` `[1:0]`: the `index` value divided by 128, `0`-`3` (section 3.1.5). `offset` and `base` are not sent. |
| Other inputs | `load_data` (section 3.1.2), `qf` (section 3.1.3). |
| Stages | Stage 1: the `qf` check and clamp, then the write of the 128 elements, the metadata and the stored `qf` of slot `slot` of `R_CYCLIC`, at `T+1`. The other 3 slots keep their values. |
| `cause` | `NUM_BITS_ABOVE_8`, `NUM_BITS_ZERO`, `EXP_FORMAT_ZERO`, `FORMAT_TOO_NARROW` (section 3.3). |

---

### 7.4 `LDR_MULT_MASK_REG`: Load R_MASK

Loads one XMEM row into `R_MASK` (8 slots of 128 bits, [Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)).

#### Syntax

```text
LDR_MULT_MASK_REG offset, base
```

#### Operands

| Name | Type | Details |
|------|------|---------|
| `offset` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Row offset in XMEM. |
| `base` | [`CrIdx`](../reference/isa/operand-types.md#cridx) | `CR0`-`CR15`. Holds the table ID (`0`-`15`) of the table that is read ([IPU ARCH 9](ARCH-ipu-top.md#9-memory-model)). |

#### Operation

```text
R_MASK = XMEM[{base, offset}]    // 128 B = 8 x 128 bits
```

#### Example

```text
LDR_MULT_MASK_REG LR0, CR0;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_load` | `3` (section 3.1.1). |
| `operands_load` | None. `offset` and `base` are not sent. |
| Other inputs | `load_data[1023:0]`. The metadata bits and `qf` are not used. |
| Stages | Stage 1: `R_MASK.slot[k][i] = load_data[8i + k]` for `k = 0..7`, `i = 0..127` (byte `i` holds the 8 mask bits of lane `i`), at `T+1` (section 3.1.5). |
| `cause` | None. |

---

### 7.5 `MULT.RC.VV`: R_CYCLIC Vector x Ra Vector

Multiplies a 128-element window of `R_CYCLIC` by `R0` or `R1`, element by
element.

#### Syntax

```text
MULT.RC.VV rc_idx, ra, mask_offset, mask_shift, ds
```

#### Operands

The Type column links to the [operand type reference](../reference/isa/operand-types.md).

| Name | Type | Details |
|------|------|---------|
| `rc_idx` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Start element of the `R_CYCLIC` window ([Multiply Stage ARCH 3.2](ARCH-stage-mult.md#32-operand-addressing)). |
| `ra` | [`Imm`](../reference/isa/operand-types.md#multstagereg) | `R0` or `R1`. |
| `mask_offset` | [`Imm`](../reference/isa/operand-types.md#multmaskoffsetimmediate) | `0`-`7`. `R_MASK` slot ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `mask_shift` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Mask shift, `-3`-`+3` ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `valid_partitions`, `num_partitions`, `valid_elements` and `mask_type` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)). |

#### Operation

```text
for i in 0..127:
    MULT_RES[i] = R_CYCLIC[rc_idx + i] x ra[i]
apply_mask(mask_offset, mask_shift, ds)
```

#### Example

```text
MULT.RC.VV LR0, R0, 0, LR2, CR15.L;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_mult` | `1` (section 3.1.1). |
| `operands_mult` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `rc_base` `[10:6]`, `rc_off` `[13:11]`, `ra` `[14]` (section 3.1.5). `ds` on its own port: all 16 bits. |
| Stage 1 | `a[i] = Ra[128 x ra + i]`. `b[i] = R_CYCLIC[start + i]`, `start = (16 x rc_base + rc_off) mod 512`. `a` takes the format of `R0` or `R1`, `b` the formats of at most 2 `R_CYCLIC` slots. Mask build (section 2.1). |
| Stage 2 | 128 lane multiplies, pad (sections 2.1 and 4.1). |
| `cause` | `RC_OFF_RESERVED`, `MASK_SHIFT_RESERVED`, `VALID_ELEMENTS_ABOVE_GROUP`, `VALID_PARTITIONS_ABOVE_NUM`, `MULT_OVERFLOW`, `MULT_NAN_RESULT` (section 3.3). |

---

### 7.6 `MULT.RC.VE`: R_CYCLIC Vector x Scalar

Multiplies a 128-element window of `R_CYCLIC` by one scalar. The scalar is an
element of `Ra` or a `CR` constant.

#### Syntax

```text
MULT.RC.VE rc_idx, src, mask_offset, mask_shift, ds
```

#### Operands

The Type column links to the [operand type reference](../reference/isa/operand-types.md).

| Name | Type | Details |
|------|------|---------|
| `rc_idx` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Start element of the `R_CYCLIC` window ([Multiply Stage ARCH 3.2](ARCH-stage-mult.md#32-operand-addressing)). |
| `src` | [`LcrIdx`](../reference/isa/operand-types.md#lcridx) | `LR0`-`LR15` or `CR0`-`CR15`. An `LR`'s value selects the scalar `Ra[src]`. A `CR` supplies the scalar, a constant ([IPU ARCH 8.4](ARCH-ipu-top.md#84-nx-constant)). |
| `mask_offset` | [`Imm`](../reference/isa/operand-types.md#multmaskoffsetimmediate) | `0`-`7`. `R_MASK` slot ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `mask_shift` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Mask shift, `-3`-`+3` ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `valid_partitions`, `num_partitions`, `valid_elements` and `mask_type` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)). |

#### Operation

```text
scalar = (src is an LR) ? Ra[src] : constant(src)          // IPU ARCH 8.4
for i in 0..127:
    MULT_RES[i] = R_CYCLIC[rc_idx + i] x scalar
apply_mask(mask_offset, mask_shift, ds)
```

#### Example

```text
MULT.RC.VE LR0, LR3, 0, LR2, CR15.L;;      // scalar = Ra[LR3]
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_mult` | `2` (section 3.1.1). |
| `operands_mult` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `rc_base` `[10:6]`, `rc_off` `[13:11]`, `src_is_cr` `[14]`, `src` `[34:15]` (section 3.1.5). `ds` on its own port: all 16 bits. |
| Stage 1 | `src_is_cr = 0`: `a[i] = Ra[src[7:0]]` for every lane, with the format of `R0` or `R1`, and `b[i] = R_CYCLIC[start + i]`. `src_is_cr = 1`: `a[i] = R_CYCLIC[start + i]`, and `b[i]` is the constant for every lane, with its own fields. Mask build (section 2.1). |
| Stage 2 | 128 lane multiplies, pad (sections 2.1 and 4.1). |
| `cause` | `RC_OFF_RESERVED`, `MASK_SHIFT_RESERVED`, `EXP_FORMAT_ZERO` (constant), `VALID_ELEMENTS_ABOVE_GROUP`, `VALID_PARTITIONS_ABOVE_NUM`, `MULT_OVERFLOW`, `MULT_NAN_RESULT` (section 3.3). |

---

### 7.7 `MULT.RC.VS`: R_CYCLIC Vector Square

Multiplies a 128-element window of `R_CYCLIC` by itself, element by element.

#### Syntax

```text
MULT.RC.VS rc_idx, mask_offset, mask_shift, ds
```

#### Operands

The Type column links to the [operand type reference](../reference/isa/operand-types.md).

| Name | Type | Details |
|------|------|---------|
| `rc_idx` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Start element of the `R_CYCLIC` window ([Multiply Stage ARCH 3.2](ARCH-stage-mult.md#32-operand-addressing)). |
| `mask_offset` | [`Imm`](../reference/isa/operand-types.md#multmaskoffsetimmediate) | `0`-`7`. `R_MASK` slot ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `mask_shift` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Mask shift, `-3`-`+3` ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `valid_partitions`, `num_partitions`, `valid_elements` and `mask_type` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)). |

#### Operation

```text
for i in 0..127:
    element     = R_CYCLIC[rc_idx + i]
    MULT_RES[i] = element x element
apply_mask(mask_offset, mask_shift, ds)
```

#### Example

```text
MULT.RC.VS LR0, 0, LR2, CR15.L;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_mult` | `3` (section 3.1.1). |
| `operands_mult` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `rc_base` `[10:6]`, `rc_off` `[13:11]` (section 3.1.5). `ds` on its own port: all 16 bits. |
| Stage 1 | `a[i] = b[i] = R_CYCLIC[start + i]`, with the same format. Mask build (section 2.1). |
| Stage 2 | 128 lane multiplies (each lane squares its element), pad (sections 2.1 and 4.1). |
| `cause` | `RC_OFF_RESERVED`, `MASK_SHIFT_RESERVED`, `VALID_ELEMENTS_ABOVE_GROUP`, `VALID_PARTITIONS_ABOVE_NUM`, `MULT_OVERFLOW`, `MULT_NAN_RESULT` (section 3.3). |

---

### 7.8 `MULT.VE`: Ra Vector x CR Scalar

Multiplies `R0` or `R1` by a `CR` constant.

#### Syntax

```text
MULT.VE ra_idx, cr_idx, mask_offset, mask_shift, ds
```

#### Operands

The Type column links to the [operand type reference](../reference/isa/operand-types.md).

| Name | Type | Details |
|------|------|---------|
| `ra_idx` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15` whose value is `0` (`R0`) or `128` (`R1`) ([Multiply Stage ARCH 3.2](ARCH-stage-mult.md#32-operand-addressing)). |
| `cr_idx` | [`CrIdx`](../reference/isa/operand-types.md#cridx) | `CR0`-`CR15`. Supplies the scalar, a constant ([IPU ARCH 8.4](ARCH-ipu-top.md#84-nx-constant)). |
| `mask_offset` | [`Imm`](../reference/isa/operand-types.md#multmaskoffsetimmediate) | `0`-`7`. `R_MASK` slot ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `mask_shift` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Mask shift, `-3`-`+3` ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `valid_partitions`, `num_partitions`, `valid_elements` and `mask_type` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)). |

#### Operation

```text
for i in 0..127:
    MULT_RES[i] = Ra[ra_idx + i] x constant(cr_idx)          // IPU ARCH 8.4
apply_mask(mask_offset, mask_shift, ds)
```

#### Example

```text
MULT.VE LR0, CR3, 0, LR2, CR15.L;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_mult` | `4` (section 3.1.1). |
| `operands_mult` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `ra` `[14]`, `constant` `[34:15]` (section 3.1.5). `ra_idx` is `0` or `128`, so CTRL sends 1 bit. `ds` on its own port: all 16 bits. |
| Stage 1 | `a[i] = Ra[128 x ra + i]` with the format of `R0` or `R1`. `b[i]` is the constant for every lane. Mask build (section 2.1). |
| Stage 2 | 128 lane multiplies, pad (sections 2.1 and 4.1). |
| `cause` | `MASK_SHIFT_RESERVED`, `EXP_FORMAT_ZERO` (constant), `VALID_ELEMENTS_ABOVE_GROUP`, `VALID_PARTITIONS_ABOVE_NUM`, `MULT_OVERFLOW`, `MULT_NAN_RESULT` (section 3.3). |

---

### 7.9 `MULT.EE`: Ra Element x CR Scalar, Broadcast

Multiplies one element of `Ra` by a `CR` constant and writes the
product to all 128 elements.

#### Syntax

```text
MULT.EE ra_idx, cr_idx, mask_offset, mask_shift, ds
```

#### Operands

The Type column links to the [operand type reference](../reference/isa/operand-types.md).

| Name | Type | Details |
|------|------|---------|
| `ra_idx` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. The `Ra` element, `Ra[ra_idx]` ([Multiply Stage ARCH 3.2](ARCH-stage-mult.md#32-operand-addressing)). |
| `cr_idx` | [`CrIdx`](../reference/isa/operand-types.md#cridx) | `CR0`-`CR15`. Supplies the scalar, a constant ([IPU ARCH 8.4](ARCH-ipu-top.md#84-nx-constant)). |
| `mask_offset` | [`Imm`](../reference/isa/operand-types.md#multmaskoffsetimmediate) | `0`-`7`. `R_MASK` slot ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `mask_shift` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. Mask shift, `-3`-`+3` ([Multiply Stage ARCH 3.3](ARCH-stage-mult.md#33-element-masking)). |
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `valid_partitions`, `num_partitions`, `valid_elements` and `mask_type` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)). |

#### Operation

```text
product = Ra[ra_idx] x constant(cr_idx)                    // IPU ARCH 8.4
for i in 0..127:
    MULT_RES[i] = product
apply_mask(mask_offset, mask_shift, ds)
```

#### Example

```text
MULT.EE LR0, CR3, 0, LR2, CR15.L;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op_mult` | `5` (section 3.1.1). |
| `operands_mult` | `mask_offset` `[2:0]`, `mask_shift` `[5:3]`, `ra_idx` `[13:6]`, `constant` `[34:15]` (section 3.1.5). `ds` on its own port: all 16 bits. |
| Stage 1 | `a[i] = Ra[ra_idx]` for every lane, with the format of `R0` (`ra_idx < 128`) or `R1`. `b[i]` is the constant for every lane. Mask build (section 2.1). |
| Stage 2 | 128 lane multiplies of the same pair, pad (sections 2.1 and 4.1). |
| `cause` | `MASK_SHIFT_RESERVED`, `EXP_FORMAT_ZERO` (constant), `VALID_ELEMENTS_ABOVE_GROUP`, `VALID_PARTITIONS_ABOVE_NUM`, `MULT_OVERFLOW`, `MULT_NAN_RESULT` (section 3.3). |
