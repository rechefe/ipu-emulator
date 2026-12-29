# Accumulator Stage

## 1. Purpose

The Accumulator (ACC) stage owns `R_ACC`, a register of 128 FP32 elements, and
combines each cycle's multiply result (`mult_res`, 24-bit elements from the MULT stage, padded to FP32) into
it. It is the third stage of the pipeline: CTRL → MULT → **ACC** → AaQ
([IPU ARCH 6.1](ARCH-ipu-top.md#61-stages)). This MAS implements the
[Accumulator Stage ARCH](ARCH-stage-acc.md).

Depending on `op`, ACC:

- **Accumulates:** sets `R_ACC` to `mult_res`, or adds, subtracts or takes the
  maximum, element by element (`ACC.SET`, `ACC.ADD`, `ACC.SUB`, `ACC.MAX`).
- **Strides:** writes a predetermined pattern of `mult_res` (every second
  column and/or row) into a range of `R_ACC` (`ACC.STRIDE`).
- **Aggregates:** reduces all 128 elements of `mult_res` to
  one value, sum or maximum, in one `R_ACC` element (`AGG.SUM`, `AGG.MAX` and
  their `.FIRST` variants).
- **Reshapes:** copies up to 8 elements of `mult_res` to arbitrary `R_ACC`
  elements (`ACC.RESHAPE`).
- **Bypasses:** sends `mult_res` to `data_out`; `R_ACC` keeps its value
  (`BYPASS`).

ACC has two pipeline stages and produces, at `T+2`:

- `data_out`: `R_ACC`, or `mult_res` in a `BYPASS` cycle, to the AaQ stage.
- `aaq_bus`: the AAQ slot, passed through unchanged.
- `cause`: sticky flags for arithmetic events and out-of-range operands.

## 2. Block Diagram

![ACC pipeline: Stage 1, a register column at T+1, Stage 2, and R_ACC with a register column at T+2](assets/acc-pipeline.svg)

ACC has two pipeline stages (section 4). Each yellow column is one register
level. The `T+2` column holds `R_ACC` (state, read and written by stage 2),
the `data_out` register, the `aaq_bus` register and the sticky `cause`
register. The output mux sits in stage 2: it chooses between `R_ACC_next`
(the write line to `R_ACC`) and `mult_res` after the `T+1` register, so
`data_out` is sampled and `R_ACC` is not on the output path.

## 3. Interfaces

`R_ACC` is **internal** to the ACC stage (owned register, read-modify-write
each cycle), analogous to how CR/LR are internal to CTRL. It is not
directly writable from outside ACC; the only way to set it is via an
ACC-slot instruction.

This section follows the [Accumulator Stage ARCH](ARCH-stage-acc.md).

### 3.0 Black Box Diagram

```
              ┌──────────────────┐
     clk ────>│                  │
   rst_n ────>│                  │
      op ────>│                  │
operands ────>│    ACC Stage     ├──> data_out
mult_res ────>│   (owns R_ACC,   │
 aaq_bus ────>│   128 x 32-bit)  ├──> aaq_bus
              │                  ├──> cause
              └──────────────────┘
```

The widths of each signal are in sections 3.1 and 3.2.

### 3.1 Inputs

| Name | Type and Direction | Description |
|------|--------------------|-------------|
| `clk` | `input logic` | Clock signal. |
| `rst_n` | `input logic` | Asynchronous reset, active low. Asserts asynchronously; the top level deasserts it synchronously to `clk`. See section 4.4. |
| `op` | `input logic [3:0]` | Selects the ACC operation (section 3.1.1). |
| `operands` | `input logic [115:0]` | The operands of the instruction, resolved by CTRL. A union: the layout depends on `op` (section 3.1.2). |
| `mult_res` | `input logic [127:0][23:0]` | The multiply result from the MULT stage: 128 elements of 24 bits, FP32 with a 15-bit mantissa (section 3.1.3). |
| `aaq_bus` | `input logic [AAQ_BUS_W-1:0]` | The AAQ slot and its operands. ACC passes it to the AaQ stage unchanged. **TBD:** `AAQ_BUS_W`. |

ACC does not read the `CR` and `LR` files. CTRL resolves every operand and
sends its value in `operands`
([Control Stage ARCH](ARCH-stage-ctrl.md), section 3.2).

ACC does not detect faults\*. CTRL checks every operand value before dispatch
([Faults](../requirements/faults.md), IPU-FLT-2), and a faulting word reaches
ACC as a `NOP` or not at all. If a reserved `op`, an out-of-range
`horizontal_stride`, `vertical_stride` or `number_idx`, or an `ACC.STRIDE`
that passes the end of `R_ACC` still reaches ACC, ACC uses a legal value or
drops the extra elements, and sets a `cause` bit (section 3.3).

\* The fault list is a proposal ([OQ-1](../requirements/open-questions.md)).
Some checks may move to ACC.

#### 3.1.1 `op` Encoding

| `op` | Operation |
|------|-----------|
| `0` | `NOP` |
| `1` | `ACC.SET` |
| `2` | `ACC.ADD` |
| `3` | `ACC.SUB` |
| `4` | `ACC.MAX` |
| `5` | `ACC.STRIDE` |
| `6` | `AGG.SUM` |
| `7` | `AGG.SUM.FIRST` |
| `8` | `AGG.MAX` |
| `9` | `AGG.MAX.FIRST` |
| `10` | `ACC.RESHAPE` |
| `11` | `BYPASS` |
| `12`-`15` | Reserved: ACC treats it as `NOP` and sets `OP_RESERVED` (section 3.3). |

The order follows the [Accumulator Stage ARCH](ARCH-stage-acc.md), section 4.
`instruction_spec.py` does not have `ACC.SET` or `BYPASS` yet, and its
opcodes do not match this table.

#### 3.1.2 `operands` Layout

`operands` is a **union**: each opcode uses the same bits for its own fields.
Bits that an opcode does not use are don't-care.

| `op` | Fields | Used bits |
|------|--------|-----------|
| `NOP`, `ACC.SET`, `ACC.ADD`, `ACC.SUB`, `ACC.MAX`, `BYPASS` | None | 0 |
| `ACC.STRIDE` | `num_partitions` `[1:0]`, `horizontal_stride` `[3:2]`, `vertical_stride` `[5:4]`, `offset` `[8:6]` | 9 |
| `AGG.SUM`, `AGG.SUM.FIRST`, `AGG.MAX`, `AGG.MAX.FIRST` | `dest_slot` `[6:0]` | 7 |
| `ACC.RESHAPE` | `source` `[55:0]`, `dest` `[111:56]`, `number_idx` `[115:112]` | 116 |

`ACC.RESHAPE` is the widest opcode, so it sets the width of `operands`.

##### `ds`

Only `ACC.STRIDE` uses the `ds` operand
([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)), and only its
`num_partitions` field, `ds[9:8]`. CTRL sends those 2 bits, not the whole
16-bit half of the `CR`:

| `ds` bits | Field | In ACC |
|-----------|-------|--------|
| `[15:12]` | `valid_partitions` | Not sent. |
| `[11:10]` | `mask_type` | Not sent. |
| `[9:8]` | `num_partitions` | `ACC.STRIDE`, `operands[1:0]`: code `0`-`3` = `1`, `2`, `4`, `8` rows. Every code is legal. Rows = `1 << code`, elements per row = `128 >> code`: shifts, no divider. |
| `[7:0]` | `valid_elements` | Not sent. `AGG.*` always reduces all 128 elements (section 4.1). |

##### No operands

`NOP`, `ACC.SET`, `ACC.ADD`, `ACC.SUB`, `ACC.MAX` and `BYPASS` use only `op`.
`operands` is don't-care.

##### `ACC.STRIDE`

| Bits | Field | Source | Values |
|------|-------|--------|--------|
| `[1:0]` | `num_partitions` | `ds[9:8]` of `CRn.L` or `CRn.H` | Rows = `1 << num_partitions`, elements per row = `128 >> num_partitions`. |
| `[3:2]` | `horizontal_stride` | Immediate | `0` = `OFF`, `1` = `ON`, `2` = `ON_INV`. `3` is reserved: ACC treats it as `2` (`ON_INV`) and sets `H_STRIDE_RESERVED`. |
| `[5:4]` | `vertical_stride` | Immediate | `0` = `OFF`, `1` = `ON`, `2` = `ON_INV`. `3` is reserved: ACC treats it as `2` (`ON_INV`) and sets `V_STRIDE_RESERVED`. |
| `[8:6]` | `offset` | Immediate | `0`-`7`: the first written `R_ACC` element is `offset x 16` (`0`, `16`, ..., `112`). |

**Row padding.** A row is at least 16 elements. With `num_partitions = 8`
(rows of 16) and `horizontal_stride` = `ON` or `ON_INV`, each kept row has
only 8 elements. ACC pads each such row to 16: the 8 kept elements, then 8
elements of `0`. This is the only case that needs padding: with
`num_partitions` = 1, 2 or 4, a row after `horizontal_stride` is 64, 32 or
16 elements.

**One row.** With `num_partitions = 1`, `input data` is a single row (row 0),
and `vertical_stride` has no effect: ACC keeps row 0 for `OFF`, `ON` and
`ON_INV`. This is why `N` does not change with `vertical_stride` in the
`num_partitions = 1` column below.

`ACC.STRIDE` writes `N` elements from `offset x 16`, padding included:

| `horizontal_stride` | `vertical_stride` | `N` (`num_partitions` = 2, 4) | `N` (`num_partitions` = 8) | `N` (`num_partitions` = 1) |
|---------------------|-------------------|-----|-----|-----|
| `OFF` | `OFF` | 128 | 128 | 128 |
| `ON` / `ON_INV` | `OFF` | 64 | 128: 8 rows of 8 + 8 padding | 64 |
| `OFF` | `ON` / `ON_INV` | 64 | 64 | 128 |
| `ON` / `ON_INV` | `ON` / `ON_INV` | 32 | 64: 4 rows of 8 + 8 padding | 64 |

For example, `num_partitions = 8` with both strides `ON` and `offset = 0`
writes the even columns of row 0 to `R_ACC[0..7]`, `0` to `R_ACC[8..15]`,
the even columns of row 2 to `R_ACC[16..23]`, `0` to `R_ACC[24..31]`, and so
on up to `R_ACC[63]`.

> **Note:** the ARCH text (section 7.3) describes only the packed case. Its `N`
> table and its example (32 elements for `num_partitions = 8` with both
> strides on) do not include this padding.

If `offset x 16 + N` is above 128, ACC drops the elements past `R_ACC[127]`
and sets `STRIDE_OVERFLOW` (section 3.3). For example, `offset = 7` with
`N = 64` writes `kept[0..15]` to `R_ACC[112..127]` and drops `kept[16..63]`.

##### `AGG.SUM`, `AGG.SUM.FIRST`, `AGG.MAX`, `AGG.MAX.FIRST`

| Bits | Field | Source | Values |
|------|-------|--------|--------|
| `[6:0]` | `dest_slot` | `LR`, value at the end of the cycle | `0`-`127`: the written `R_ACC` element. CTRL sends the 7 LSBs of the `LR` value. A value above 127 is CTRL's case\*. |

`AGG.*` takes no `ds`: it always reduces all 128 elements of `mult_res`.

##### `ACC.RESHAPE`

| Bits | Field | Source | Values |
|------|-------|--------|--------|
| `[55:0]` | `source` | `LRD`, value at the end of the cycle | 8 indices into `mult_res`, 7 bits each: `source[k]` is at `[7k+6:7k]`. |
| `[111:56]` | `dest` | `LRD`, value at the end of the cycle | 8 indices into `R_ACC`, 7 bits each: `dest[k]` is at `[56+7k+6:56+7k]`. |
| `[115:112]` | `number_idx` | Immediate or `LR` | `0`-`8`: the number of copied elements. ACC treats `9`-`15` as `8` and sets `NUMBER_IDX_ABOVE_8`. |

`number_idx` is an unsigned integer, not a floating-point value: `4'b1000`
is `8`. Every value from `8` to `15` has bit `[3]` set, so
`n = number_idx[3] ? 8 : number_idx[2:0]`.

The `LRD` holds 8 indices of 1 byte, with index `k` in byte `k`
([IPU ARCH 4.2](ARCH-ipu-top.md#42-lrd)). CTRL sends the 7 LSBs of each byte.
A participating index of 128 or more, or a `number_idx` above 8, is F-5, which
CTRL detects\*.

#### 3.1.3 `mult_res` Element Format

Each `mult_res` element is 24 bits: FP32 with a 15-bit mantissa instead of 23.

| Bits | Field |
|------|-------|
| `[23]` | Sign |
| `[22:15]` | Exponent, 8 bits, the same bias as FP32 (127) |
| `[14:0]` | Mantissa, 15 bits |

**Padding to FP32.** ACC appends 8 zero bits below the mantissa. This is
wiring, no logic:

```text
fp32[i] = {mult_res[i], 8'b0}       // {sign, exp[7:0], mantissa[14:0], 8'b0}
```

Every value is unchanged: the 8 new mantissa bits are `0`. `inf` and `NaN`
stay `inf` and `NaN` (exponent `0xFF`; a non-zero 15-bit mantissa stays
non-zero). From here on, ACC works in FP32: `R_ACC`, `data_out` and every
adder and comparator.

**No subnormals (flush to zero).** ACC has no subnormal values. An input
element with exponent `0` is `0`, whatever its mantissa: ACC clears the
mantissa and keeps the sign. So the only value with exponent `0` inside ACC
is `±0`. The adders flush their results the same way (section 4.1), so
`R_ACC` never holds a subnormal.

### 3.2 Outputs

| Name | Type and Direction | Description |
|------|--------------------|-------------|
| `data_out` | `output logic [127:0][31:0]` | 128 FP32 elements, to the AaQ stage. |
| `aaq_bus` | `output logic [AAQ_BUS_W-1:0]` | The `aaq_bus` input, unchanged. |
| `cause` | `output logic [CAUSE_W-1:0]` | Sticky event flags, one bit per event (section 3.3). |

### 3.3 Cause

ACC detects the arithmetic events of ACC
([Faults](../requirements/faults.md#arithmetic-events)\*) and the
out-of-range operand values that reach it. An event never halts. ACC writes
its result to `R_ACC` as usual, with a legal value in place of an
out-of-range operand.

`cause` is a **sticky** register in ACC: each cycle, ACC ORs the events of the
instruction into it, and a set bit stays set. Only `rst_n` clears it. `cause` is
wired to the controller that reads it.

| Bit | Event | Set when |
|-----|-------|----------|
| `[0]` | `ACC_OVERFLOW` | A result from finite inputs rounds to `inf` or `-inf` (below). |
| `[1]` | `NAN_RESULT` | A result is `NaN` and no input is `NaN` (below). |
| `[2]` | `H_STRIDE_RESERVED` | `ACC.STRIDE` with `horizontal_stride = 3`. ACC uses `2` (`ON_INV`). |
| `[3]` | `V_STRIDE_RESERVED` | `ACC.STRIDE` with `vertical_stride = 3`. ACC uses `2` (`ON_INV`). |
| `[4]` | `NUMBER_IDX_ABOVE_8` | `ACC.RESHAPE` with `number_idx` of `9`-`15`. ACC uses `8`. |
| `[5]` | `OP_RESERVED` | `op` of `12`-`15`. ACC runs a `NOP`. |
| `[6]` | `STRIDE_OVERFLOW` | `ACC.STRIDE` with `offset x 16 + N` above 128, `N` including row padding (section 3.1.2). ACC drops the elements past `R_ACC[127]`. |

**`ACC_OVERFLOW`.** A value is `±inf` when its exponent is `0xFF` and its
mantissa is `0`. ACC compares the inputs with the result:

| Operation | Checked values | `ACC_OVERFLOW` when |
|-----------|----------------|---------------------|
| `ACC.ADD`, `ACC.SUB` | Each of the 128 elements: `R_ACC[i]`, `mult_res[i]` and the result | For some `i`, the result is `±inf` and neither input is `±inf`. |
| `AGG.SUM`, `AGG.SUM.FIRST` | The final result of the tree only, against the 128 tree inputs (and `R_ACC[dest_slot]` for `AGG.SUM`) | The result is `±inf` and no input is `±inf`. |

ACC ORs the 128 element checks of `ACC.ADD` and `ACC.SUB` into the one bit.
An overflow inside the AGG tree is not checked: only the final result is.
`ACC.MAX`, `AGG.MAX`, `ACC.SET`, `ACC.STRIDE` and `ACC.RESHAPE` never set
`ACC_OVERFLOW`.

**`NAN_RESULT`.** ACC sets it when it **creates** a `NaN`, not when it passes
one on. A value is `NaN` when its exponent is `0xFF` and its mantissa is not
`0`. The checked values are the same as for `ACC_OVERFLOW`:

| Operation | `NAN_RESULT` when |
|-----------|-------------------|
| `ACC.ADD`, `ACC.SUB` | For some `i`, the result is `NaN` and neither input is `NaN` (for example `inf + -inf`). |
| `AGG.SUM`, `AGG.SUM.FIRST` | The final result of the tree is `NaN` and no input is `NaN`. |

ACC ORs the 128 element checks into the one bit. A `NaN` that arrives in
`mult_res` or is already in `R_ACC` does not set it. `ACC.MAX`, `AGG.MAX`,
`ACC.SET`, `ACC.STRIDE`, `ACC.RESHAPE` and `BYPASS` never set `NAN_RESULT`.

> **TBD:** `CAUSE_W` and the meaning of each bit.

\* The list of arithmetic events is a proposal.

### 3.4 Parameters

| Name | Value | Description |
|------|-------|-------------|
| `NUM_ELEMENTS` | `128` | Elements in `mult_res`, `R_ACC` and `data_out` ([IPU ARCH 13](ARCH-ipu-top.md#13-parameters)). |
| `AAQ_BUS_W` | TBD | Width of `aaq_bus`. |
| `CAUSE_W` | `7` | Width of `cause`: bits `[0]`-`[6]` (section 3.3). TBD: may grow. |

## 4. Datapath and Timing

ACC has two pipeline stages. An instruction that enters at cycle `T` updates
`R_ACC` and drives `data_out`, `aaq_bus` and `cause` at `T+2`.

Stage 1 works only on the instruction's inputs (`op`, `operands`,
`mult_res`). Stage 2 does everything that reads or writes `R_ACC`.

> **TBD:** the number of stages may change after synthesis.

The pipeline is drawn in section 2.

### 4.1 Stages

| Stage | Cycle | Work |
|-------|-------|------|
| 1 | `T` → `T+1` | Decode of `op` and `operands`. The operand checks (section 3.3): each replaces an out-of-range value with a legal one and raises its `cause` bit. Flush to zero of the `mult_res` inputs (section 3.1.3). AGG: levels 1-5 of the tree (128 → 4 partial results), over all 128 elements. |
| 2 | `T+1` → `T+2` | AGG: levels 6-7 of the tree (4 → 1), and, for `AGG.SUM` and `AGG.MAX`, the combine with `R_ACC[dest_slot]`. `ACC.SET`, `ACC.ADD`, `ACC.SUB` and `ACC.MAX` (128 FP32 units). The element selection of `ACC.STRIDE` and the 8-element copy of `ACC.RESHAPE`. The write to `R_ACC`, and the arithmetic events for `cause`. |

**Every read of `R_ACC` is in stage 2.** ACC starts one instruction per cycle,
so the next instruction reaches stage 2 one cycle after this one writes
`R_ACC`. It reads the updated value, and ACC needs no forwarding. This is why
the AGG tree does not include `R_ACC[dest_slot]`: the running variants add it
in stage 2, after level 7.

**The AGG tree shares the `mult_res` register.** The 4 partial results of
levels 1-5 cross the stage boundary in elements `0`-`3` of the `T+1` `mult_res`
register, in place of `mult_res[0..3]`. This is safe because in an AGG
instruction stage 2 does not use `mult_res`: only the tree result and
`R_ACC[dest_slot]`. Any other instruction carries `mult_res` unchanged.

**`ACC.STRIDE` and `ACC.RESHAPE` select their elements in stage 2.**
`mult_res` reaches stage 2 in any case, for `ACC.SET`/`ADD`/`SUB`/`MAX`.
Selecting from it in stage 2 carries only the instruction's fields across the
stage boundary, not the selected elements. The selection runs in parallel with
the FP32 units, so it does not lengthen stage 2.

**AGG inputs.** The tree always reduces all 128 elements of `mult_res`, with
no masking: `valid_elements` is not used (section 3.1.2).

**FP32 adder.** Every FP32 add in ACC (`ACC.ADD`, `ACC.SUB`, the AGG.SUM tree
and the running `AGG.SUM` add) is IEEE-754 single precision, combinational,
except that subnormals are flushed to zero:

| Topic | Requirement |
|-------|-------------|
| Rounding | Round to nearest, ties to even. Alignment keeps guard, round and sticky bits. |
| Subnormals | None: flush to zero. An input with exponent `0` is `±0`, whatever its mantissa. A result that would be subnormal is written as `±0` (sign kept, exponent and mantissa `0`). |
| `NaN` input | The result is `NaN` (`0x7FC00000`). |
| `inf + (-inf)` | `NaN` (`0x7FC00000`). |
| `±inf + f`, `inf + inf` of the same sign | That infinity. |
| Overflow | `±inf`: `{sign, 8'hFF, 23'h0}`, never a `NaN` code. |
| `x - x` | `+0`. `-0 + -0` is `-0`. |

`ACC.SUB` uses the same adder with the sign of `mult_res[i]` flipped. The
special cases follow section 7.2.

The adder has no flag outputs. ACC detects `ACC_OVERFLOW` and `NAN_RESULT`
outside it, from the adder's inputs and result (section 3.3): one check per
adder of `ACC.ADD`/`ACC.SUB`, and one on the final result of the AGG.SUM tree.
The external check depends on the adder giving `±inf` on overflow.

`ACC.MAX` and `AGG.MAX` use an FP32 comparator, not the adder: a `NaN` input
gives `NaN`, `inf` wins and `-inf` loses (section 7.2).

### 4.2 Output

`data_out` is a register of its own in the `T+2` column. A 2:1 mux in stage 2
feeds it:

```text
data_out <= bypass_q1 ? mult_res_q1 : R_ACC_next
```

- `R_ACC_next` is the write line to `R_ACC`: the value `R_ACC` takes at the
  end of stage 2. In a `NOP` or a `BYPASS` cycle `R_ACC` keeps its value, so
  `R_ACC_next` is the current `R_ACC`.
- `mult_res_q1` and `bypass_q1` (`op == BYPASS`) are `mult_res` and the
  `BYPASS` bit after the `T+1` register.

`data_out` is sampled: it comes from a register, not from logic after `R_ACC`.
`R_ACC` is not on the output path; it is state that stage 2 reads and writes.
`data_out` and `R_ACC` hold the same value at `T+2`, except in a `BYPASS`
cycle.

`aaq_bus` passes through two register levels, unchanged.

### 4.3 Cause Timing

All the events of an instruction reach the sticky `cause` register together,
at `T+2`:

| Found in | Bits | Path to the `cause` register |
|----------|------|------------------------------|
| Stage 1 | `H_STRIDE_RESERVED`, `V_STRIDE_RESERVED`, `NUMBER_IDX_ABOVE_8`, `OP_RESERVED`, `STRIDE_OVERFLOW` | The `T+1` register, then `cause` |
| Stage 2 | `ACC_OVERFLOW`, `NAN_RESULT` | Straight into `cause` |

```text
cause <= cause | {stage 2 events, stage 1 events from T+1}
```

### 4.4 Reset

`rst_n` is asynchronous and active low.

| Register | Reset value |
|----------|-------------|
| `R_ACC` | `0` (all 128 elements) |
| `cause` | `0` |
| The `op` and `op == BYPASS` bits at `T+1` | `NOP`, not `BYPASS` |
| `data_out` | Not reset |
| The data registers: `mult_res` at `T+1` (which carries the AGG tree partial results in an AGG instruction, section 4.1) and the stage 1 data | Not reset |

The data registers need no reset: their values are not used until an
instruction reaches them, and the reset `op` bits make the first cycles
`NOP`s.

`data_out` needs no reset either. In a `NOP` cycle its mux selects
`R_ACC_next`, which is the reset `R_ACC` (`0`), so `data_out` is `0` from the
first clock edge after reset. Before that edge its value is undefined, and
the AaQ stage must not use it.

## 5. Disclaimers

- The ACC slot executes once per word.
- Stage order: CTRL → MULT → **ACC** → AaQ
  ([IPU ARCH 6.1](ARCH-ipu-top.md#61-stages)).
- `NOP` changes no state. `R_ACC` keeps its value, and `data_out` is the
  `R_ACC` value from before the `NOP`.
- ACC never reads the `CR` and `LR` files. CTRL resolves every operand value
  (`num_partitions` from `ds`, `LR` values, `LRD` indices) and sends it in
  `operands` (section 3.1).

## 6. Data and Register Model

- `R_ACC` is **128 elements x 32 bits** (`NUM_ELEMENTS`,
  [IPU ARCH 13](ARCH-ipu-top.md#13-parameters)).
- `mult_res` is 128 elements of 24 bits: FP32 with a 15-bit mantissa. ACC pads
  each element to FP32 with 8 zero mantissa bits (section 3.1.3).
- Each element of `R_ACC` and `data_out` is an FP32 value (IEEE-754 single
  precision, without subnormals). It can be `inf` or `-inf`. A value with
  exponent `0` is always `±0` (flush to zero, section 3.1.3).
- **Initialization:**
  - `ACC.SET` sets every `R_ACC` element to `mult_res`. It starts a new
    element-wise accumulation.
  - `ACC.ADD`, `ACC.SUB` and `ACC.MAX` combine `mult_res` with the `R_ACC`
    value from before this word.
  - `AGG.SUM` and `AGG.MAX` each have a `.FIRST` variant. The running variant
    uses the current `R_ACC[dest_slot]`. The `.FIRST` variant does not: its
    result depends on `mult_res` only.
- `AGG.SUM` and `AGG.MAX` reduce **all 128 elements of `mult_res`**, not of
  `R_ACC`, to one value. ACC writes it to `R_ACC[dest_slot]`. There is no
  `valid_elements` masking.
- **Historical note** (from the old MAS): cross-element aggregation (`AGG.*`)
  was moved into the ACC slot specifically to remove a RAW hazard that existed
  when it lived in a separate AAQ-writable scalar register file consumed by
  MULT/ACC.
- `ACC.RESHAPE` copies `mult_res[source[k]]` to `R_ACC[dest[k]]` for
  `k = 0..number_idx-1`. When two `dest[k]` are equal, the higher `k` wins.
  A participating index of 128 or more, or a `number_idx` above 8, is F-5,
  which CTRL detects\*. ACC treats a `number_idx` of `9`-`15` as `8` and sets
  `NUMBER_IDX_ABOVE_8` (section 3.3).
- `BYPASS` sends `mult_res` to `data_out`. `R_ACC` keeps its value.

## 7. Accumulator ISA

The ACC slot is resolved by CTRL and forwarded down the pipeline. The stage
does not read the CR/LR register files itself (see the [Control Stage spec](ARCH-stage-ctrl.md),
section 3.2).

The opcode enum (`acc_inst_opcode_t`, package `ipu_instr_pkg`) is generated
from [`instruction_spec.py`](../../../src/ipu-isa/src/ipu_isa/instruction_spec.py)
by [`sv_package.py`](../../../src/ipu-gen/src/ipu_gen/sv_package.py).

**Instructions in this section:**

| Instruction | Purpose |
|-------------|---------|
| [`NOP`](#71-nop-no-operation) | Do nothing. |
| [`ACC.SET`, `ACC.ADD`, `ACC.SUB`, `ACC.MAX`](#72-accset-accadd-accsub-accmax-element-wise-accumulate) | Set `R_ACC` to `input data`, or combine them, element by element. |
| [`ACC.STRIDE`](#73-accstride-accumulator-stride) | Reshape `input data` into a range of `R_ACC` with a predetermined pattern. |
| [`AGG.SUM`, `AGG.MAX`](#74-aggsum-aggmax-aggregate) | Reduce `input data` to one `R_ACC` element. |
| [`ACC.RESHAPE`](#75-accreshape-reshape) | Copy chosen `input data` elements to chosen `R_ACC` elements. |
| [`BYPASS`](#76-bypass-bypass) | Send `input data` to `output data`. |

Sections 7.1-7.6 are the ARCH text. Each one ends with a **Hardware Mapping**
subsection: how the instruction maps to the decisions of this MAS (`op` code,
`operands` bits, pipeline stage, `cause` bits and edge cases). In the ARCH
text, `input data` is `mult_res` and `output data` is `data_out` (section 3).

---

### 7.1 `NOP`: No Operation

No operation for the ACC slot. `R_ACC` keeps its value.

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
| `op` | `0` (section 3.1.1). A reserved `op` (`12`-`15`) also runs as `NOP` and sets `OP_RESERVED`. |
| `operands` | Don't-care. |
| Stages | No work. `R_ACC` is not written. |
| `data_out` | `R_ACC`, its value from before the `NOP`, at `T+2` (section 4.2). |
| `cause` | None (except `OP_RESERVED` for a reserved `op`). |

---

### 7.2 `ACC.SET`, `ACC.ADD`, `ACC.SUB`, `ACC.MAX`: Element-wise Accumulate

Sets each element of `R_ACC` to the same element of `input data`, or combines
them. All 128 elements are written.

#### Syntax

```text
ACC.SET
ACC.ADD
ACC.SUB
ACC.MAX
```

#### Operands

None.

#### Operation

For each element `i` in `0..127`:

| Mnemonic | `R_ACC[i]` becomes |
|----------|--------------------|
| `ACC.SET` | `input_data[i]` |
| `ACC.ADD` | `R_ACC[i] + input_data[i]` |
| `ACC.SUB` | `R_ACC[i] - input_data[i]` |
| `ACC.MAX` | `input_data[i]` if `input_data[i] > R_ACC[i]`, else `R_ACC[i]` |

**Special cases.** `param1` is `R_ACC[i]` and `param2` is `input_data[i]`. `x`
is any value that is not NaN. `f` is a finite value. `±inf` is `inf` or `-inf`.

| Mnemonic | Case | Result |
|----------|------|--------|
| `ACC.ADD`, `ACC.SUB`, `ACC.MAX` | `param1` or `param2` is NaN | NaN |
| `ACC.ADD` | One parameter is `inf`, the other is `-inf` | NaN |
| `ACC.SUB` | `param1` and `param2` are the same infinity | NaN |
| `ACC.ADD` | One parameter is `±inf`, the other is `f` or the same infinity | That infinity |
| `ACC.SUB` | `param1` is `±inf`, `param2` is `f` or the opposite infinity | `param1` |
| `ACC.SUB` | `param1` is `f`, `param2` is `±inf` | `-param2` |
| `ACC.MAX` | One parameter is `inf`, the other is `x` | `inf` |
| `ACC.MAX` | One parameter is `-inf`, the other is `x` | `x` |

#### Example

```text
ACC.SET;;            // first partial product of a dot product
ACC.ADD;;            // add the next ones
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op` | `ACC.SET` = `1`, `ACC.ADD` = `2`, `ACC.SUB` = `3`, `ACC.MAX` = `4` (section 3.1.1). |
| `operands` | Don't-care. |
| Stage | All in stage 2 (section 4.1). The read of `R_ACC[i]` and the write are in the same stage, so back-to-back instructions need no forwarding. |
| `ACC.SET` | Writes `mult_res[i]` to every element. No arithmetic. |
| `ACC.ADD` | 128 IEEE-754 FP32 adders, one per element (section 4.1). |
| `ACC.SUB` | The same adders, with the sign bit of `mult_res[i]` flipped. |
| `ACC.MAX` | 128 FP32 comparators, not adders: `NaN` gives `NaN`, `inf` wins, `-inf` loses. |
| `cause` | `ACC.ADD`, `ACC.SUB`: `ACC_OVERFLOW` and `NAN_RESULT`, one check per element, ORed into one bit each (section 3.3). `ACC.SET`, `ACC.MAX`: none. |

---

### 7.3 `ACC.STRIDE`: Accumulator Stride

A reshape with a predetermined pattern. It views `input data` as rows, keeps
every second column and/or every second row, and writes the kept elements, row
by row, into a range of `R_ACC`. The other `R_ACC` elements keep their values.

#### Syntax

```text
ACC.STRIDE ds, horizontal_stride, vertical_stride, offset
```

#### Operands

| Name | Type | Details |
|------|------|---------|
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `num_partitions` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)): the number of rows of `input data`. |
| `horizontal_stride` | [`Imm`](../reference/isa/operand-types.md#horizontalstride) | `off`, `on` or `on_inv`. Column pattern. |
| `vertical_stride` | [`Imm`](../reference/isa/operand-types.md#verticalstride) | `off`, `on` or `on_inv`. Row pattern. |
| `offset` | `Imm` | `0`, `16`, `32`, `48`, `64`, `80`, `96` or `112`. The first written `R_ACC` element. |

**Pattern modes:**

| Mode | Columns kept (`horizontal_stride`) | Rows kept (`vertical_stride`) |
|------|------------------------------------|-------------------------------|
| `off` | all | all |
| `on` | even: `0, 2, 4, ...` | even: `0, 2, 4, ...` |
| `on_inv` | odd: `1, 3, 5, ...` | odd: `1, 3, 5, ...` |

#### Operation

```text
rows = num_partitions
elements_in_row = 128 / num_partitions
view input_data as [rows][elements_in_row]          // row r = input_data[r*elements_in_row ...]
keep the columns selected by horizontal_stride
keep the rows selected by vertical_stride
kept = the kept elements, row by row                  // N elements

R_ACC[offset + k] = kept[k]   for k in 0..N-1
```

The number of written elements is:

| `horizontal_stride` | `vertical_stride` | `N` (`num_partitions` = `2`, `4`, `8`) | `N` (`num_partitions` = `1`) |
|---------------------|-------------------|-----|-----|
| `off` | `off` | 128 | 128 |
| `on` / `on_inv` | `off` | 64 | 64 |
| `off` | `on` / `on_inv` | 64 | 128 |
| `on` / `on_inv` | `on` / `on_inv` | 32 | 64 |

`offset + N` is at most 128.

**Example:** `num_partitions = 8`, `horizontal_stride = on`,
`vertical_stride = on`, `offset = 0`. `input data` is 8 rows of 16. The
even columns of rows 0, 2, 4 and 6 are kept: 32 elements, written to
`R_ACC[0..31]`.

![ACC.STRIDE example: 8 rows of 16, even columns of even rows kept](assets/acc-stride.svg)

> **Note:** When a data structure has fewer than 8 elements, the hardware pads
> it to 16.

#### Example

```text
ACC.STRIDE CR3.L, on, on, 0;;
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op` | `5` (section 3.1.1). |
| `num_partitions` | `operands[1:0]`, from `ds[9:8]`; CTRL sends only these 2 bits. Code `0`-`3`, all legal: rows = `1 << code`, elements per row = `128 >> code`. |
| `horizontal_stride` | `operands[3:2]`: `0` = `OFF`, `1` = `ON`, `2` = `ON_INV`. `3` is treated as `ON_INV` and sets `H_STRIDE_RESERVED`. |
| `vertical_stride` | `operands[5:4]`, the same codes. `3` is treated as `ON_INV` and sets `V_STRIDE_RESERVED`. |
| `offset` | `operands[8:6]`: the code `0`-`7`, which is `offset / 16`. The first written element is `code << 4`. |
| One row | With `num_partitions = 1`, `vertical_stride` is ignored: row 0 is kept for every code (section 3.1.2). |
| Row padding | The note above, in hardware: with `num_partitions = 8` and `horizontal_stride` on, each kept row of 8 is written as 8 elements and 8 `0`s. `N` doubles: 128 instead of 64, or 64 instead of 32. The ARCH `N` table and example describe only the packed case (section 3.1.2). |
| `offset + N > 128` | The ARCH rule "`offset + N` is at most 128" is not trusted. ACC writes the elements up to `R_ACC[127]`, drops the rest and sets `STRIDE_OVERFLOW`. `N` includes the row padding. |
| Stages | Stage 1: the operand checks above. Stage 2: the element selection from `mult_res` and the write (section 4.1). |
| Write | One write enable per `R_ACC` element. The elements outside the written range keep their values. |
| Arithmetic events | None. |

---

### 7.4 `AGG.SUM`, `AGG.MAX`: Aggregate

Reduces the first `valid_elements` elements of `input data` to one value and
writes it into one `R_ACC` element. The other `R_ACC` elements keep their
values.

#### Syntax

```text
AGG.SUM dest_slot, ds
AGG.SUM.FIRST dest_slot, ds
AGG.MAX dest_slot, ds
AGG.MAX.FIRST dest_slot, ds
```

#### Operands

| Name | Type | Details |
|------|------|---------|
| `dest_slot` | [`LrIdx`](../reference/isa/operand-types.md#lridx) | `LR0`-`LR15`. selects the written element. |
| `ds` | [`HalfCrIdx`](../reference/isa/operand-types.md#halfcridx) | `CR0.L`-`CR15.H`. Supplies `valid_elements` ([IPU ARCH 8.2](ARCH-ipu-top.md#82-data-structure-ds)). |

#### Operation

```text
n    = min(valid_elements, 128)
```

| Mnemonic | `R_ACC[dest_slot]` becomes |
|----------|-----------------------|
| `AGG.SUM` | `R_ACC[dest_slot] + sum(input_data[0..n-1])` |
| `AGG.SUM.FIRST` | `sum(input_data[0..n-1])` |
| `AGG.MAX` | `max(R_ACC[dest_slot], input_data[0..n-1])` |
| `AGG.MAX.FIRST` | `max(input_data[0..n-1])` |

**Special cases.** `AGG.SUM` and `AGG.SUM.FIRST` follow the `ACC.ADD` special
cases. `AGG.MAX` and `AGG.MAX.FIRST` follow the `ACC.MAX` special cases
(section 7.2).

#### Example

```text
AGG.SUM.FIRST LR0, CR3.L;;      // R_ACC[LR0 % 128] = sum of the first valid_elements elements
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op` | `AGG.SUM` = `6`, `AGG.SUM.FIRST` = `7`, `AGG.MAX` = `8`, `AGG.MAX.FIRST` = `9` (section 3.1.1). |
| `ds` | Not used. The ARCH operand `ds` (for `valid_elements`) is not sent: AGG always reduces all 128 elements. |
| `dest_slot` | `operands[6:0]`: the 7 LSBs of the `LR` value, `0`-`127`. CTRL drops the upper bits. This matches the ARCH example `R_ACC[LR0 % 128]`. |
| Masking | None. All 128 elements of `mult_res` enter the tree. This differs from the ARCH text above ("the first `valid_elements` elements"). |
| Tree | Stage 1: levels 1-5 (128 → 4). Stage 2: levels 6-7 (4 → 1). SUM uses FP32 adders, MAX uses comparators. The 4 partial results cross to stage 2 in elements `0`-`3` of the `T+1` `mult_res` register (section 4.1). |
| Running variants | `AGG.SUM` and `AGG.MAX` combine the tree result with `R_ACC[dest_slot]` in stage 2, after level 7. The `.FIRST` variants do not read `R_ACC`. |
| `cause` | `AGG.SUM`, `AGG.SUM.FIRST`: `ACC_OVERFLOW` and `NAN_RESULT` on the final result only, against the 128 inputs (and `R_ACC[dest_slot]` for `AGG.SUM`). An overflow inside the tree is not checked. `AGG.MAX`, `AGG.MAX.FIRST`: none. |

---

### 7.5 `ACC.RESHAPE`: Reshape

A reshape with an arbitrary pattern: each element goes from any source index
to any destination index. It copies up to 8 elements of `input data` to
`R_ACC`. Two `LRD` register pairs hold the element indices: one list of 8
source indices and one list of 8 destination indices. The other `R_ACC`
elements keep their values.

#### Syntax

```text
ACC.RESHAPE source, dest, number_idx
```

#### Operands

| Name | Type | Details |
|------|------|---------|
| `source` | `LrdIdx` | `LRD0`, `LRD2`, ..., `LRD14`. 8 byte indices `source[0..7]` into `input data`. |
| `dest` | `LrdIdx` | `LRD0`, `LRD2`, ..., `LRD14`. 8 byte indices `dest[0..7]` into `R_ACC`. |
| `number_idx` | `LrIdx` / `Imm` | An immediate `0`-`7`, or `LR0`-`LR15` whose value is `0`-`8`. Elements `0..number_idx - 1` take part. |

**`number_idx` values.** `number_idx` is the number of copied elements.
Elements `k = 0..number_idx - 1` are copied:

| `number_idx` | Copied `k` | Skipped `k` |
|--------------|------------|-------------|
| `0` | none | `0`-`7` |
| `1` | `0` | `1`-`7` |
| `2` | `0`-`1` | `2`-`7` |
| `3` | `0`-`2` | `3`-`7` |
| `4` | `0`-`3` | `4`-`7` |
| `5` | `0`-`4` | `5`-`7` |
| `6` | `0`-`5` | `6`-`7` |
| `7` | `0`-`6` | `7` |

**`LRD` layout.** `LRDn` is the 64-bit pair `{LR(n+1), LR(n)}`. It holds 8
indices of 1 byte. Index `0` is in byte `0` of `LR(n)`:

| Byte | Register byte | Index |
|------|---------------|-------|
| `7` | `LR(n+1)` byte `3` | `[7]` |
| `6` | `LR(n+1)` byte `2` | `[6]` |
| `5` | `LR(n+1)` byte `1` | `[5]` |
| `4` | `LR(n+1)` byte `0` | `[4]` |
| `3` | `LR(n)` byte `3` | `[3]` |
| `2` | `LR(n)` byte `2` | `[2]` |
| `1` | `LR(n)` byte `1` | `[1]` |
| `0` | `LR(n)` byte `0` | `[0]` |

Every participating `source[k]` and `dest[k]` is `0`-`127`.

#### Operation

```text
for k in 0..number_idx-1:                   // ascending k
    R_ACC[dest[k]] = input_data[source[k]]
```

When two `dest[k]` are equal, the higher `k` wins.

**Example:** `number_idx = 6`, `source = 5, 9, 127, 100, 64, 42, 33, 20`,
`dest = 0, 1, 18, 40, 64, 90, 101, 126`. Elements `k = 0..5` are copied, for
example `R_ACC[0] = input_data[5]` and `R_ACC[18] = input_data[127]`.
Elements `k = 6, 7` are skipped. The figure has one column per `k`.

![ACC.RESHAPE example: number_idx = 6, k = 0..5 copied, k = 6, 7 skipped](assets/acc-reshape.svg)

#### Example

```text
ACC.RESHAPE LRD0, LRD2, 6;;      // copy elements 0-5 of the index lists
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op` | `10` (section 3.1.1). |
| `source` | `operands[55:0]`: 8 indices of 7 bits. `source[k]` = `operands[7k+6:7k]`. |
| `dest` | `operands[111:56]`: 8 indices of 7 bits. `dest[k]` = `operands[56+7k+6:56+7k]`. |
| `number_idx` | `operands[115:112]`, an unsigned integer (`4'b1000` = `8`). CTRL resolves the immediate or the `LR`. `9`-`15` are treated as `8` and set `NUMBER_IDX_ABOVE_8`: `n = number_idx[3] ? 8 : number_idx[2:0]`. |
| Stages | Stage 1: the `number_idx` check. Stage 2: the 8-element copy and the write (section 4.1). |
| Equal `dest[k]` | The higher `k` wins: per `R_ACC` element, a priority mux with `k = 7` highest. |
| Arithmetic events | None: the copy moves raw words. |

**The `LRD` layout in hardware.** ACC does not see the `LRD`. CTRL converts
it: from each byte it sends bits `[6:0]` and drops bit `[7]`.

| In the `LRD` (64 bits) | In `operands` (what ACC receives) |
|------------------------|-----------------------------------|
| `source` `LRD[8k+6:8k]`, byte `k` without bit 7 | `source[k]` = `operands[7k+6:7k]` |
| `dest` `LRD[8k+6:8k]`, byte `k` without bit 7 | `dest[k]` = `operands[56+7k+6:56+7k]` |
| `LRD[8k+7]` | Not sent. A participating index of 128 or more is F-5, which CTRL detects\* (section 3.1). |

---

### 7.6 `BYPASS`: Bypass

Sends `input data` to `output data`. `R_ACC` keeps its value.

#### Syntax

```text
BYPASS
```

#### Operands

None.

#### Operation

```text
for i in 0..127:
    output_data[i] = input_data[i]
```

#### Example

```text
BYPASS;;      // send the multiply result to the AaQ stage
```

#### Hardware Mapping

| Topic | In hardware |
|-------|-------------|
| `op` | `11` (section 3.1.1). |
| `operands` | Don't-care. |
| Stages | No work. `R_ACC` is not written. |
| `data_out` | The 2:1 mux in stage 2 selects `mult_res` after the `T+1` register, and the `data_out` register samples it at `T+2` (section 4.2). In the next cycle `data_out` shows `R_ACC` again. |
| `cause` | None. |

## 8. Change Notes

### 2026-12-29

| Change | Sections |
|--------|----------|
| **`mult_res` is 24 bits, not FP32.** Each element is `{sign, exponent[7:0], mantissa[14:0]}`. ACC pads 8 zero bits below the mantissa to get FP32 (wiring only). `R_ACC`, `data_out` and the arithmetic stay FP32. | 1, 3.1, 3.1.3 (new), 6 |
| **No subnormals: flush to zero.** An input with exponent `0` is `±0`, whatever its mantissa; an adder result that would be subnormal is written as `±0`. The only value with exponent `0` in ACC is `±0`. Replaces "full subnormal support" in the FP32 adder requirements. | 3.1.3, 4.1, 6 |
| **AGG reduces all 128 elements.** `valid_elements` is no longer used: no masking, no identity values (`0` / `-inf`). The `AGG.MAX.FIRST` with `valid_elements = 0` case is gone. This differs from the ARCH text in section 7.4. | 1, 3.1.2, 3.3, 4.1, 6, 7.4 |
| **Only `ds[9:8]` is sent.** CTRL sends `num_partitions` (2 bits) for `ACC.STRIDE`, not the whole 16-bit `ds`; `AGG.*` takes no `ds`. The `operands` layout is packed again: `ACC.STRIDE` uses `[8:0]` (`num_partitions` `[1:0]`, `horizontal_stride` `[3:2]`, `vertical_stride` `[5:4]`, `offset` `[8:6]`), `AGG.*` uses `dest_slot` `[6:0]`. `ACC.RESHAPE` and the 116-bit width are unchanged. | 3.1.2, 5, 7.3, 7.4 |
| **Pipeline image.** Stage 1 lists "Pad to FP32, flush to zero" in place of "AGG: mask to valid_elements". | 2 |
