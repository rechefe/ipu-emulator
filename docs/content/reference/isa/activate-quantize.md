# `ACTIVATE.QUANTIZE`, `ACTIVATE.EXACT` and `LD.LUT` {#activations-emulator}

The AaQ stage activates the accumulator, quantizes the result and stores it:
one instruction does all three, and no register stages the result
([ADR 0007](https://github.com/rechefe/ipu-emulator/blob/master/docs/adr/0007-operational-aaq-and-nx8.md)).
The emulator follows the [AaQ architecture spec](../../specs/ARCH-stage-aaq-str.md);
where the [microarchitecture spec](../../specs/MAS-stage-aaq-str.md) disagrees, the
difference is an open question
([OQ-42](../../requirements/open-questions.md#emulator-and-isa)).

| Instruction | Slot | Tag | Modes | Stores |
|---|---|---|---|---|
| `ACTIVATE.QUANTIZE` | `AAQ` | HARDWARE | NX8 and FP32 | one row: 128 NX8 bytes and the row's metadata word, or 128 FP32 values |
| `LD.LUT` | `AAQ` | HARDWARE | both | nothing: loads one LUT segment from XMEM |
| `ACTIVATE.EXACT` | `AAQ_EXACT` | EMULATOR | FP32 only | one row of 128 FP32 values |

```asm
    LD.LUT 0 CR4 LR0 ;;                             # LUT segment 0 <- row CR4 + LR0
    ACTIVATE.QUANTIZE relu CR15.L CR14.L CR2 LR1 ;; # relu, quantize, store row CR2 + LR1
    ACTIVATE.EXACT silu CR15.L CR3 LR1 ;;           # FP32 mode only: exact silu, store
```

The instruction reference has each instruction's operands, operation and
register reads: [`ACTIVATE.QUANTIZE`](instructions.md#activatequantize-activate-quantize-and-store),
[`LD.LUT`](instructions.md#ldlut-load-lut-segment) and
[`ACTIVATE.EXACT`](instructions.md#activateexact-activate-exactly-and-store-fp32).

## `ACTIVATE.QUANTIZE`

**Syntax:** `ACTIVATE.QUANTIZE activation_fn ds qf table_id table_offset`.

- `activation_fn` is the 3-bit function of the architecture spec: `identity`,
  `relu`, `relu6`, `reciprocal`, `rsqrt`, `exp2` or `generic` (encodings 0–6;
  7 is reserved). The keyword order is `AAQ_ACTIVATION_FN_NAMES` in
  `src/ipu-isa/src/ipu_isa/activations.py`, the operand type `AaqActivationFn`.
- `ds` is the DS half (`CR15.L` by convention) naming the active elements;
  `qf` the QF half naming the NX8 output format
  ([Configuration registers](configuration-registers.md)). Both always name a
  half: a bare `CR15` is an assembler error.
- `table_id` (a CR holding a table ID, 0-15) and `table_offset` (an LR) give
  the row: row `LR[table_offset]` of table `CR[table_id]`
  ([Memory access](../../requirements/memory-access.md#address)). The
  emulator resolves the ID once a table set is bound
  (`ReferenceModel.bind_tables`); with none bound, the CR holds a flat row.

**Operation.** The instruction reads the forwarded `R_ACC` (this word's ACC
result, [timing model](../../explanation/timing-model.md#rule-3)) and leaves it
unchanged.

1. **Activate** each active element. `identity`, `relu` and `relu6` are
   exact. `reciprocal`, `rsqrt`, `exp2` and `generic` read one entry of the
   LUT that `LD.LUT` loaded, as it was when the word started (see "The LUT
   evaluator" below), after the architecture spec's special cases (§4.3.1):
   `reciprocal` and `rsqrt` of a subnormal or zero input add the smallest
   epsilon, 2^-127, with the input's sign; `reciprocal(±inf)` and
   `rsqrt(+inf)` are 0; `rsqrt` of a negative input, `-0` included, is NaN;
   `exp2(-inf)` is 0, and `exp2` of a positive input follows the table rule.
2. **Quantize** (NX8 mode) the active elements to one row in the QF half's
   format (§4.3.2): the row's `scale` comes from the largest magnitude, each
   element is rounded to nearest with ties half up, and a dynamic format picks
   the exponent width of the row by the §4.3.2.3 rule, with errors measured in
   units of the row's scale
   ([OQ-49](../../requirements/open-questions.md#emulator-and-isa))
   (`ipu_isa.nx8.encode_row`).
3. **Store** the 128 bytes and the row's metadata word (`scale[7:0]`,
   `dynamic_exponent[8]`) at the row. In the FP32 mode the activated row is
   stored as 128 FP32 values (512 bytes) instead, with no metadata, and `qf`
   is ignored.

Inactive elements are written as 0 in both modes: the architecture spec writes
NaN, which NX8 cannot hold
([OQ-36](../../requirements/open-questions.md#emulator-and-isa)).

**What is an error.** ±inf saturates to the largest magnitude and is left out
of the scale; a saturation sets the `QUANT_SATURATION`
[arithmetic event](../../requirements/faults.md#arithmetic-events). An invalid DS or
QF half is a configuration error, raised in the word's check phase: the word
leaves the state as a fault does. A row outside XMEM is fault F-6, found in
the same phase. A NaN to quantize in NX8 (for example `rsqrt` of a negative
input) and `generic` with `range_mode` 3 depend on `R_ACC`, which the same word's ACC forwards. They are emulator
errors raised when `ACTIVATE.QUANTIZE` executes, after the word's LR, LOAD,
MULT and ACC writes have landed.

## The LUT evaluator

The prototype defines the 17-bit entry format, the lookup and the range
reduction
([ADR 0008](https://github.com/rechefe/ipu-emulator/blob/fpga/u55c-proto/docs/adr/0008-fpga-prototype-defaults.md),
OQ-38, OQ-47); the [AaQ spec's prototype amendment](../../specs/ARCH-stage-aaq-str.md#prototype-amendment-the-lut-evaluator)
is the definition and `ipu_isa.lut_eval` the code.

- An entry is the top 17 bits of an FP32 value: `decode(entry) = {entry, 15'b0}`.
- The result is one entry, the one nearest the input on its side of the
  table (`RTN(|x| / interval)`, halves up); there is no interpolation. This is
  how the FPGA prototype's AaQ reads the table (rechefe/ipu-fpga ADR 0004,
  AaQ MAS section 4), so the emulator predicts it bit for bit.
- `reciprocal`, `rsqrt` and `exp2` reduce the input to the table's octave
  (`[1, 2)`, `[1, 4)`, `[0, 1)`) and scale the entry back by a power of two; they ignore the
  metadata block. `generic` reads it: `range_mode` 0, 1 or 2 (versions 1 to
  3) over `2^(max_exp_num - 127)`, and outside the range `x` itself or the
  `pos_c` / `neg_c` constant.

The LUT is all zeros after reset, and there is no table in hardware: a kernel
loads the one it uses. `ipu_isa.lut.default_image` gives the tables the DeiT-S
port needs, `exp2`, `reciprocal`, `rsqrt` and `gelu` (for `generic`):

```python
from ipu_isa.lut import default_image

rows = default_image("exp2")  # five 128-byte rows, for LD.LUT 0-4
assert len(rows) == 5 and all(len(row) == 128 for row in rows)
```

## `LD.LUT`

**Syntax:** `LD.LUT lut_addr table_id table_offset`.

`LD.LUT` copies the first 128 bytes (1024 bits) of
row `LR[table_offset]` of table `CR[table_id]` into LUT segment `lut_addr` (0–4; 5–7 are
reserved). Segments 0–3 hold table bits; segment 4 holds the last 256 table
bits and the 46-bit LUT metadata (`max_exp_num`, `neg_c`, `pos_c`,
`range_mode`, `neg_mode`, `pos_mode`). It reads no row metadata and scales
nothing, in both modes.

Both specs load the segment from `R_ACC`; the hardware reads XMEM, and so does
the emulator ([OQ-39](../../requirements/open-questions.md#emulator-and-isa)).
`LD.LUT` and an `LD.*` of the LOAD slot share the XMEM read port, so a word
that holds both is an assembler error.

`ipu_isa.lut.lut_image(fn, range_mode, range_exp)` builds the five rows that
load a function for `generic`, and `ipu_isa.lut.image_rows` the rows of any
256 entry codes and metadata fields:

```python
from ipu_isa.lut import lut_image

rows = lut_image(lambda x: x / (1 + abs(x)), range_mode=0, range_exp=3)
assert len(rows) == 5 and all(len(row) == 128 for row in rows)
```

## `ACTIVATE.EXACT` (emulator only)

**Syntax:** `ACTIVATE.EXACT activation_fn ds table_id table_offset`.

`ACTIVATE.EXACT` applies the exact Python activation (`apply_activation` in
`src/ipu-emu/src/ipu_emu/activations.py`) to the active elements of the
forwarded `R_ACC` and stores the row as 128 FP32 values at
row `LR[table_offset]` of table `CR[table_id]`, inactive lanes 0. It has the 13 functions
of the `ActivationFn` operand (`ACTIVATION_FN_NAMES`): `identity`, `relu`,
`relu6`, `sigmoid`, `tanh`, `gelu`, `softplus`, `elu`, `exp2`, `reciprocal`,
`rsqrt`, `silu` and `window`. Unlike `ACTIVATE.QUANTIZE`, the functions are
exact, and `rsqrt` of an input at or below 0 is 0.

It is in its own emulator-only slot, `AAQ_EXACT`, which runs after ACC.
It is for FP32 kernels that need a function the hardware list lacks: the
emulator rejects it in an IPU in the NX8 mode, the harness rejects it for an
NX8 case, and `assemble --target hardware` rejects it. A word may not hold
both `ACTIVATE.EXACT` and `ACTIVATE.QUANTIZE`.

### α and the window bounds (`elu`, `window`)

The ISA has no operand for `elu`'s α or for the bounds of `window`. The
emulator reads them from the state's `activation` field, an
`ActivationParams` (`elu_alpha`, `window_a`, `window_b`). Unset, they take the
defaults in `ipu_emu/activations.py` (`DEFAULT_ELU_ALPHA`, `DEFAULT_WINDOW_A`,
`DEFAULT_WINDOW_B`).

`window` is the half-open indicator: `window(x) = 1` for `a <= x < b`, else 0.
The defaults are placeholders until calibration: `a = 0.0`, `b = 0.1`.

They are set on the state, like the run mode, not through a CR:

```python
from ipu_emu.activations import ActivationParams
from ipu_emu.ipu_state import IpuState

state = IpuState(activation=ActivationParams(elu_alpha=1.0, window_a=0.0, window_b=0.1))
# or, after construction:
state.set_activation_alphas(elu_alpha=1.0, window_a=0.0, window_b=0.1)
```

A state keeps its values from run to run; change them with
`set_activation_alphas`, or build a new `IpuState`.
