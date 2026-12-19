# Reference model API

`ipu_emu.reference` is the emulator's stable interface for RTL verification.
A cocotb testbench resets the model, loads a program, sets registers and
XMEM, steps it one word at a time and compares each commit record with what
the RTL retired. [How-to: use the reference model from
cocotb](../how-to/reference-model-cocotb.md) walks through a testbench.

--8<-- "generated/reference-api/version.md"

The [API](#api), [schema](#commit-record-schema) and [fault](#faults) sections
of this page are generated from the code and the schema files, so they always
match the version above.

## Compatibility

The contract is:

- the names in `ipu_emu.reference.__all__`, with their signatures, dataclass
  fields and enum values, including the names it re-exports from other
  `ipu_emu` modules (see [Stable re-exports](#stable-re-exports));
- the commit records `step()` returns (`ipu_emu.commit`), field by field;
- the commit record and trace header schemas, which are language-neutral JSON
  Schema files in `ipu_isa/schemas/`.

Everything else in `ipu_emu` is internal and can change in any release. The
other symbols on this page (`TraceWriter`, the schema helpers, the argument
types) are listed because the contract hands them out or takes them, not as
a separate promise.

`API_VERSION` is a semantic version:

- **Major** (breaking): a public name removed or renamed, a parameter removed
  or made required, a field removed, renamed or retyped, or a meaning changed
  (a method that now refuses what it accepted, a field that now counts
  something else). Version 2.0.0 is the run modes of
  [ADR 0007](https://github.com/rechefe/ipu-emulator/blob/master/docs/adr/0007-operational-aaq-and-nx8.md):
  `ElementFormat` keeps `FP32` and `NX8` (value `"nx8"`) and loses `INT8`,
  `E1`–`E7` and `INT32`, so the constructor and `reset()` take one of the two
  modes, and the constructor defaults to `NX8` instead of `INT8`;
  `load_program()` refuses a program that uses the FP32-only
  `ACTIVATE.EXACT` when the model runs in NX8 mode, and `reset()` refuses to
  switch a model holding such a program to NX8; the `post_aaq_reg`
  register bank is removed, and `read_register()` and `write_register()`
  take the `r_meta`, `r_cyclic_meta` and `aaq_lut` banks as bytes; and a
  commit record's slots no longer include `store` or `acc_store`, and can
  include `aaq_exact`. It also adds the XMEM metadata side store:
  `read_xmem_metadata()`, `write_xmem_metadata()` and the
  `CommitRecord.xmem_meta_writes` field (default empty), with the commit
  record schema's optional `xmem_meta_writes` (schema 1.1.0). The other
  method signatures and commit record fields are 1.4.0's.
- **Minor**: an addition that leaves every existing call working, such as a
  new method, a new optional parameter or a new dataclass field with a
  default. Version 1.1.0 added `Stats` and
  `stats()`; 1.2.0 added the flag and enable reads (`fault_enabled()`,
  `fault_flags()`, `arith_flags()`), `trace_header()`, and `TraceWriter` and
  `read_trace` to `__all__`; 1.3.0 added `debug_run()`,
  `attach_alias_profile()`, `alias_profile()` and the `RunResult.quit`
  field (default `False`); 1.4.0 added `observe_xmem_reads()`, which reports
  each XMEM read the program makes (a commit record carries writes only; the
  Cycle Inspector's recorder shows the reads); 2.1.0 added
  `observe_xmem_accesses()` and its record `XmemAccess`, which name the base
  CR and the offset LR of each XMEM row a program reads or writes (what a
  table tracer needs: which table an access belongs to and where in it);
  2.2.0 added `bind_tables()` and `tables()`, which bind and read the table
  set that maps a table ID to its first XMEM row and its row count. With a
  set bound, a base CR (`LD.MULT`, `LD.MULT.CYCLIC`, `LD.MASK`) or `table_id`
  CR (`LD.LUT`, `ACTIVATE.QUANTIZE`, `ACTIVATE.EXACT`) holds a table ID 0-15,
  and an ID that is not bound or an offset past the table's rows faults F-6.
  With none bound, the reset state, a CR holds a flat row as before. 2.2.0
  also added the field `XmemAccess.storage_row` (default `None`);
  2.3.0 added what the kernel harness and the debugger used to reach inside
  `ipu_emu` for, so that they use this API only: the
  [stable re-exports](#stable-re-exports) below, the module function
  `xmem_rows()`, and the methods `element_format()`, `read_imem()`,
  `write_register_bytes()`, `write_pc()`, `observe_xmem_writes()` and
  `table_row()`. In 2.3.0 the `debug_run()` callback receives the model
  itself, and may write registers, XMEM and the PC at a stop; before, it
  received the emulator's internal state, which was outside the contract.
  2.4.0 added the keyword-only `backend` parameter, the `backend` property
  and `NotYetPortedError` (see [Backends](#backends)); 2.5.0 added
  `EmulatorError` and `RegisterIndexError` to `__all__`, the errors `step()`
  and `run()` raise for a word the ISA leaves undefined (an `ACC.STRIDE`
  past the end of R_ACC) and for an operand that names no register (an
  `ACC.RESHAPE` mask code past the LRs), both raised the same way by every
  backend. 2.6.0 documents the built-in `OverflowError`, which `step()`,
  `run()` and `debug_run()` raise for an `ACTIVATE.EXACT` result outside the
  FP32 range, leaving XMEM untouched; every backend raises it the same way.
  Nothing earlier changed.

`debug_run()` is for tools such as the debugger. At each stop its callback
receives the model, between words:

| From inside the callback | Methods |
|---|---|
| Allowed: every read | `status`, `read_register()`, `read_imem()`, `read_xmem()`, `read_xmem_metadata()`, `element_format()`, `tables()`, `table_row()`, `stats()`, `fault_enabled()`, `fault_flags()`, `arith_flags()`, `alias_profile()`, `trace_header()` |
| Allowed: the host writes, as while halted | `write_register()`, `write_register_bytes()`, `write_pc()`, `write_xmem()`, `write_xmem_metadata()` |
| Allowed: observers, whose reports start with the next word | `observe_xmem_reads()`, `observe_xmem_writes()`, `observe_xmem_accesses()` |
| Refused with `ConfigurationError` | `reset()`, `load_program()`, `set_fault_enable()`, `bind_tables()`, `attach_alias_profile()`, `step()`, `run()`, `debug_run()` |

`write_pc()` outside a stop works only before the first word after a
`reset()` or `load_program()`: once the model has halted after running (a
`HALT` word, or the debugger's quit past IMEM) it refuses a new PC until the
next `reset()` or `load_program()`.

A `RunControl` holds the breakpoints and the run target a debug run honours.
They change only through its methods (`add_breakpoint()`,
`remove_breakpoint()`, `clear_breakpoints()`, `set_breakpoints()`,
`set_run_target()`); `breakpoints` is a read-only view. The run reads them
when it starts and again after each callback returns, and reports to the
control at each stop (`report_stop()`, before the callback: the stop reason
and the last word retired) and once at its end (`report_end()`). It never
touches the control per word, so an implementation that is not Python keeps
its run loop to itself.

An `AliasProfile` is a plain-data result. The caller makes one with
`AliasProfile(metadata=...)` and attaches it; the model fills it, so that
once each `step()`, `run()` or `debug_run()` returns, `to_dict()`
(and `to_json()`, `format_summary()`) reports every word since the
attachment. The Python backend records into the profile as it runs; an
implementation that measures the aliases itself writes the report with
`fill()`.

### Backends

Since 2.4.0 two implementations run a `ReferenceModel`: the Python emulator,
which is the default and the reference, and its Rust port. `ReferenceModel(backend="rust")`,
or `IPU_EMU_BACKEND=rust`, or a `--config=rust` build (in that order) selects
the Rust port; `model.backend` names the one in use. For what it runs, the
Rust port gives the same results as the Python emulator, bit for bit. It
raises `NotYetPortedError` (a `NotImplementedError`, neither a fault nor a
`ConfigurationError`) and changes nothing for a method it does not implement
yet, and from `load_program()` for a program that uses an instruction it has
no handler for. Today it runs every method. Its XMEM observers hear the same
events in the same order, delivered when `step()` or `run()` returns, a
long run delivering them after each chunk of words and a `debug_run()` at
each stop and at its end, rather than during the word: a callback sees the
model's state at delivery, and if it raises, the model has already advanced
and the undelivered events are dropped. A model with no
program loaded runs on both as the Python emulator always has: every IMEM
word is an idle word, and the fetch past IMEM faults F-2.

The Rust port's alias profile reports what the Python emulator's reports,
for every program. It fills the profile with `fill()` once each `step()`,
`run()` or `debug_run()` returns, so three things differ from the Python
backend:

- Inside a `debug_run()` callback, the profile reads as it was when the run
  started: the words since then are in it once `debug_run()` returns.
- A profile the model replaced (or whose model was collected) keeps its
  report, so it is filled: attaching it again is refused, as for any filled
  profile. Attach a new one.
- `to_dict()["metadata"]` is a copy made at the last fill, not the profile's
  own `metadata` dict: an edit to `metadata` shows after the next fill.

A long `run()` or `debug_run()` on the Rust port takes Ctrl-C between words,
as on Python, and releases the GIL while it runs.

### Stable re-exports

Since 2.3.0 `ipu_emu.reference` re-exports the other `ipu_emu` names a tool
needs beside a model. They are part of the contract like the rest of
`__all__`; import them from `ipu_emu.reference`, never from the module that
defines them, which can change in any release.

| Name | What it is |
|---|---|
| `RunState`, `Status`, `RunResult`, `Stats` | What the model reports about a run (`status`, `run()`, `stats()`). |
| `ConfigurationError` | The error every method raises for a host access the IPU refuses. |
| `EmulatorError` | What `step()` and `run()` raise, as this class itself, for a word the ISA leaves undefined (2.5.0). The root of the emulator's errors: a subclass not listed here is no part of the contract. |
| `RegisterIndexError` | What `step()` and `run()` raise for an operand that names no register (2.5.0). |
| `OverflowError` | Not in `__all__`: the Python built-in, which `step()`, `run()` and `debug_run()` raise for an `ACTIVATE.EXACT` result outside the FP32 range, leaving XMEM untouched (2.6.0). |
| `DebugAction` | What a `debug_run()` callback returns: `CONTINUE`, `STEP` or `QUIT`. |
| `DebugCallback` | The type of a `debug_run()` callback: `callback(model, cycles)`. |
| `RunControl` | The breakpoints and run target `debug_run()` honours, and why it stopped; changed through its methods. |
| `AliasProfile` | What `attach_alias_profile()` takes: a plain-data result. Construct it, then read it with `to_dict()`, `to_json()` or `format_summary()`; an implementation fills it with `fill()`. |
| `DEFAULT_CYCLE_LIMIT` | The cycle limit a model starts with. |
| `DEFAULT_DS_CR` | The CR whose low half holds the default DS after `reset()`. |
| `EMULATOR_VERSION` | The model's version, as a trace header names it. |
| `ADDRESS_OPERANDS` | The (base CR, offset LR) operand names of the instructions that address an XMEM row. |

The kernel harness (`ipu_harness`) and the debugger (`ipu_debug`) import
nothing else from `ipu_emu`: `//tools:test_import_graph` fails if they
import another `ipu_emu` module (`tools/import_graph.toml`), import a name
of `ipu_emu.reference` that is not in its `__all__` (a `_`-prefixed name
never is), or read an `ipu_emu.<module>` attribute other than `reference`. A second implementation of this API therefore
has one contract to honour.

Each schema carries its own version, at the end of its `$id`. An optional
field added is a minor bump; a field removed or renamed, or a meaning
changed, is a major one. A trace header names the commit record schema's
version (`schema_version`).

Two tests hold the promise. `src/ipu-emu/test/test_reference_api_contract.py`
pins every public name, signature and record field under the version that
introduced it, so a surface change fails until a new version's entry matches.
`src/ipu-emu/test/test_commit.py` pins each schema file's bytes to
its version. A strict mypy test (`//src/ipu-emu:mypy_reference`)
types the module.

## A lockstep test

```python
from pathlib import Path

from ipu_emu.reference import ReferenceModel
from ipu_isa.formats import ElementFormat


async def test_lockstep(dut):
    model = ReferenceModel()
    model.reset(ElementFormat.NX8)
    model.load_program(Path("prog.bin").read_bytes())  # a program file, or its words as ints
    model.write_register("lr", 5, index=0)              # LR0 = 5
    model.write_xmem(0, bytes(range(128)))              # XMEM row 0

    while True:
        record = model.step()                           # one word's CommitRecord
        rtl = await rtl_retire(dut)                     # your testbench's own monitor
        assert record.to_json() == rtl
        if record.outcome in ("halt", "fault"):         # model.status names the fault
            break
```

`step()` returns the word's commit record, the same object a run writes to a
trace. Its `outcome` is `retired`, `halt` or `fault`: the model never stops at
a `BREAK` slot, so `break` does not occur. A stepped record's `cycle` counts
the words since the last `reset()` or `load_program()`; in a trace `run()`
writes, it counts the trace's records, as the schema says.

## Rules

- The model is `HALTED` after a reset, a program load or a `HALT` word, and
  `RUNNING` once stepped. After a `HALT` word or a fault, `status.pc` is that
  word's PC.
- The host accesses the IPU refuses with an AXI error raise
  `ConfigurationError`: writing a register, XMEM or a program while running;
  writing `CR0` or `CR1` (constants in hardware); a bank, index or range that
  does not exist; a value that does not fit.
- After a fault, `step()`, `run()`, `load_program()` and the register and
  XMEM writes raise `ConfigurationError` until `reset()` (IPU-FLT-7). After a
  `HALT` word, `step()` and `run()` raise it until `reset()` or
  `load_program()`.
- No method returns an emulator object: values are ints, floats, bytes, the
  dataclasses below and `CommitRecord`.
- Registers are named by bank, as `ipu_isa.registers` names them (`lr`:
  `LR0`-`LR15`, `cr`: `CR0`-`CR15`, `r`: `R0`-`R1`, ...), and `index` picks
  the register within the bank. `r_wide_debug` and `r_cyclic_wide_debug` are
  emulator-only banks: they hold the operands of the FP32 mode, which the
  hardware does not have; `r_meta` and `r_cyclic_meta` hold the row metadata
  of `R0`, `R1` and each `R_CYCLIC` slot in the NX8 mode.

## API

--8<-- "generated/reference-api/api.md"

## Commit record and trace schema { #commit-record-schema }

A commit record's JSON form (`CommitRecord.to_json()`) is a document of the
commit record schema. A trace is a JSON Lines file: a header line of the trace
header schema, then one commit record per word. Download the schema files to
validate either with any JSON Schema (draft 2020-12) validator.

--8<-- "generated/reference-api/schema.md"

## Faults

A faulting word's commit record has `outcome` `fault` and names the fault in
`fault.id`; `status.fault` is the same fault as a `FaultId`. These are the
IDs of the [fault list](../requirements/faults.md#fault-list); the
[emulator section of Faults](../requirements/faults.md#in-the-emulator) says
what the model checks for each.

--8<-- "generated/reference-api/faults.md"

## Conformance suite

`src/ipu-isa/conformance/` holds the ISA's expected behaviour as data:
for each case a program (`program.asm`, `program.bin`), its starting state
(`setup.json`, schema `setup.schema.json`) and the trace of its run
(`expected.trace.jsonl`). No case contains Python, so another implementation
(the RTL under cocotb, another model) needs only these files and the schemas.

To run the suite against another implementation, for each case:

1. Skip it if `setup.json` has `"emulator_only": true`.
2. Reset in the case's `format` and load `program.bin`.
3. Zero every register and XMEM byte (`CR0` and `CR1` aside), then write the
   registers, XMEM regions and XMEM row metadata words of `setup.json` and
   set its fault enables.
4. Run until `HALT`, a fault or `max_cycles`, recording a commit record per
   word.
5. Compare the header's `schema_version`, `isa_digest`, `format` and
   `program_digest` with the expected trace's, then each record, field by
   field.

The suite's `README.md` has the details of each step.
`bazel test //src/ipu-emu:test_conformance` runs every case through
this API.
