"""A ``ReferenceModel`` that runs on both backends at once and compares them
call by call (planning/rust-port, #352).

:class:`LockstepModel` is what a tool that drives a model through the reference
API (the kernel harness, the conformance runner) is handed in place of a
``ReferenceModel``: every call it gets is made on a Python and a Rust model,
which must agree bit for bit, as the parity replay (``parity_replay``) holds
them to, and the Python model's answer is returned. The comparison is the
replay's own:

* each host call's result or error (an emulator error both raise alike is
  raised again; any other difference is a mismatch);
* each word's commit record, the first differing field named with its cycle,
  PC and instructions (``parity_replay.record_difference``): :meth:`step`
  steps both models; :meth:`run` runs both with a trace, the Rust run first,
  and compares the two traces record by record, then the run results;
* after each step or run, what the XMEM observers and the alias profile
  reported, and every read of the state the replay compares
  (``parity_replay.state_reads``): ``Stats``, the flags, the fault enables,
  the tables, the trace header, IMEM, every register, and the XMEM bytes and
  metadata the host or a program wrote.

A difference raises :class:`ParityMismatch`. The Python model is the
reference; both run the faithful model, so a prototyping build pins its Python
backend to faithful (``IPU_EMU_PROTOTYPING=0``, D8) to be compared at all.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import IO, Any, TypeVar

from parity_replay import (
    ModelFactory,
    outcome,
    python_model,
    record_difference,
    rust_model,
    shown,
    state_reads,
)

from ipu_emu.errors import EmulatorError
from ipu_emu.program_file import program_words
from ipu_emu.prototyping import default_enabled as prototyping_default
from ipu_emu.reference import (
    AliasProfile,
    CommitRecord,
    DebugCallback,
    ReferenceModel,
    RunControl,
    RunResult,
    Stats,
    Status,
    TraceWriter,
    XmemAccess,
)
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.formats import ElementFormat

__all__ = ["LockstepModel", "ParityMismatch", "same"]

T = TypeVar("T")


def same(a: Any, b: Any) -> bool:
    """Whether *a* and *b* are equal and of the same types, all the way down
    (``True`` is not ``1``, ``1.0`` is not ``1``): tuples, lists, dicts,
    sets and dataclasses element by element."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    if isinstance(a, (set, frozenset)):
        return {(type(x), x) for x in a} == {(type(y), y) for y in b}
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    return bool(a == b)


class ParityMismatch(AssertionError):
    """The backends differ; the message says where."""


class _TraceSink(TraceWriter):
    """A trace a run writes to: each record's trace line, kept or compared.

    Records are written as ``TraceWriter`` writes them (compact JSON). A sink
    with a *file* keeps each line there (the Rust run); one with *against*
    (the Rust run's file, rewound) compares each line with it and keeps the
    first difference (the Python run). Either forwards each record to
    *forward*, the caller's own trace, if any.
    """

    def __init__(  # deliberately no super().__init__(): no file of its own
        self,
        *,
        file: IO[str] | None = None,
        against: Iterator[str] | None = None,
        forward: TraceWriter | None = None,
    ) -> None:
        self._file, self._against, self._forward = file, against, forward
        self.records = 0
        self.difference: str | None = None
        self.written: list[tuple[int, int]] = []

    def write(self, record: CommitRecord) -> None:
        doc = record.to_json()
        line = json.dumps(doc, separators=(",", ":"))
        self.records += 1
        self.written.extend((w.address, w.address + len(w.data)) for w in record.xmem_writes)
        if self._file is not None:
            self._file.write(line + "\n")
        if self._against is not None and self.difference is None:
            other = next(self._against, None)
            if other is None:
                self.difference = f"python wrote record {self.records - 1}, rust wrote no more"
            elif other.rstrip("\n") != line:
                self.difference = record_difference(doc, json.loads(other)) or (
                    f"record {self.records - 1}: python {line[:300]}, rust {other[:300]}"
                )
        if self._forward is not None:
            self._forward.write(record)

    def close(self) -> None:
        """Nothing to close: the caller owns the file and the forwarded trace."""


class LockstepModel(ReferenceModel):
    """One IPU on the Python and the Rust backend, compared at every call.

    Every public method of ``ReferenceModel`` is overridden; the base class
    holds no model of its own, so a method added to the API and not here
    fails loudly (``//src/ipu-emu:test_parity_lockstep`` checks the list).
    :meth:`debug_run` is not compared and raises.

    Args:
        fmt: The element format to start in.
        rust: Builds the Rust model (a test passes a wrapper that injects a bug).

    Raises:
        ParityMismatch: (from any method) The backends differ.
    """

    def __init__(  # deliberately no super().__init__(): the two models below run it
        self, fmt: ElementFormat = ElementFormat.NX8, *, rust: ModelFactory = rust_model
    ) -> None:
        if prototyping_default():
            raise EmulatorError(
                "a prototyping Python backend is not compared with Rust (D8): "
                "set IPU_EMU_PROTOTYPING=0"
            )
        self.python = python_model(fmt)
        self.rust = rust(fmt)
        self._written: list[tuple[int, int]] = []
        self._observed: list[tuple[str, list[Any], list[Any]]] = []
        self._profiles: tuple[AliasProfile, AliasProfile] | None = None
        self._words = 0

    @property
    def backend(self) -> str:
        """``"lockstep"``: both backends."""
        return "lockstep"

    # -- one call on both models -----------------------------------------------

    def _both(
        self,
        what: str,
        call: Callable[[ReferenceModel], T],
        python_call: Callable[[ReferenceModel], T] | None = None,
    ) -> T:
        """Make *call* on the Rust model, then on the Python one (or
        *python_call*, the same call with the Python model's own argument);
        require the same outcome. Returns the Python result, or raises the
        Python error."""
        rust = outcome(call, self.rust)
        try:
            result = (python_call or call)(self.python)
        except (EmulatorError, OverflowError) as error:
            python = (type(error).__name__, str(error))
            if python != rust:
                raise ParityMismatch(
                    f"{what}: python {shown(python)}, rust {shown(rust)}"
                ) from error
            raise
        if not same(rust, ("returned", result)):
            raise ParityMismatch(
                f"{what}: python {shown(('returned', result))}, rust {shown(rust)}"
            )
        return result

    # -- setup ---------------------------------------------------------------

    def reset(self, fmt: ElementFormat) -> None:
        self._both(f"reset({fmt})", lambda m: m.reset(fmt))
        self._written.clear()

    def load_program(self, words: bytes | Sequence[int]) -> None:
        self._both("load_program", lambda m: m.load_program(words))
        self._words = len(program_words(words))

    def set_fault_enable(self, fault: FaultId, enabled: bool) -> None:
        self._both(
            f"set_fault_enable({fault}, {enabled})", lambda m: m.set_fault_enable(fault, enabled)
        )

    def element_format(self) -> ElementFormat:
        return self._both("element_format()", lambda m: m.element_format())

    def read_imem(self, pc: int) -> int | None:
        return self._both(f"read_imem({pc})", lambda m: m.read_imem(pc))

    # -- registers and XMEM --------------------------------------------------

    def read_register(self, name: str, index: int = 0) -> int | bytes:
        return self._both(
            f"read_register({name!r}, {index})", lambda m: m.read_register(name, index)
        )

    def write_register(self, name: str, value: int | bytes, index: int = 0) -> None:
        self._both(
            f"write_register({name!r}, {index})", lambda m: m.write_register(name, value, index)
        )

    def write_register_bytes(self, name: str, offset: int, data: bytes) -> None:
        self._both(
            f"write_register_bytes({name!r}, {offset})",
            lambda m: m.write_register_bytes(name, offset, data),
        )

    def write_pc(self, pc: int) -> None:
        self._both(f"write_pc({pc})", lambda m: m.write_pc(pc))

    def read_xmem(self, address: int, size: int) -> bytes:
        return self._both(f"read_xmem({address}, {size})", lambda m: m.read_xmem(address, size))

    def write_xmem(self, address: int, data: bytes) -> None:
        self._both(
            f"write_xmem({address}, <{len(data)} bytes>)", lambda m: m.write_xmem(address, data)
        )
        self._written.append((address, address + len(data)))

    def read_xmem_metadata(self, address: int) -> int:
        return self._both(f"read_xmem_metadata({address})", lambda m: m.read_xmem_metadata(address))

    def write_xmem_metadata(self, address: int, word: int) -> None:
        self._both(
            f"write_xmem_metadata({address})", lambda m: m.write_xmem_metadata(address, word)
        )
        self._written.append((address, address + 1))

    # -- observers, tables, profile ------------------------------------------

    def observe_xmem_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        return self._observe("observe_xmem_reads", callback)

    def observe_xmem_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        return self._observe("observe_xmem_writes", callback)

    def observe_xmem_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        return self._observe("observe_xmem_accesses", callback)

    def _observe(self, method: str, callback: Callable[..., None]) -> Callable[[], None]:
        """Attach *callback* to the Python model's observer, and a recorder of
        the same reports to both; each step or run compares the two."""
        python: list[Any] = []
        rust: list[Any] = []

        def on_python(*args: Any) -> None:
            python.append(args)
            callback(*args)

        stop_rust = getattr(self.rust, method)(lambda *args: rust.append(args))
        stop_python = getattr(self.python, method)(on_python)
        self._observed.append((method, python, rust))

        def stop() -> None:
            stop_python()
            stop_rust()

        return stop

    def bind_tables(self, tables: Mapping[int, tuple[int, int]] | None) -> None:
        self._both("bind_tables", lambda m: m.bind_tables(tables))

    def tables(self) -> Mapping[int, tuple[int, int]] | None:
        return self._both("tables()", lambda m: m.tables())

    def table_row(self, table_id: int, offset: int) -> int:
        return self._both(
            f"table_row({table_id}, {offset})", lambda m: m.table_row(table_id, offset)
        )

    def attach_alias_profile(self, profile: AliasProfile) -> None:
        """Attach *profile* to the Python model and a twin of it to the Rust
        one; each step or run compares their reports."""
        twin = AliasProfile(metadata=profile.metadata)
        self._both(
            "attach_alias_profile",
            lambda m: m.attach_alias_profile(twin),
            lambda m: m.attach_alias_profile(profile),
        )
        self._profiles = (profile, twin)

    def alias_profile(self) -> AliasProfile | None:
        return self.python.alias_profile()

    # -- running -------------------------------------------------------------

    def step(self) -> CommitRecord:
        record = self._both_step()
        self._written.extend((w.address, w.address + len(w.data)) for w in record.xmem_writes)
        self._compare_after(f"after the step of cycle {record.cycle}")
        return record

    def _both_step(self) -> CommitRecord:
        rust = outcome(lambda m: m.step(), self.rust)
        try:
            record = self.python.step()
        except (EmulatorError, OverflowError) as error:
            python = (type(error).__name__, str(error))
            if python != rust:
                raise ParityMismatch(f"step: python {shown(python)}, rust {shown(rust)}") from error
            self._compare_after_error(f"after step() raised {python[0]}")
            raise
        if rust[0] != "returned":
            raise ParityMismatch(f"step: python returned a record, rust {shown(rust)}")
        difference = record_difference(record.to_json(), rust[1].to_json())
        if difference is not None:
            raise ParityMismatch(difference)
        return record

    def run(self, max_cycles: int | None = None, *, trace: TraceWriter | None = None) -> RunResult:
        """Run both models to a HALT, a fault or the cycle limit, each with a
        trace, and compare the traces record by record; *trace* gets the
        Python run's records."""
        with tempfile.TemporaryFile("w+", encoding="utf-8") as kept:
            rust_sink = _TraceSink(file=kept)
            rust = outcome(lambda m: m.run(max_cycles, trace=rust_sink), self.rust)
            kept.seek(0)
            python_sink = _TraceSink(against=iter(kept), forward=trace)
            try:
                result = self.python.run(max_cycles, trace=python_sink)
            except (EmulatorError, OverflowError) as error:
                python = (type(error).__name__, str(error))
                if python != rust:
                    raise ParityMismatch(
                        f"run: python {shown(python)}, rust {shown(rust)}"
                    ) from error
                self._check_traces(python_sink, rust_sink)
                self._written.extend(python_sink.written)
                self._compare_after_error(f"after run() raised {python[0]}")
                raise
        self._check_traces(python_sink, rust_sink)
        if not same(rust, ("returned", result)):
            raise ParityMismatch(f"run: python {shown(('returned', result))}, rust {shown(rust)}")
        self._written.extend(python_sink.written)
        self._compare_after(f"after a run of {result.cycles} words")
        return result

    @staticmethod
    def _check_traces(python: _TraceSink, rust: _TraceSink) -> None:
        if python.difference is not None:
            raise ParityMismatch(f"run: {python.difference}")
        if python.records != rust.records:
            raise ParityMismatch(f"run: python wrote {python.records} records, rust {rust.records}")

    def debug_run(
        self,
        callback: DebugCallback,
        break_on_entry: bool = False,
        *,
        max_cycles: int | None = None,
        control: RunControl | None = None,
    ) -> RunResult:
        """Not compared: a debugger's stops call back into one model."""
        raise EmulatorError("LockstepModel compares step() and run(), not debug_run()")

    # -- the state after a step or run ---------------------------------------

    def _compare_after(self, after: str) -> None:
        for method, python, rust in self._observed:
            if not same(python, rust):
                raise ParityMismatch(f"{after}: {method}: {_list_difference(python, rust)}")
            python.clear()
            rust.clear()
        if self._profiles is not None:
            mine, twin = (p.to_dict() for p in self._profiles)
            if not same(mine, twin):
                raise ParityMismatch(f"{after}: alias profile: python {mine}, rust {twin}")
        for what, call in state_reads(self._words, self._written):
            self._both(f"{after}: {what}", call)

    def _compare_after_error(self, after: str) -> None:
        """:meth:`_compare_after` once both models raised the same error: a
        difference still raises :class:`ParityMismatch`; a read both refuse
        alike ends the comparison, and the caller raises the first error."""
        try:
            self._compare_after(after)
        except (EmulatorError, OverflowError):
            pass

    # -- reads -----------------------------------------------------------------

    def stats(self) -> Stats:
        return self._both("stats()", lambda m: m.stats())

    def fault_enabled(self, fault: FaultId) -> bool:
        return self._both(f"fault_enabled({fault})", lambda m: m.fault_enabled(fault))

    def fault_flags(self) -> frozenset[FaultId]:
        return self._both("fault_flags()", lambda m: m.fault_flags())

    def arith_flags(self) -> frozenset[ArithmeticEvent]:
        return self._both("arith_flags()", lambda m: m.arith_flags())

    def trace_header(self) -> dict[str, Any]:
        return self._both("trace_header()", lambda m: m.trace_header())

    @property
    def status(self) -> Status:
        return self._both("status", lambda m: m.status)


def _list_difference(python: Iterable[Any], rust: Iterable[Any]) -> str:
    mine, theirs = list(python), list(rust)
    for index, (a, b) in enumerate(zip(mine, theirs, strict=False)):
        if a != b:
            return f"report {index}: python {a!r}, rust {b!r}"
    return f"python {len(mine)} reports, rust {len(theirs)}"
