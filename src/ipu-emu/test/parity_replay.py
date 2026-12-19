"""Replay a program on both backends of ``ReferenceModel`` and compare them
(planning/rust-port, #343).

A :class:`Case` is a program and the host calls that set up its inputs (the
CR halves, registers, XMEM and metadata an emulator test preset). :func:`replay`
makes the same calls on a Python and a Rust model, steps both in lockstep and
compares everything the reference API exposes, bit for bit (D2, D11): each
call's result or error, each commit record, the status, ``Stats``, the fault
and arithmetic flags, every register, the XMEM and metadata the program or the
host wrote, and what the XMEM observers report. The Python backend is the
reference.

The verdict is one of five:

* ``passed``: every input was made and every read compared, on both
  backends, and they agreed. Only these programs ran at parity.
* ``partial``: every input was made and every commit record compared, and
  they agreed, but the Rust backend refused some reads after the run
  (``not_compared`` names them). Counted apart from ``passed``.
* ``skipped``: the Rust backend raised
  :class:`~ipu_emu.reference.NotYetPortedError` for an instruction of the
  program or for an input call. ``blockers`` names every one, not only the
  first: an instruction as ``"<slot> <mnemonic>"`` (``"mult MUL"``), a host
  method as ``"host <method>"`` (``"host write_register"``).
* ``failed``: a difference, or any other exception. ``detail`` names the first
  differing cycle, instruction and field.
* ``unreplayable``: the Python replay did not reproduce the run the case was
  captured from (its status or a ``Stats`` counter differs from
  :attr:`Case.expected`): the capture is incomplete, so the run is reported,
  not judged. A difference between the backends found before that check
  still fails.

``NotYetPortedError`` is caught by name, never as ``NotImplementedError``:
the assembler raises that too.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from ipu_as.lark_tree import assemble
from ipu_emu.errors import EmulatorError
from ipu_emu.reference import (
    ConfigurationError,
    NotYetPortedError,
    ReferenceModel,
    Status,
)
from ipu_isa.codec.word import WORD_LAYOUT
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.registers import REGISTER_DEFINITIONS

__all__ = [
    "COUNTERS",
    "Case",
    "Expected",
    "HostCall",
    "ModelFactory",
    "Verdict",
    "first_difference",
    "outcome",
    "python_model",
    "record_difference",
    "replay",
    "rust_blockers",
    "rust_model",
    "shown",
    "state_reads",
]

#: Builds the model a backend runs, in an element format.
ModelFactory = Callable[[ElementFormat], ReferenceModel]

#: The XMEM metadata unit (``ReferenceModel.read_xmem_metadata``).
_METADATA_UNIT = 128

#: The ``Stats`` counters a capture records (:class:`Expected`); the ratios
#: derived from them are left out.
COUNTERS = (
    "cycles",
    "mult_active_cycles",
    "acc_active_cycles",
    "xmem_reads",
    "xmem_writes",
    "mult_lane_ops",
    "mult_identity_lane_ops",
)

#: The blocker prefix of a host method the Rust backend refuses as an input.
HOST = "host"


def python_model(fmt: ElementFormat) -> ReferenceModel:
    """A model on the Python backend, the reference."""
    return ReferenceModel(fmt, backend="python")


def rust_model(fmt: ElementFormat) -> ReferenceModel:
    """A model on the Rust backend."""
    return ReferenceModel(fmt, backend="rust")


@dataclass(frozen=True)
class HostCall:
    """One host call, made while the model is halted: ``model.method(*args)``."""

    method: str
    args: tuple[Any, ...]

    def __call__(self, model: ReferenceModel) -> Any:
        return getattr(model, self.method)(*self.args)

    def __str__(self) -> str:
        shown = ", ".join(_short(arg) for arg in self.args)
        return f"{self.method}({shown})"


@dataclass(frozen=True)
class Expected:
    """How the captured run ended: what the Python replay must reproduce.

    Attributes:
        status: The status after the run.
        counters: The ``Stats`` counters after the run, in :data:`COUNTERS` order.
    """

    status: Status
    counters: tuple[int, ...]

    @classmethod
    def of(cls, model: ReferenceModel) -> Expected:
        """How *model*'s run ended."""
        stats = model.stats()
        return cls(model.status, tuple(getattr(stats, name) for name in COUNTERS))


@dataclass(frozen=True)
class Case:
    """A program and its inputs, as the reference API takes them.

    Attributes:
        fmt: The element format the model is built in.
        words: The program, one unsigned int per word.
        inputs: Host calls made before the program is loaded, in order.
        budget: The most words to step: the replay stops earlier when the
            Python model halts or faults.
        start_pc: The PC the run starts at (``write_pc`` after the load).
        expected: How the captured run ended; ``None``: not checked.
    """

    fmt: ElementFormat
    words: tuple[int, ...]
    inputs: tuple[HostCall, ...]
    budget: int
    start_pc: int = 0
    expected: Expected | None = None


Verdicts = Literal["passed", "partial", "skipped", "failed", "unreplayable"]


@dataclass(frozen=True)
class Verdict:
    """What :func:`replay` found.

    Attributes:
        status: ``passed``, ``partial``, ``skipped``, ``failed`` or
            ``unreplayable``.
        detail: For ``failed``, the first difference; for ``skipped``, the
            first blocker; for ``unreplayable``, what the Python replay did
            not reproduce.
        blockers: For ``skipped``, every unported instruction the program
            uses, as ``"<slot> <mnemonic>"``, then every input method the
            Rust backend refused, as ``"host <method>"``.
        not_compared: Reads the Rust backend refused after the run: not
            compared (a ``partial`` verdict).
        words: The words both backends stepped.
    """

    status: Verdicts
    detail: str = ""
    blockers: tuple[str, ...] = ()
    not_compared: tuple[str, ...] = ()
    words: int = 0


class _Mismatch(Exception):
    """The backends differ; the message says where."""


class _Blocked(Exception):
    """The Rust backend has not ported an instruction of the program."""


class _Incomplete(Exception):
    """The Python replay did not reproduce the captured run."""


@dataclass
class _Run:
    """One replay in progress: the two models and what was left out."""

    python: ReferenceModel
    rust: ReferenceModel
    not_compared: list[str] = field(default_factory=list)
    xmem_ranges: list[tuple[int, int]] = field(default_factory=list)
    observed: dict[str, tuple[list[Any], list[Any]]] = field(default_factory=dict)
    words: int = 0


def replay(case: Case, *, rust: ModelFactory = rust_model) -> Verdict:
    """Replay *case* on the Python backend and on *rust*, and compare them.

    Args:
        case: The program and its inputs.
        rust: Builds the Rust model (a test passes a wrapper that injects a bug).

    Returns:
        The verdict. Never raises: any exception, other than an emulator
        error both backends raise alike or the Rust backend's
        ``NotYetPortedError``, is a ``failed`` verdict.
    """
    run: _Run | None = None
    try:
        blockers = list(rust_blockers(case.words, rust))
        run = _Run(python_model(case.fmt), rust(case.fmt))
        blockers += _set_up(run, case)
        if blockers:
            return Verdict("skipped", blockers[0], tuple(dict.fromkeys(blockers)))
        _load(run, case)
        _step(run, case)
        _check_reproduced(run, case)
        _compare_state(run, case)
    except _Blocked as blocked:
        return Verdict("skipped", str(blocked), (str(blocked),), **_left_out(run))
    except _Mismatch as mismatch:
        return Verdict("failed", str(mismatch), **_left_out(run))
    except _Incomplete as incomplete:
        return Verdict("unreplayable", str(incomplete), **_left_out(run))
    except Exception:  # any other exception is a failure, with its traceback
        return Verdict("failed", traceback.format_exc(limit=8), **_left_out(run))
    left_out = _left_out(run)
    return Verdict("partial" if left_out["not_compared"] else "passed", **left_out)


def _left_out(run: _Run | None) -> dict[str, Any]:
    if run is None:
        return {}
    return {"not_compared": tuple(dict.fromkeys(run.not_compared)), "words": run.words}


# -- calls on both backends --------------------------------------------------


def outcome(call: Callable[[ReferenceModel], Any], model: ReferenceModel) -> tuple[str, Any]:
    """What *call* returned on *model*, or the type and message of the
    emulator error it raised (a configuration error, an unported
    instruction, or an error the program meets, such as an unsupported
    operand, or the ``OverflowError`` of an ACTIVATE.EXACT whose result
    does not fit: both backends must raise it alike)."""
    try:
        return "returned", call(model)
    except (EmulatorError, OverflowError) as error:
        return type(error).__name__, str(error)


def _both(run: _Run, call: Callable[[ReferenceModel], Any], what: str) -> Any:
    """Make *call* on the Rust model, then on the Python one; require the
    same outcome. Returns the Rust outcome; ``None`` when it is not ported."""
    rust = outcome(call, run.rust)
    if rust[0] == NotYetPortedError.__name__:
        return None
    python = outcome(call, run.python)
    if python != rust:
        raise _Mismatch(f"{what}: python {shown(python)}, rust {shown(rust)}")
    return rust


def _set_up(run: _Run, case: Case) -> list[str]:
    """Make the inputs on both models. Returns the host methods the Rust
    model refused, as blockers; each refused call is made on neither."""
    refused = []
    for call in case.inputs:
        if _both(run, call, f"input {call}") is None:
            refused.append(f"{HOST} {call.method}")
    return refused


def _load(run: _Run, case: Case) -> None:
    """Load the program on both models, set the start PC, attach the observers."""
    if _both(run, lambda m: m.load_program(list(case.words)), "load_program") is None:
        # rust_blockers found none: report what the load names.
        raise _Blocked(str(outcome(lambda m: m.load_program(list(case.words)), run.rust)[1]))
    if case.start_pc and _both(run, HostCall("write_pc", (case.start_pc,)), "input") is None:
        raise _Blocked(f"{HOST} write_pc")
    _observe(run)


def _observe(run: _Run) -> None:
    """Attach every XMEM observer to both models, as far as Rust has them."""
    for method in ("observe_xmem_reads", "observe_xmem_writes", "observe_xmem_accesses"):
        lists: tuple[list[Any], list[Any]] = ([], [])
        try:
            getattr(run.rust, method)(_appender(lists[1]))
        except NotYetPortedError:
            run.not_compared.append(method)
            continue
        getattr(run.python, method)(_appender(lists[0]))
        run.observed[method] = lists


def _appender(into: list[Any]) -> Callable[..., None]:
    return lambda *args: into.append(args)


# -- the run -----------------------------------------------------------------


def _step(run: _Run, case: Case) -> None:
    """Step both models in lockstep, comparing each record and the status."""
    for _ in range(case.budget):
        rust = outcome(lambda m: m.step(), run.rust)
        if rust[0] == NotYetPortedError.__name__:
            raise _Blocked(str(rust[1]))
        python = outcome(lambda m: m.step(), run.python)
        if python[0] != "returned" or rust[0] != "returned":
            if python != rust:
                raise _Mismatch(f"step {run.words}: python {shown(python)}, rust {shown(rust)}")
            return  # both refused the step alike: the model stopped
        _compare_records(python[1].to_json(), rust[1].to_json())
        for write in python[1].xmem_writes:
            run.xmem_ranges.append((write.address, write.address + len(write.data)))
        run.words += 1
        if run.python.status != run.rust.status:
            raise _Mismatch(
                f"status after cycle {python[1].cycle}: python {run.python.status}, "
                f"rust {run.rust.status}"
            )
        if python[1].outcome in ("halt", "fault"):
            return


def _check_reproduced(run: _Run, case: Case) -> None:
    """Require the Python replay to end as the captured run ended."""
    if case.expected is None:
        return
    replayed = Expected.of(run.python)
    if replayed.status != case.expected.status:
        raise _Incomplete(
            f"capture incomplete: the test's run ended {case.expected.status}, "
            f"the Python replay {replayed.status}"
        )
    for name, mine, theirs in zip(COUNTERS, case.expected.counters, replayed.counters, strict=True):
        if mine != theirs:
            raise _Incomplete(
                f"capture incomplete: stats().{name} of the test's run {mine}, "
                f"of the Python replay {theirs}"
            )


def _compare_records(python: dict[str, Any], rust: dict[str, Any]) -> None:
    difference = record_difference(python, rust)
    if difference is not None:
        raise _Mismatch(difference)


def record_difference(python: dict[str, Any], rust: dict[str, Any]) -> str | None:
    """Where two commit records (``CommitRecord.to_json()``) differ: the
    cycle, the PC, the word's instructions and the first differing field;
    ``None`` when they agree in every key, value and type."""
    if repr(python) == repr(rust):
        return None  # the same keys, values and types: half the cost of the walk below
    difference = first_difference(python, rust, "")
    if difference is None:
        return None
    path, mine, theirs = difference
    ops = "; ".join(f"{op['slot']} {op['mnemonic']}" for op in python["slots"]) or "no op"
    return (
        f"cycle {python['cycle']}, PC {python['pc_before']} ({ops}): record field "
        f"{path or '<record>'}: python {mine!r}, rust {theirs!r}"
    )


def first_difference(a: Any, b: Any, path: str) -> tuple[str, Any, Any] | None:
    """The first path at which *a* and *b* differ, with both values there."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return (f"{path} keys".strip(), sorted(a, key=str), sorted(b, key=str))
        for key in a:
            found = first_difference(a[key], b[key], f"{path}.{key}".lstrip("."))
            if found is not None:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        for index, (x, y) in enumerate(zip(a, b, strict=False)):
            found = first_difference(x, y, f"{path}[{index}]")
            if found is not None:
                return found
        return None if len(a) == len(b) else (f"{path} length", len(a), len(b))
    return None if a == b and type(a) is type(b) else (path, a, b)


# -- the state after the run -------------------------------------------------


def _compare_state(run: _Run, case: Case) -> None:
    """Every read of the API, after the run, on both models."""
    after = f"after {run.words} words"
    for what, call in _reads(run, case):
        if _both(run, call, f"{after}: {what}") is None:
            run.not_compared.append(what.split("(")[0])
    for method, (python, rust) in run.observed.items():
        difference = first_difference(python, rust, method)
        if difference is not None:
            path, mine, theirs = difference
            raise _Mismatch(f"{after}: {path}: python {mine!r}, rust {theirs!r}")


def _reads(run: _Run, case: Case) -> Iterator[tuple[str, Callable[[ReferenceModel], Any]]]:
    return state_reads(len(case.words), _xmem_ranges(run, case))


def state_reads(
    words: int, xmem: Iterable[tuple[int, int]]
) -> Iterator[tuple[str, Callable[[ReferenceModel], Any]]]:
    """Every read of the reference API that the state after a run is
    compared by, each as ``(what, call)``: the status, ``Stats``, the element
    format, the fault and arithmetic flags, each fault enable, the tables,
    the trace header, IMEM up to *words* (one past the program), every
    register, and the XMEM bytes and metadata of the *xmem* ranges
    (``(start, end)``, merged here)."""
    yield "status", lambda m: m.status
    yield "stats()", lambda m: m.stats()
    yield "element_format()", lambda m: m.element_format()
    yield "fault_flags()", lambda m: m.fault_flags()
    yield "arith_flags()", lambda m: m.arith_flags()
    for fault in FaultId:
        yield f"fault_enabled({fault.label})", lambda m, f=fault: m.fault_enabled(f)
    yield "tables()", lambda m: m.tables()
    yield "trace_header()", lambda m: m.trace_header()
    for pc in range(words + 1):
        yield f"read_imem({pc})", lambda m, p=pc: m.read_imem(p)
    for name, definition in REGISTER_DEFINITIONS.items():
        for index in range(definition["count"]):
            yield (
                f"read_register({name!r}, {index})",
                lambda m, n=name, i=index: m.read_register(n, i),
            )
    for start, end in _merged(xmem):
        yield f"read_xmem({start}, {end - start})", lambda m, s=start, e=end: m.read_xmem(s, e - s)
        for unit in range(start - start % _METADATA_UNIT, end, _METADATA_UNIT):
            yield f"read_xmem_metadata({unit})", lambda m, u=unit: m.read_xmem_metadata(u)


def _xmem_ranges(run: _Run, case: Case) -> Iterable[tuple[int, int]]:
    """The XMEM the host or the program wrote: the bytes worth comparing."""
    yield from run.xmem_ranges
    for call in case.inputs:
        if call.method == "write_xmem":
            address, data = call.args
            yield address, address + len(data)
        elif call.method == "write_xmem_metadata":
            yield call.args[0], call.args[0] + 1
    for method in ("observe_xmem_writes",):
        for observed in run.observed.get(method, ((), ()))[1]:
            address, size = observed
            yield address, address + size


def _merged(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


# -- what blocks a program ---------------------------------------------------

#: (Probe word, factory) -> the instruction it blocks on (``None``: ported).
_PROBES: dict[tuple[int, ModelFactory], str | None] = {}


def _instance_masks() -> list[int]:
    """One mask per slot instance: the bits of its opcode and operands."""
    masks: dict[tuple[str, int], int] = {}
    for spec in WORD_LAYOUT:
        key = (spec.slot.value, spec.instance)
        masks[key] = masks.get(key, 0) | (((1 << spec.bits) - 1) << spec.shift)
    return list(masks.values())


def rust_blockers(words: Iterable[int], rust: ModelFactory = rust_model) -> tuple[str, ...]:
    """Every instruction of *words* the Rust backend has not ported, as
    ``"<slot> <mnemonic>"``, sorted.

    Each slot instance of each word is loaded alone, in a word whose other
    slots hold NOP, into a new Rust model.
    """
    nop = assemble("NOP ;;")[0]
    found: set[str] = set()
    for word in set(words):
        for mask in _instance_masks():
            if word & mask == nop & mask:
                continue
            probe = (nop & ~mask) | (word & mask)
            if (probe, rust) not in _PROBES:
                _PROBES[probe, rust] = _probe(probe, rust)
            blocker = _PROBES[probe, rust]
            if blocker is not None:
                found.add(blocker)
    return tuple(sorted(found))


def _probe(word: int, rust: ModelFactory) -> str | None:
    try:
        rust(ElementFormat.NX8).load_program([word])
    except NotYetPortedError as error:
        return f"{error.slot} {error.mnemonic}"
    except ConfigurationError:
        return None
    return None


# -- text ----------------------------------------------------------------------


def _short(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    return repr(value)


def shown(result: tuple[str, Any]) -> str:
    """An :func:`outcome` for a message: ``returned ...`` or ``raised Type('...')``."""
    kind, value = result
    return f"returned {value!r}" if kind == "returned" else f"raised {kind}({value!r})"
