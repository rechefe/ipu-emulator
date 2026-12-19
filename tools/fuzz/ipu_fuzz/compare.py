"""Run one fuzz case on two backends in lock step and find the first difference.

Everything goes through the reference API (``ipu_emu.reference``), bit for bit
(D2, D11): each step's commit record, or the API error it raises (type and
message); the status after each step; the statistics at the end; and, where
both backends have ported the host's register and XMEM access, the presets
and the final registers and written XMEM. A float is compared by its bits
(``float.hex``); nothing has a tolerance.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from operator import methodcaller
from typing import Any, Protocol

from ipu_emu.reference import (
    ConfigurationError,
    EmulatorError,
    NotYetPortedError,
    RegisterIndexError,
    RunState,
    Stats,
    Status,
)
from ipu_fuzz.case import FuzzCase
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.registers import REGISTER_DEFINITIONS

#: The most words one case runs: past it the case stops, with no verdict on
#: what would come next (a loop, once branches are ported).
CASE_CYCLE_LIMIT = 4 * INST_MEM_WORDS

#: How a case ends, for :attr:`CaseResult.ending` and a report's counts.
ENDINGS = ("halt", "fault", "raised", "limit", "diverged")


class FuzzModel(Protocol):
    """The part of :class:`~ipu_emu.reference.ReferenceModel` the fuzzer calls."""

    def load_program(self, words: list[int]) -> None: ...
    def step(self) -> Any: ...
    @property
    def status(self) -> Status: ...
    def stats(self) -> Stats: ...
    def read_register(self, name: str, index: int = 0) -> int | bytes: ...
    def write_register(self, name: str, value: int | bytes, index: int = 0) -> None: ...
    def read_xmem(self, address: int, size: int) -> bytes: ...
    def write_xmem(self, address: int, data: bytes) -> None: ...


#: Makes a model that starts in an element format.
ModelFactory = Callable[[ElementFormat], FuzzModel]


@dataclass(frozen=True)
class Capabilities:
    """What both backends have ported beyond running a program.

    Attributes:
        presets: The host's register and XMEM writes: presets are written.
        final_state: The host's register and XMEM reads: the final state is
            compared.
    """

    presets: bool
    final_state: bool

    def compared(self) -> str:
        """What a case compares, for a report."""
        parts = ["load_program", "every step's commit record or error", "status", "stats"]
        if self.presets:
            parts.append("register and XMEM presets")
        if self.final_state:
            parts.append("final registers and written XMEM")
        missing = [
            name
            for name, on in (("presets", self.presets), ("final state", self.final_state))
            if not on
        ]
        note = f" (not yet ported to both: {', '.join(missing)})" if missing else ""
        return ", ".join(parts) + note


def _works(
    factories: tuple[ModelFactory, ...], fmt: ElementFormat, use: Callable[..., Any]
) -> bool:
    for factory in factories:
        try:
            use(factory(fmt))
        except NotYetPortedError:
            return False
    return True


def probe_capabilities(expected: ModelFactory, other: ModelFactory) -> Capabilities:
    """What both backends can do, tried on fresh models."""
    both = (expected, other)
    fmt = ElementFormat.NX8

    def write(model: FuzzModel) -> None:
        model.write_register("lr", 0, 0)
        model.write_xmem(0, b"\0")

    def read(model: FuzzModel) -> None:
        model.read_register("lr", 0)
        model.read_xmem(0, 1)

    return Capabilities(_works(both, fmt, write), _works(both, fmt, read))


@dataclass(frozen=True)
class Divergence:
    """The first difference between the two backends.

    Attributes:
        phase: ``setup`` (presets), ``load``, ``step``, ``status``, ``stats`` or ``state``.
        cycle: The step's word number (``step`` and ``status``); else ``None``.
        field: Where in the compared value, as a path (``record.pc_after``).
        expected: The Python backend's value there.
        other: The other backend's value there.
    """

    phase: str
    cycle: int | None
    field: str
    expected: Any
    other: Any

    def __str__(self) -> str:
        at = "" if self.cycle is None else f" at cycle {self.cycle}"
        return (
            f"first difference{at} ({self.phase}), field {self.field}: "
            f"python={self.expected!r} other={self.other!r}"
        )


@dataclass(frozen=True)
class CaseResult:
    """What running one case found.

    Attributes:
        cycles: The words both backends ran and were compared on.
        divergence: The first difference, or ``None``.
        ending: How the case ended (one of :data:`ENDINGS`): a HALT word, a
            fault, the same ``ConfigurationError`` from both (``raised``: a
            load or a step the API refused), the case's word limit, or the
            first difference.
        retired: How many times each instruction (``slot MNEMONIC``) was in
            a word that retired.
    """

    cycles: int
    divergence: Divergence | None
    ending: str
    retired: Mapping[str, int] = field(default_factory=dict, compare=False)


def plain(value: Any) -> Any:
    """``value`` as nested dicts, lists, ints and strings: a dataclass by its
    fields (and type name), an enum by its value, a float by its bits."""
    if value is None or type(value) in (int, str, bool):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {"type": type(value).__name__, **fields}
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, bytes | bytearray):
        return bytes(value).hex()
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | frozenset | set):
        items = sorted(value, key=repr) if isinstance(value, frozenset | set) else value
        return [plain(v) for v in items]
    return value


def _call(use: Callable[[], Any], running: bool = False) -> dict[str, Any]:
    """What a reference-API call gave: its value, or the error it raised.

    Only the API's documented errors are compared behaviour:
    ``ConfigurationError`` (the host's call refused, or a word's invalid CR
    content), ``EmulatorError`` itself (a word the ISA leaves undefined, an
    ``ACC.STRIDE`` past the end of R_ACC) and ``RegisterIndexError`` (an
    operand that names no register, an ``ACC.RESHAPE`` mask code past the
    LRs), as the reference API's ``step()`` and ``run()`` document them, and,
    when ``running`` (a ``step()``), ``OverflowError`` (an ``ACTIVATE.EXACT``
    result outside FP32's range, documented since 2.6.0). An
    ``OverflowError`` from the host's setup or ``load_program`` propagates.
    Anything else, any other ``EmulatorError`` subclass included
    (``NotYetPortedError``: the pool or the capability probe let an unported
    call through; ``EmulatorFault``, ``UndeclaredRead``), is a bug in a
    backend or in the fuzzer: it propagates, so that the same bug in both can
    never read as agreement.
    """
    try:
        return {"value": plain(use())}
    except ConfigurationError as error:
        return {"raised": type(error).__name__, "message": str(error)}
    except OverflowError as error:
        if not running:
            raise
        return {"raised": type(error).__name__, "message": str(error)}
    except EmulatorError as error:
        if type(error) not in (EmulatorError, RegisterIndexError):
            raise
        return {"raised": type(error).__name__, "message": str(error)}


def first_difference(a: Any, b: Any, path: str) -> tuple[str, Any, Any] | None:
    """The first place ``a`` and ``b`` (``plain`` values) differ, or ``None``."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in list(a) + [k for k in b if k not in a]:
            if key not in a or key not in b:
                return f"{path}.{key}", a.get(key, "<absent>"), b.get(key, "<absent>")
            found = first_difference(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        for index, (x, y) in enumerate(zip(a, b, strict=False)):
            found = first_difference(x, y, f"{path}[{index}]")
            if found:
                return found
        if len(a) != len(b):
            return f"{path}.length", len(a), len(b)
        return None
    return None if a == b else (path, a, b)


class _Pair:
    """Two models, called alike; the first difference ends the case."""

    def __init__(self, expected: FuzzModel, other: FuzzModel) -> None:
        self.models = (expected, other)

    def same(
        self, phase: str, cycle: int | None, name: str, use: Callable[[FuzzModel], Any]
    ) -> tuple[dict[str, Any], Divergence | None]:
        running = phase == "step"
        a, b = (_call(functools.partial(use, model), running) for model in self.models)
        found = first_difference(a, b, name)
        if found is None:
            return a, None
        path, x, y = found
        path = name + path.removeprefix(f"{name}.value")  # a value's fields, not "value"
        return a, Divergence(phase, cycle, path, x, y)


def _setup(pair: _Pair, case: FuzzCase) -> Iterator[Divergence | None]:
    for r in case.registers:
        name = f"write_register({r.bank}, {r.index})"
        use = methodcaller("write_register", r.bank, r.value, r.index)
        yield pair.same("setup", None, name, use)[1]
    for x in case.xmem:
        name = f"write_xmem(0x{x.address:x})"
        yield pair.same("setup", None, name, methodcaller("write_xmem", x.address, x.data))[1]


def _final_state(pair: _Pair, ranges: list[tuple[int, int]]) -> Iterator[Divergence | None]:
    for bank, info in REGISTER_DEFINITIONS.items():
        for index in range(int(info.get("count", 1))):
            name = f"register.{bank}[{index}]"
            yield pair.same("state", None, name, methodcaller("read_register", bank, index))[1]
    for address, size in ranges:
        name = f"xmem[0x{address:x}:+{size}]"
        yield pair.same("state", None, name, methodcaller("read_xmem", address, size))[1]


def _run(pair: _Pair, limit: int) -> tuple[CaseResult, list[Any]]:
    """Steps both models to a stop; (words run, first difference, ending), records."""
    records: list[Any] = []
    for cycle in range(limit):
        got, found = pair.same("step", cycle, "record", lambda m: m.step())
        if found:
            return CaseResult(cycle + 1, found, "diverged"), records
        if "raised" in got:
            return CaseResult(cycle + 1, None, "raised"), records
        records.append(got["value"])
        status, found = pair.same("status", cycle, "status", lambda m: m.status)
        if found:
            return CaseResult(cycle + 1, found, "diverged"), records
        state = status["value"]["state"]
        if state != RunState.RUNNING.value:
            ending = "fault" if state == RunState.FAULTED.value else "halt"
            return CaseResult(cycle + 1, None, ending), records
    return CaseResult(limit, None, "limit"), records


def compare_case(
    case: FuzzCase,
    expected: ModelFactory,
    other: ModelFactory,
    capabilities: Capabilities,
    limit: int = CASE_CYCLE_LIMIT,
) -> CaseResult:
    """Run ``case`` on both backends and compare them.

    Args:
        case: The case.
        expected: Makes the Python backend's model.
        other: Makes the backend under test's model.
        capabilities: What both have ported (``probe_capabilities``).
        limit: The most words to run.

    Returns:
        The words compared and the first difference.
    """
    pair = _Pair(expected(case.fmt), other(case.fmt))
    if capabilities.presets:  # else the listing marks them "not applied" (FuzzCase.listing)
        for found in _setup(pair, case):
            if found:
                return CaseResult(0, found, "diverged")
    words = case.words()
    loaded, found = pair.same("load", None, "load_program", lambda m: m.load_program(words))
    if found:
        return CaseResult(0, found, "diverged")
    if "raised" in loaded:
        return CaseResult(0, None, "raised")
    result, records = _run(pair, limit)
    if result.divergence is not None:
        return result
    found = pair.same("stats", None, "stats", lambda m: m.stats())[1]
    if found is None and capabilities.final_state:
        ranges = [(x.address, len(x.data)) for x in case.xmem]
        ranges += [
            (w["address"], len(w["data"]) // 2) for r in records for w in r.get("xmem_writes", [])
        ]
        found = next((d for d in _final_state(pair, ranges) if d), None)
    if found:
        return dataclasses.replace(result, divergence=found, ending="diverged")
    return dataclasses.replace(result, retired=_retired(case, records))


def _retired(case: FuzzCase, records: list[Any]) -> dict[str, int]:
    """How many times each of *case*'s instructions was in a word that
    retired: every outcome but ``fault`` (a ``halt`` word retires too). The
    ops come from the case's program, not the record, whose ``slots`` leave
    out the BREAK slot of a ``step()`` (Q39: it is not evaluated)."""
    return dict(
        Counter(
            f"{op.slot.value} {op.mnemonic}"
            for record in records
            if record["outcome"] != "fault" and record["pc_before"] < len(case.program)
            for op in case.program[record["pc_before"]]
        )
    )
