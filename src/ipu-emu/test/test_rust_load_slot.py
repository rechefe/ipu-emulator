"""The LOAD slot, XMEM and its metadata, the table set and the XMEM observers
on the Rust backend, against the Python one (#347).

Every test makes the same calls on both backends through ``ReferenceModel``
and requires the same results or errors (type and message), the same status
and statistics after each call, the same XMEM events reported to the
observers, and the same state at the end: every register, the XMEM rows the
test touched and their metadata. The Python backend is the reference.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu import geometry, host_access, xmem, xmem_access
from ipu_emu.reference import (
    ConfigurationError,
    NotYetPortedError,
    ReferenceModel,
)
from ipu_emu.rust_model import _native_constants
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import XMEM_BYTES
from ipu_isa.registers import REGISTER_DEFINITIONS

BACKENDS = ("python", "rust")

#: A model call, made on each backend in turn.
Call = Callable[[ReferenceModel], Any]

#: The XMEM ranges every test compares at its end: the rows the programs
#: below reach, in both formats.
_COMPARED = ((0, 4096), (512 * 100, 2048), ((16384 - 2) * 128, 256))


def _outcome(call: Call, model: ReferenceModel) -> tuple[str, Any]:
    try:
        result = call(model)
    except (ConfigurationError, NotYetPortedError) as error:
        return type(error).__name__, str(error)
    return "returned", result.to_json() if hasattr(result, "to_json") else result


def _state(model: ReferenceModel) -> dict[str, Any]:
    registers = {
        (name, index): model.read_register(name, index)
        for name, definition in REGISTER_DEFINITIONS.items()
        for index in range(definition["count"])
    }
    xmem = [model.read_xmem(address, size) for address, size in _COMPARED]
    metadata = [
        model.read_xmem_metadata(address)
        for start, size in _COMPARED
        for address in range(start, start + size, 128)
    ]
    return {
        "status": model.status,
        "stats": model.stats(),
        "fault_flags": model.fault_flags(),
        "registers": registers,
        "xmem": xmem,
        "metadata": metadata,
        "tables": model.tables(),
    }


def _observed(model: ReferenceModel) -> dict[str, list[Any]]:
    """Attach every XMEM observer; the lists they append to."""
    events: dict[str, list[Any]] = {"reads": [], "writes": [], "accesses": []}
    model.observe_xmem_reads(lambda address, size: events["reads"].append((address, size)))
    model.observe_xmem_writes(lambda address, size: events["writes"].append((address, size)))
    model.observe_xmem_accesses(events["accesses"].append)
    return events


def _same(
    *calls: Call, fmt: ElementFormat = ElementFormat.NX8, observe: bool = True
) -> tuple[ReferenceModel, dict[str, list[Any]]]:
    """Make each call on both backends; require the same outcomes, status,
    statistics, observed events and final state. Returns the Python model and
    the events its observers saw."""
    models = {name: ReferenceModel(fmt, backend=name) for name in BACKENDS}
    events = {name: _observed(model) for name, model in models.items() if observe}
    for call in calls:
        python, rust = (_outcome(call, models[name]) for name in BACKENDS)
        assert rust == python, call
        for name in ("status", "stats"):
            assert _read(models["rust"], name) == _read(models["python"], name), call
    assert _state(models["rust"]) == _state(models["python"])
    if observe:
        assert events["rust"] == events["python"]
    return models["python"], events.get("python", {})


def _read(model: ReferenceModel, name: str) -> Any:
    value = getattr(model, name)
    return value() if callable(value) else value


def _setup(call: Call) -> Call:
    """*call*, which must succeed: a refused setup step fails the test rather
    than passing as an outcome both backends share."""

    def made(model: ReferenceModel) -> Any:
        try:
            return call(model)
        except ConfigurationError as error:
            raise AssertionError(f"setup refused: {error}") from error

    return made


def _load(source: str) -> Call:
    return _setup(lambda model: model.load_program(assemble(source)))


def _run(model: ReferenceModel) -> Any:
    return model.run()


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _cr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("cr", value, index))


def _lr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("lr", value, index))


def _rows(first: int, count: int, row_bytes: int = 128) -> Call:
    """Distinct bytes in rows ``first ..``, and a metadata word per unit."""

    def write(model: ReferenceModel) -> None:
        start = first * row_bytes
        size = count * row_bytes
        model.write_xmem(start, bytes((start + i * 7) % 251 for i in range(size)))
        for unit in range(start, start + size, 128):
            model.write_xmem_metadata(unit, (unit // 128 * 0x1F3) & 0xFFFF)

    return _setup(write)


# -- the LOAD slot ---------------------------------------------------------------

LOADS = """\
SET LR1 CR5;;
LD.MULT R0 LR0 CR3;;
LD.MULT R1 LR1 CR3;;
LD.MULT.CYCLIC LR0 CR3 LR2;;
LD.MULT.CYCLIC LR1 CR3 LR3;;
LD.MASK LR1 CR3;;
HALT;;
"""


@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
def test_every_load_runs_identically(fmt):
    row_bytes = 128 if fmt is ElementFormat.NX8 else 512
    model, events = _same(
        _rows(0, 8, row_bytes),
        _cr(3, 2),
        _cr(5, 3),
        _lr(2, 128),
        _lr(3, 384),
        _load(LOADS),
        _run,
        fmt=fmt,
    )
    assert model.status.fault is None
    assert len(events["accesses"]) == 5
    assert [size for _, size in events["reads"]] == [row_bytes] * 4 + [128]
    # R0 holds row CR3 + LR0 = 2 and R1 row CR3 + LR1 = 5 (in the FP32 bank
    # in FP32 mode); in NX8 mode each with its unit's metadata word.
    nx8 = fmt is ElementFormat.NX8
    for index, row in ((0, 2), (1, 5)):
        loaded = model.read_register("r" if nx8 else "r_wide_debug", index)
        assert loaded == model.read_xmem(row * row_bytes, row_bytes)
        word = model.read_xmem_metadata(row * row_bytes) if nx8 else 0
        assert model.read_register("r_meta", index) == word.to_bytes(2, "little")


@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
def test_every_load_steps_identically(fmt):
    row_bytes = 128 if fmt is ElementFormat.NX8 else 512
    _same(
        _rows(0, 8, row_bytes),
        _cr(3, 1),
        _cr(5, 4),
        _lr(3, 256),
        _load(LOADS),
        *[_step] * 7,
        fmt=fmt,
    )


def test_a_load_reads_the_lr_the_same_word_wrote():
    _same(_rows(0, 8), _load("SET LR0 CR4; LD.MULT R1 LR0 CR3;;\nHALT;;"), _cr(4, 5), _run)


def test_a_load_through_a_bound_table_set_runs_identically():
    tables = {0: (4, 4), 3: (16382, 2)}
    _same(
        _rows(0, 8),
        _rows(16382, 2),
        lambda m: m.bind_tables(tables),
        _cr(3, 3),
        _lr(0, 1),
        _load("LD.MULT R0 LR0 CR3;;\nLD.MASK LR0 CR4;;\nHALT;;"),
        _run,
        lambda m: m.table_row(3, 1),
        lambda m: m.bind_tables(None),
        lambda m: m.table_row(3, 1),
    )


# -- faults ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "presets", "fault", "lrs"),
    [
        # F-6: past the NX8 rows, with an LR the same word wrote (undone).
        ("SET LR0 CR4; LD.MULT R0 LR0 CR3;;", [_cr(4, 16384)], FaultId.F6, (0, 0)),
        ("LD.MASK LR0 CR3;;", [_cr(3, 0xFFFF_FFFF), _lr(0, 1)], FaultId.F6, (1, 0)),
        ("LD.MULT.CYCLIC LR0 CR3 LR1;;", [_cr(3, 16383), _lr(0, 1)], FaultId.F6, (1, 0)),
        # F-4 before F-6, and F-4 alone.
        ("LD.MULT.CYCLIC LR0 CR3 LR1;;", [_cr(3, 16384), _lr(1, 64)], FaultId.F4, (0, 64)),
        ("SET LR1 CR5; LD.MULT.CYCLIC LR0 CR3 LR1;;", [_cr(5, 512)], FaultId.F4, (0, 0)),
        ("LD.MULT.CYCLIC LR0 CR3 LR1;;", [_lr(1, 0xFFFF_FF80)], FaultId.F4, (0, 0xFFFF_FF80)),
    ],
)
def test_a_load_outside_xmem_or_off_a_slot_faults_identically(source, presets, fault, lrs):
    model, events = _same(
        _rows(0, 2), *presets, _load(f"INC LR5 1;;\n{source}\nHALT;;"), _run, _step
    )
    assert (model.status.fault, model.status.pc) == (fault, 1)
    # The word before ran; the faulting word wrote nothing: LR0 and LR1 keep
    # their presets and no row was loaded.
    assert model.read_register("lr", 5) == 1
    assert (model.read_register("lr", 0), model.read_register("lr", 1)) == lrs
    assert model.read_register("r", 0) == bytes(128)
    assert model.read_register("r_mask", 0) == bytes([0xFF]) * 128
    assert events["accesses"] == events["reads"] == []


def test_a_load_past_xmem_in_fp32_mode_faults_identically():
    rows = XMEM_BYTES // 512
    program = _load("LD.MULT R0 LR0 CR3;;\nHALT;;")
    past, _ = _same(_cr(3, rows - 1), _lr(0, 1), program, _step, fmt=ElementFormat.FP32)
    last, _ = _same(_cr(3, rows - 1), program, _run, fmt=ElementFormat.FP32)
    assert (past.status.fault, last.status.fault) == (FaultId.F6, None)


@pytest.mark.parametrize("presets", [[_cr(3, 7)], [_cr(3, 0), _lr(0, 4)]])
def test_a_load_outside_its_table_faults_identically(presets):
    model, _ = _same(
        lambda m: m.bind_tables({0: (0, 4)}),
        *presets,
        _load("LD.MULT R0 LR0 CR3;;\nHALT;;"),
        _run,
        lambda m: m.table_row(7, 0),
        lambda m: m.table_row(0, 4),
    )
    assert model.status.fault is FaultId.F6


# -- the host's XMEM access --------------------------------------------------------

#: Host calls whose address, size or table entry is not an int.
_NOT_INTS = (
    lambda m: m.read_xmem(1.0, 4),
    lambda m: m.read_xmem(0, 4.0),
    lambda m: m.read_xmem("0", 4),
    lambda m: m.write_xmem(2.5, b"a"),
    lambda m: m.read_xmem_metadata(128.0),
    lambda m: m.write_xmem_metadata(128.0, 1),
    lambda m: m.bind_tables({0: (0.0, 1)}),
    lambda m: m.bind_tables({0: (0, 1.5)}),
    lambda m: m.bind_tables({1.0: (0, 1)}),
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("call", _NOT_INTS)
def test_an_address_that_is_not_an_int_is_a_configuration_error(call, backend):
    with pytest.raises(ConfigurationError, match="int"):
        call(ReferenceModel(backend=backend))


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.read_xmem(XMEM_BYTES - 4, 8),
        lambda m: m.read_xmem(-1, 4),
        lambda m: m.read_xmem(0, -1),
        lambda m: m.read_xmem(XMEM_BYTES - 4, 4),
        lambda m: m.write_xmem(XMEM_BYTES - 2, b"abcd"),
        lambda m: m.write_xmem(-5, b"a"),
        lambda m: m.write_xmem(1 << 70, b"a"),
        lambda m: m.write_xmem(77, b""),
        lambda m: m.write_xmem(65530, bytearray(range(20))),
        lambda m: m.write_xmem(3, memoryview(b"xyz")),
        lambda m: m.write_xmem(5, [1, 2, 3]),
        lambda m: m.read_xmem_metadata(64),
        lambda m: m.read_xmem_metadata(XMEM_BYTES),
        lambda m: m.read_xmem_metadata(-128),
        lambda m: m.write_xmem_metadata(130, 1),
        lambda m: m.write_xmem_metadata(XMEM_BYTES, 1),
        lambda m: m.write_xmem_metadata(128, 1 << 16),
        lambda m: m.write_xmem_metadata(128, -1),
        lambda m: m.write_xmem_metadata(128, True),
        lambda m: m.write_xmem_metadata(128, 0xFFFF),
        lambda m: m.write_xmem_metadata(XMEM_BYTES - 128, 9),
        lambda m: m.bind_tables({16: (0, 1)}),
        lambda m: m.bind_tables({0: (16380, 8)}),
        lambda m: m.bind_tables({0: (0, 0)}),
        lambda m: m.read_xmem(True, 4),
        *_NOT_INTS,
    ],
)
def test_a_host_access_is_done_or_refused_identically(call):
    _same(call, lambda m: m.read_xmem(0, 256), lambda m: m.read_xmem(65520, 32))


def test_the_host_writes_only_while_halted_identically():
    model, events = _same(
        _load("LD.MASK LR0 CR3;;\nLD.MASK LR0 CR15;;\nHALT;;"),
        _cr(15, 1 << 20),
        _run,
        lambda m: m.write_xmem(0, b"a"),
        lambda m: m.write_xmem_metadata(0, 1),
        lambda m: m.bind_tables(None),
        lambda m: m.read_xmem(0, 4),
    )
    # The run faulted F-6 on CR15's row: every write was refused.
    assert model.status.fault is FaultId.F6
    with pytest.raises(ConfigurationError, match="only while the model is halted"):
        model.write_xmem(0, b"a")
    assert (model.read_xmem(0, 1), model.read_xmem_metadata(0)) == (b"\0", 0)
    assert events["writes"] == []


def test_reset_clears_xmem_and_the_tables_identically():
    _same(
        _rows(0, 2),
        lambda m: m.bind_tables({1: (0, 2)}),
        lambda m: m.reset(ElementFormat.FP32),
        lambda m: m.read_xmem(0, 256),
        lambda m: m.read_xmem_metadata(128),
    )


# -- observers -------------------------------------------------------------------


def test_observers_attached_mid_program_count_words_identically():
    late: dict[str, dict[str, list[Any]]] = {}

    def attach(model: ReferenceModel) -> None:
        late[model.backend] = _observed(model)  # a second set, from word 2 on

    _same(
        _rows(0, 4),
        _load("NOP;;\nLD.MULT R0 LR0 CR3;;\nLD.MASK LR0 CR3;;\nLD.MULT R1 LR0 CR3;;\nHALT;;"),
        _step,
        _step,
        attach,
        _run,
    )
    assert late["rust"] == late["python"]
    accesses = late["python"]["accesses"]
    assert [(a.cycle, a.pc, a.mnemonic) for a in accesses] == [(0, 2, "LD.MASK"), (1, 3, "LD.MULT")]


def test_an_observer_attached_by_a_callback_hears_only_later_words_identically():
    seen: dict[str, list[tuple[int, str]]] = {name: [] for name in BACKENDS}

    def program(model: ReferenceModel) -> None:
        later = seen[model.backend]

        def first(access: Any) -> None:
            if access.cycle == 0:
                model.observe_xmem_accesses(lambda a: later.append((a.cycle, a.mnemonic)))

        model.observe_xmem_accesses(first)
        model.load_program(
            assemble("LD.MULT R0 LR0 CR3;;\nLD.MASK LR0 CR3;;\nLD.MULT R1 LR0 CR3;;\nHALT;;")
        )
        model.run()

    _same(program, observe=False)
    assert seen["rust"] == seen["python"] == [(0, "LD.MASK"), (1, "LD.MULT")]


class _CountRuns:
    """The extension model, counting its ``run_more`` calls."""

    def __init__(self, native: Any) -> None:
        self._native = native
        self.runs = 0

    def run_more(self, *args: Any) -> Any:
        self.runs += 1
        return self._native.run_more(*args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)


class _Records:
    """A trace that keeps the records' JSON."""

    def __init__(self) -> None:
        self.records: list[Any] = []

    def write(self, record: Any) -> None:
        self.records.append(record.to_json())


@pytest.mark.parametrize("max_cycles", [None, 7])
def test_a_run_delivers_its_events_in_parts_identically(max_cycles):
    """A run goes a chunk of words at a time in Rust and delivers each
    chunk's events after it: the same events, records and results."""
    source = "LD.MULT R0 LR0 CR3;;\nLD.MASK LR0 CR3;;\n" * 6 + "HALT;;"
    events: dict[str, dict[str, list[Any]]] = {}
    traces = {name: _Records() for name in BACKENDS}
    counted = {}

    def program(model: ReferenceModel) -> Any:
        if model.backend == "rust":
            backend = model._model  # the private hook: a chunk is two words
            backend._chunk_words = 2
            counted["runs"] = backend._native = _CountRuns(backend._native)
        events[model.backend] = _observed(model)
        model.load_program(assemble(source))
        return model.run(max_cycles, trace=traces[model.backend])

    _same(program, observe=False)
    assert events["rust"] == events["python"]
    assert traces["rust"].records == traces["python"].records
    words = 12 if max_cycles is None else max_cycles
    assert [a.cycle for a in events["python"]["accesses"]] == list(range(words))
    assert len(events["python"]["reads"]) == words
    # A chunk of two words, then the last (the HALT word, or the F-9 fault).
    assert counted["runs"].runs == words // 2 + 1


def test_a_detached_observer_hears_nothing_identically():
    seen: dict[str, list[Any]] = {name: [] for name in BACKENDS}

    def program(model: ReferenceModel) -> None:
        name = model.backend
        detach = model.observe_xmem_accesses(seen[name].append)
        model.load_program(assemble("LD.MASK LR0 CR3;;\nLD.MASK LR0 CR3;;\nHALT;;"))
        model.step()
        detach()
        model.run()

    _same(program, observe=False)
    assert seen["rust"] == seen["python"]
    assert len(seen["python"]) == 1


def test_the_emulator_constants_rust_holds_by_hand_are_pythons():
    assert _native_constants() == {
        "EIGHT_BIT_ROWS": geometry.EIGHT_BIT_ROWS,
        "WIDE_SUFFIX": geometry._WIDE_SUFFIX,
        "TABLE_IDS": host_access.TABLE_IDS,
        "ADDRESS_OPERANDS": list(xmem_access.ADDRESS_OPERANDS),
        "METADATA_UNIT_BYTES": xmem.METADATA_UNIT_BYTES,
        "PAGE_BYTES": xmem.PAGE_BYTES,
    }
