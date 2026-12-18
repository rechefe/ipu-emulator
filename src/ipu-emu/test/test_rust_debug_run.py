"""``debug_run`` on the Rust backend against the Python one (#351).

Each test runs the same program with the same scripted debugger on both
backends and requires the same log: every access the run makes to its
``RunControl`` (reads of the breakpoints and run target, each stop report and
the end report), every callback's arguments and what the model reads there,
the outcome of each host call the script makes at a stop (refusals included),
the ``RunResult``, and the state after the run and after the calls that
follow it. The Python backend is the reference: no expected value here comes
from the Rust side.
"""

from __future__ import annotations

import _thread
import gc
import sys
import threading
import tracemalloc
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import EmulatorError, EmulatorFault
from ipu_emu.reference import (
    AliasProfile,
    DebugAction,
    NotYetPortedError,
    ReferenceModel,
    RunControl,
)
from ipu_isa.codec.word import DecodedWord, opcode_field
from ipu_isa.faults import FaultId
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.slots import Slot
from ipu_isa.view import isa

AT_STOP = "refused at a debug_run stop: return from the callback first"

CONTINUE, STEP, QUIT = DebugAction.CONTINUE, DebugAction.STEP, DebugAction.QUIT

#: A host call made at a stop: (model, control) -> anything.
HostCall = Callable[[ReferenceModel, RunControl], Any]

#: The most stops a scripted run makes before it quits.
_MAX_STOPS = 60

#: A loop of five iterations with a BREAK.IFEQ in it, then a BREAK.
LOOP = """SET LR2 CR6 ;;
loop:
INC LR0 1 ;;
BLT.S LR0 LR2 loop ; BREAK.IFEQ LR0 3 ;;
INC LR1 1 ; BREAK ;;
INC LR3 2 ;;
HALT ;;"""

#: Straight-line words, no BREAK.
LINE = "INC LR0 1 ;;\nINC LR1 1 ;;\nINC LR2 1 ;;\nINC LR3 1 ;;\nINC LR4 1 ;;\nHALT ;;"


class _Recorder(RunControl):
    """A ``RunControl`` that logs every access a run makes to it."""

    def __init__(self, log: list[Any]) -> None:
        super().__init__()
        self.log = log

    @property
    def breakpoints(self) -> frozenset[int]:
        self.log.append(("breakpoints", sorted(super().breakpoints)))
        return super().breakpoints

    @property
    def run_target(self) -> int | None:
        self.log.append(("run_target", super().run_target))
        return super().run_target

    def report_stop(self, reason, last_completed_pc, last_completed_instruction) -> None:
        word = None if last_completed_instruction is None else dict(last_completed_instruction)
        self.log.append(("report_stop", reason, last_completed_pc, word))
        super().report_stop(reason, last_completed_pc, last_completed_instruction)

    def report_end(self, last_completed_pc, last_completed_instruction) -> None:
        word = None if last_completed_instruction is None else dict(last_completed_instruction)
        self.log.append(("report_end", last_completed_pc, word))
        super().report_end(last_completed_pc, last_completed_instruction)


@dataclass
class Stop:
    """What the scripted debugger does at one stop: *calls*, then *action*."""

    action: Any = CONTINUE
    calls: Sequence[HostCall] = ()


@dataclass
class Script:
    """A debug run: the program, its presets, the run's arguments, the stops
    in order (``CONTINUE`` once they run out) and the calls after the run."""

    program: str | list[int]
    stops: Sequence[Stop] = ()
    breakpoints: Sequence[int] = ()
    break_on_entry: bool = False
    max_cycles: int | None = None
    presets: Sequence[Callable[[ReferenceModel], Any]] = ()
    after: Sequence[Callable[[ReferenceModel], Any]] = ()
    runs: int = 1
    log: list[Any] = field(default_factory=list)


def _outcome(call: Callable[[], Any]) -> tuple[str, Any]:
    try:
        return "returned", call()
    except EmulatorError as error:
        return type(error).__name__, str(error)


def _view(model: ReferenceModel) -> dict[str, Any]:
    """Everything a debugger reads at a stop, and after the run."""
    return {
        "status": model.status,
        "stats": model.stats(),
        "lr": [model.read_register("lr", index) for index in range(16)],
        "cr": [model.read_register("cr", index) for index in range(8)],
        "fault_flags": sorted(f.value for f in model.fault_flags()),
        "trace_header": model.trace_header(),
    }


def _debug(script: Script, backend: str) -> list[Any]:
    """Run *script* on *backend*; its log."""
    log: list[Any] = []
    model = ReferenceModel(backend=backend)
    program = script.program
    words = assemble(program) if isinstance(program, str) else program
    for preset in script.presets:
        log.append(("preset", _outcome(lambda p=preset: p(model))))
    log.append(("load", _outcome(lambda: model.load_program(words))))
    control = _Recorder(log)
    control.set_breakpoints(script.breakpoints)
    stops = iter(script.stops)

    def callback(at: ReferenceModel, cycles: int) -> Any:
        assert at is model
        log.append(("callback", cycles, _view(at)))
        if sum(entry[0] == "callback" for entry in log) > _MAX_STOPS:
            return QUIT
        stop = next(stops, Stop())
        for call in stop.calls:
            log.append(("call", _outcome(lambda c=call: c(at, control))))
        if isinstance(stop.action, BaseException):
            raise stop.action
        return stop.action

    for _ in range(script.runs):
        result = _outcome(
            lambda: model.debug_run(
                callback,
                script.break_on_entry,
                max_cycles=script.max_cycles,
                control=control,
            )
        )
        log.append(("result", result, _view(model)))
    for after in script.after:
        log.append(("after", _outcome(lambda a=after: a(model)), _view(model)))
    return log


def _same(script: Script) -> list[Any]:
    """Run *script* on both backends; require the same log. Returns it."""
    python = _debug(script, "python")
    rust = _debug(script, "rust")
    for index, (expected, got) in enumerate(zip(python, rust, strict=False)):
        assert got == expected, f"entry {index}"
    assert len(rust) == len(python)
    return python


def _stops(log: list[Any]) -> list[str]:
    return [entry[1] for entry in log if entry[0] == "report_stop"]


def _result(log: list[Any]) -> Any:
    return [entry for entry in log if entry[0] == "result"][-1][1]


def _cr(value: int, index: int) -> Callable[[ReferenceModel], Any]:
    return lambda model: model.write_register("cr", value, index)


_LOOP_CRS = [_cr(5, 6)]


def _write_lr(value: int, index: int) -> HostCall:
    return lambda model, control: model.write_register("lr", value, index)


def _write_pc(pc: int) -> HostCall:
    return lambda model, control: model.write_pc(pc)


def _step(model: ReferenceModel) -> Any:
    record = model.step()
    return record.to_json()


def _run(model: ReferenceModel) -> Any:
    return model.run()


# -- stops ---------------------------------------------------------------------


def test_breakpoints_and_break_slots_stop_identically():
    log = _same(Script(LOOP, breakpoints=[1, 4], presets=_LOOP_CRS, after=[_step]))
    assert "BREAK instruction" in _stops(log)
    assert _result(log)[1].status.state.value == "halted"


def test_a_breakpoint_and_a_break_slot_at_once_make_one_stop_identically():
    log = _same(Script(LOOP, breakpoints=[2, 3], presets=_LOOP_CRS))
    assert "breakpoint, BREAK instruction" in _stops(log)


def test_entry_and_steps_stop_identically():
    script = Script(LINE, break_on_entry=True, stops=[Stop(STEP)] * 3 + [Stop(CONTINUE)])
    log = _same(script)
    assert _stops(log)[:2] == ["entry", "step"]


def test_a_run_target_set_at_a_stop_is_honoured_once_identically():
    target = Stop(calls=[lambda model, control: control.set_run_target(4)])
    log = _same(Script(LINE, break_on_entry=True, stops=[target]))
    assert _stops(log) == ["entry", "run target"]


def test_breakpoints_changed_at_a_stop_are_read_after_the_callback_identically():
    add = Stop(calls=[lambda model, control: control.add_breakpoint(3)])
    clear = Stop(calls=[lambda model, control: control.clear_breakpoints()])
    _same(Script(LINE, breakpoints=[1], stops=[add, clear]))


def test_breakpoints_of_any_value_are_compared_as_python_compares_them():
    _same(Script(LINE, breakpoints=[True, 3.0, -1, 2.5, 1 << 40, INST_MEM_WORDS + 5]))


def test_a_callback_that_returns_no_action_continues_identically():
    _same(Script(LINE, breakpoints=[1, 2], stops=[Stop(None), Stop("not an action")]))


def test_a_second_debug_run_reports_from_the_first_ones_end_identically():
    _same(Script(LOOP, breakpoints=[2], presets=_LOOP_CRS, stops=[Stop(QUIT)] * 2, runs=3))


# -- host writes at a stop -----------------------------------------------------


def test_register_writes_at_a_stop_reach_the_paused_word_identically():
    stop = Stop(calls=[_write_lr(2, 0), _write_lr(7, 2), lambda m, c: m.read_register("lr", 0)])
    _same(Script(LOOP, breakpoints=[1], presets=_LOOP_CRS, stops=[stop, stop]))


def test_a_pc_written_at_a_stop_runs_that_word_once_identically():
    jump = Stop(STEP, calls=[_write_pc(4)])
    _same(Script(LINE, breakpoints=[1, 4], stops=[jump]))


def test_a_cr_write_and_a_vector_write_at_a_stop_identically():
    stop = Stop(
        calls=[
            lambda m, c: m.write_register("cr", 0x1234, 3),
            lambda m, c: m.write_register_bytes("r", 0, b"\x01\x02"),
            lambda m, c: m.read_register("r", 0)[:4],
        ]
    )
    _same(Script(LINE, break_on_entry=True, stops=[stop]))


#: Three words that read XMEM row 0 (CR3 and LR0 are 0), then HALT.
LOADS = "LD.MASK LR0 CR3 ;;\n" * 3 + "HALT ;;"


def test_xmem_host_calls_and_observers_at_a_stop_identically():
    seen: dict[str, list[Any]] = {}

    def observe(model: ReferenceModel) -> None:
        events = seen.setdefault(model.backend, [])
        model.observe_xmem_reads(lambda address, size: events.append(("read", address, size)))
        model.observe_xmem_writes(lambda address, size: events.append(("write", address, size)))
        model.observe_xmem_accesses(lambda access: events.append(("access", access)))

    stop = Stop(
        calls=[
            lambda m, c: m.write_xmem(256, b"\x05" * 4),
            lambda m, c: m.read_xmem(256, 4),
            lambda m, c: m.write_xmem_metadata(0, 3),
            lambda m, c: m.read_xmem_metadata(0),
            # The events of the words before the stop are delivered by now.
            lambda m, c: len(seen[m.backend]),
        ]
    )
    log = _same(Script(LOADS, breakpoints=[1, 2], presets=[observe], stops=[stop, stop]))
    assert seen["rust"] == seen["python"]
    calls = [entry[1] for entry in log if entry[0] == "call"]
    assert calls[4] == ("returned", 3) and calls[9] == ("returned", 6)
    assert [event[0] for event in seen["python"]].count("access") == 3


#: A call of every method a callback may not make, with the message it gets.
REFUSED_AT_A_STOP: dict[str, HostCall] = {
    "reset": lambda m, c: m.reset(m.element_format()),
    "reset_bad_format": lambda m, c: m.reset("no format"),
    "load_program": lambda m, c: m.load_program(assemble("HALT ;;")),
    "load_program_bad": lambda m, c: m.load_program(b"\x01"),
    "set_fault_enable": lambda m, c: m.set_fault_enable(FaultId.F1, False),
    "step": lambda m, c: m.step(),
    "run": lambda m, c: m.run(),
    "run_bad_limit": lambda m, c: m.run("many"),
    "debug_run": lambda m, c: m.debug_run(lambda model, cycles: CONTINUE),
    "attach_alias_profile": lambda m, c: m.attach_alias_profile(AliasProfile()),
    "bind_tables": lambda m, c: m.bind_tables(None),
}


@pytest.mark.parametrize("method", sorted(REFUSED_AT_A_STOP))
def test_calls_refused_at_a_stop_are_refused_identically(method):
    stop = Stop(calls=[REFUSED_AT_A_STOP[method]])
    log = _same(Script(LINE, break_on_entry=True, stops=[stop, stop], breakpoints=[3]))
    calls = [entry[1] for entry in log if entry[0] == "call"]
    assert calls[0] == ("ConfigurationError", AT_STOP)


# -- how a run ends ------------------------------------------------------------


def test_a_quit_pauses_the_model_and_a_later_step_and_run_carry_on_identically():
    script = Script(
        LOOP, breakpoints=[3], presets=_LOOP_CRS, stops=[Stop(QUIT)], after=[_step, _run, _step]
    )
    log = _same(script)
    assert _result(log)[1].quit


def test_a_quit_past_imem_halts_the_model_identically():
    quit = Stop(QUIT, calls=[_write_pc(INST_MEM_WORDS)])
    after = [
        lambda m: m.write_pc(0),
        lambda m: m.write_register("lr", 1, 0),
        _step,
        lambda m: m.debug_run(lambda model, cycles: CONTINUE),
        lambda m: m.reset(m.element_format()),
        _run,
    ]
    _same(Script(LINE, breakpoints=[2], stops=[quit], after=after))


def test_a_pc_moved_past_imem_without_a_quit_ends_the_run_running_identically():
    leave = Stop(CONTINUE, calls=[_write_pc(INST_MEM_WORDS)])
    _same(Script(LINE, breakpoints=[2], stops=[leave], after=[_step]))


@pytest.mark.parametrize("limit", [-1, 0, 3, 9])
def test_the_cycle_limit_faults_f9_identically(limit):
    _same(Script(LOOP, presets=_LOOP_CRS, breakpoints=[2], max_cycles=limit, after=[_step]))


def test_a_disabled_f9_runs_past_the_limit_identically():
    disable = lambda model: model.set_fault_enable(FaultId.F9, False)  # noqa: E731
    _same(Script(LOOP, presets=[*_LOOP_CRS, disable], breakpoints=[2], max_cycles=4))


def test_a_word_that_faults_after_a_stop_ends_the_run_identically():
    program = "INC LR0 1 ;;\nINC LR5 1 ; DEC LR5 1 ;;\nHALT ;;"  # word 1: F-3
    _same(Script(program, breakpoints=[1], stops=[Stop(STEP)], after=[_step]))


def _reserved_word() -> int:
    word = DecodedWord.from_word(assemble("INC LR1 1 ; INC LR0 1 ;;")[0])
    word[opcode_field(Slot.LR, 0)] = len(isa().instructions(Slot.LR))
    return word.to_word()


@pytest.mark.parametrize("breakpoints", [(), (1,)])
def test_a_reserved_word_faults_f1_at_a_requested_stop_too_identically(breakpoints):
    program = [*assemble("INC LR0 1 ;;"), _reserved_word(), *assemble("HALT ;;")]
    _same(Script(program, breakpoints=breakpoints))


def test_running_off_the_program_faults_f2_identically():
    _same(Script("INC LR0 1 ;;\nINC LR1 1 ;;", breakpoints=[1]))


def test_a_model_with_no_program_runs_idle_words_identically():
    script = Script([], break_on_entry=True, stops=[Stop(STEP), Stop(CONTINUE)], max_cycles=10)
    _same(script)


def test_an_error_in_the_callback_ends_the_run_and_propagates_identically():
    class Boom(EmulatorError):
        pass

    _same(Script(LINE, breakpoints=[2], stops=[Stop(Boom("from the callback"))], after=[_step]))


def test_ctrl_c_in_the_callback_quits_the_run_identically():
    log = _same(Script(LINE, breakpoints=[2], stops=[Stop(KeyboardInterrupt())], after=[_step]))
    assert _result(log)[1].quit


def test_a_halted_model_is_refused_identically():
    _same(Script("HALT ;;", runs=2, after=[lambda m: m.debug_run(lambda model, cycles: CONTINUE)]))


def test_records_after_a_debug_run_are_numbered_identically():
    stops = [Stop(STEP), Stop(QUIT)]
    _same(Script(LOOP, presets=_LOOP_CRS, breakpoints=[3], stops=stops, after=[_step, _step]))


# -- the model object ----------------------------------------------------------


def test_the_rust_model_is_weakly_referenceable_and_freed():
    model = ReferenceModel(backend="rust")
    finalized = []
    weakref.finalize(model, finalized.append, True)
    native = weakref.ref(model._model._native)  # the extension's class itself
    del model
    gc.collect()
    assert finalized == [True]
    assert native() is None


def test_debug_run_is_no_longer_refused_as_not_ported():
    model = ReferenceModel(backend="rust")
    model.load_program(assemble("HALT ;;"))
    try:
        model.debug_run(lambda at, cycles: CONTINUE)
    except NotYetPortedError:  # pragma: no cover - the failure this test catches
        pytest.fail("debug_run is ported")


# -- breakpoints, limits and errors as Python reads them ------------------------


def test_breakpoints_of_numpy_and_fraction_values_stop_identically():
    breakpoints = [np.int64(1), np.int32(3), Fraction(4), Fraction(7, 2), np.float64(2.5)]
    log = _same(Script(LINE, breakpoints=breakpoints))
    assert _stops(log) == ["breakpoint"] * 3


def test_a_callback_that_raises_an_emulator_fault_ends_the_run_identically():
    """PythonModel.debug_run catches an EmulatorFault from anywhere in the run,
    the callback's included, and returns: the Rust backend does the same
    (possibly a Python bug: the fault is not the model's; a follow-up)."""
    fault = EmulatorFault(FaultId.F9, 2, "from the callback")
    log = _same(Script(LINE, breakpoints=[2], stops=[Stop(fault)], after=[_step]))
    assert _result(log)[0] == "returned"
    assert not _result(log)[1].quit


def _any_outcome(call: Callable[[], Any]) -> tuple[str, Any]:
    try:
        return "returned", call()
    except Exception as error:
        return type(error).__name__, str(error)


@pytest.mark.parametrize(
    "limit",
    [2.5, 0.5, -0.5, 0.0, float("inf"), float("-inf"), float("nan"), Fraction(5, 2)]
    + [np.int64(3), True, "", "3", b"3", object()],
    ids=repr,
)
def test_a_cycle_limit_of_any_value_is_read_as_python_reads_it(limit):
    logs = {}
    for backend in ("python", "rust"):
        log: list[Any] = []
        model = ReferenceModel(backend=backend)
        model.load_program(assemble(LOOP))
        model.write_register("cr", 5, 6)
        run = _any_outcome(lambda m=model: m.run(max_cycles=limit))
        log.append(("run", run, _view(model)))
        model.reset(model.element_format())
        debug = _any_outcome(
            lambda m=model, log=log: m.debug_run(
                lambda at, c: CONTINUE, max_cycles=limit, control=_Recorder(log)
            )
        )
        log.append(("debug_run", debug, _view(model)))
        logs[backend] = log
    assert logs["rust"] == logs["python"]


def test_an_error_before_the_first_stop_leaves_the_model_usable_identically():
    class Broken(_Recorder):
        @property
        def breakpoints(self) -> frozenset[int]:
            raise RuntimeError("no breakpoints")

    logs = {}
    for backend in ("python", "rust"):
        log: list[Any] = []
        model = ReferenceModel(backend=backend)
        model.attach_alias_profile(AliasProfile())
        model.load_program(assemble(LINE))
        with pytest.raises(RuntimeError, match="no breakpoints"):
            model.debug_run(lambda at, c: CONTINUE, control=Broken(log))
        log.append(("after", _view(model), _outcome(model.run), _view(model)))
        logs[backend] = log
    assert logs["rust"] == logs["python"]


# -- Ctrl-C and memory over a long run -------------------------------------------

#: A one-word loop that never ends.
ENDLESS = "top:\nBEQ LR0 LR0 top ;;"


def _interrupted(call: Callable[[], Any]) -> tuple[str, Any]:
    """*call*'s outcome with Ctrl-C (``KeyboardInterrupt`` in the main
    thread) sent from a timer thread 0.3 s after it starts, and again every
    5 s until it returns, as a user presses it again when a press is lost
    (one that lands in code that ignores exceptions, such as a finalizer).
    The wait is long enough that a second press does not land in the
    cleanup of the run the first one stopped."""
    done = threading.Event()

    def press() -> None:
        wait = 0.3
        while not done.wait(wait):
            _thread.interrupt_main()
            wait = 5.0

    timer = threading.Thread(target=press, daemon=True)
    timer.start()
    try:
        return "returned", call()
    except KeyboardInterrupt:
        return "KeyboardInterrupt", None
    finally:
        done.set()
        timer.join()


@pytest.mark.parametrize("profiled", [False, True], ids=["plain", "profiled"])
def test_ctrl_c_interrupts_an_endless_run_and_debug_run_identically(profiled):
    logs = {}
    for backend in ("python", "rust"):
        model = ReferenceModel(backend=backend)
        if profiled:
            model.attach_alias_profile(AliasProfile())
        model.load_program(assemble(ENDLESS))
        run = _interrupted(lambda m=model: m.run(max_cycles=0))
        status = model.status
        model.reset(model.element_format())
        debug = _interrupted(lambda m=model: m.debug_run(lambda at, c: CONTINUE, max_cycles=0))
        if debug[0] == "returned":  # its cycles depend on the timer: not compared
            debug = ("returned", (debug[1].status, debug[1].quit))
        model.reset(model.element_format())
        logs[backend] = (run, status, debug, model.run(max_cycles=3))
    assert logs["rust"] == logs["python"]
    assert logs["python"][0] == ("KeyboardInterrupt", None)
    assert logs["python"][2][1][1] is True  # debug_run returns a quit


def test_a_long_run_without_a_trace_makes_no_python_objects():
    model = ReferenceModel(backend="rust")
    model.load_program(assemble(ENDLESS))
    model.run(max_cycles=1000)  # warm: the first run makes its constants
    model.reset(model.element_format())
    gc.collect()
    blocks = sys.getallocatedblocks()
    tracemalloc.start()
    try:
        result = model.run(max_cycles=1_000_000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    gc.collect()
    assert result.cycles == 1_000_000
    assert peak < 64 * 1024
    assert sys.getallocatedblocks() - blocks < 100
