"""The alias profile on the Rust backend (#351): the same report as the Python
backend's, step by step, run and debug run.

Rust keeps its records while a profile is attached and ``ipu_emu.rust_alias``
replays them through the Python observer and detectors; each test runs the
same calls on both backends and compares ``AliasProfile.to_dict()``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import ConfigurationError
from ipu_emu.reference import (
    AliasProfile,
    DebugAction,
    NotYetPortedError,
    ReferenceModel,
    RunControl,
    TraceWriter,
)
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat

Calls = Callable[[ReferenceModel, AliasProfile], Any]

ADD_CHAIN = "ADD LR6 LR6 LR7 ;;\nADD LR6 LR6 LR7 ;;\nHALT ;;"

DIAMOND = """BLT.S LR1 CR7 full ;;
SET LR6 CR0 ;;
B joined ;;
full:
SET LR6 CR7 ;;
joined:
HALT ;;"""

#: An endless loop with an A15 scalar add chain in it.
ENDLESS = "top:\nINC LR0 1 ;;\nADD LR3 LR3 LR7 ;;\nADD LR3 LR3 LR7 ;;\nBEQ LR2 LR2 top ;;"

#: The most records the extension holds for Python at once: one hand-over's
#: words, and the F-9 record that can end it.
_MOST_KEPT = 4096 + 1

#: An INC post-increment loop with a BREAK.IFEQ, then a BREAK word.
LOOP = """SET LR2 CR6 ;;
loop:
INC LR0 1 ;;
BLT.S LR0 LR2 loop ; BREAK.IFEQ LR0 3 ;;
INC LR1 1 ; BREAK ;;
ADD LR3 LR3 CR6 ;;
ADD LR3 LR3 CR6 ;;
HALT ;;"""


def _both(calls: Calls, fmt: ElementFormat = ElementFormat.NX8) -> list[Any]:
    """Run *calls* on a profiled model of each backend; the profile's report
    and whatever *calls* returned, the same on both."""
    logs = []
    for backend in ("python", "rust"):
        model = ReferenceModel(fmt, backend=backend)
        profile = AliasProfile(metadata={"kernel": "test"})
        model.attach_alias_profile(profile)
        result = calls(model, profile)
        logs.append((profile.to_dict(), result))
    assert logs[1] == logs[0]
    return logs[0]


def _program(source: str, *, lrs: dict[int, int] | None = None, crs: dict[int, int] | None = None):
    def setup(model: ReferenceModel) -> None:
        model.load_program(assemble(source))
        for index, value in (lrs or {}).items():
            model.write_register("lr", value, index)
        for index, value in (crs or {}).items():
            model.write_register("cr", value, index)

    return setup


def _count(report: dict[str, Any], alias: str, subtype: str) -> int:
    rows = report["aliases"][alias]["measurements"]
    return sum(row["count"] for row in rows if row["subtype"] == subtype)


def _run(setup: Callable[[ReferenceModel], None], **kwargs: Any) -> Calls:
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        setup(model)
        return model.run(**kwargs)

    return calls


def test_a15_scalar_add_chain_is_measured_identically():
    report, _ = _both(_run(_program(ADD_CHAIN, lrs={7: 3})))
    assert _count(report, "A15_SELECT", "scalar_add_chain") == 1
    assert report["totals"]["cycles"] == 3
    assert report["totals"]["instructions"] == 3


@pytest.mark.parametrize("taken", [True, False])
def test_a15_conditional_select_is_measured_identically(taken):
    setup = _program(DIAMOND, lrs={1: 0 if taken else 1}, crs={7: 1})
    report, _ = _both(_run(setup))
    assert _count(report, "A15_SELECT", "conditional_select") == 1


def test_a12_lr_updates_without_a_load_or_mult_consumer_match_nothing_identically():
    report, _ = _both(_run(_program(LOOP, crs={6: 5})))
    assert report["aliases"]["A12_ADDRESSING"]["status"] == "no_observed_match"
    assert report["totals"]["cycles"] > 10


def test_a12_address_update_needs_the_load_slot():
    """A12's consumers are LOAD and MULT, not ported yet (#347): the program
    is refused on Rust with a profile attached, as without."""
    program = assemble("ADD LR2 LR2 CR1;;\nLD.MULT R0 LR2 CR0;;\nHALT;;")
    model = ReferenceModel(backend="rust")
    model.attach_alias_profile(AliasProfile())
    with pytest.raises(NotYetPortedError, match="LD.MULT"):
        model.load_program(program)


@pytest.mark.parametrize("fmt", list(ElementFormat))
def test_mode_and_dtype_name_the_format(fmt):
    report, _ = _both(_run(_program(ADD_CHAIN)), fmt)
    assert report["metadata"]["dtype"] == fmt.name
    assert report["metadata"]["kernel"] == "test"


def test_each_step_fills_the_report_of_every_word_so_far():
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        _program(LOOP, crs={6: 5})(model)
        return [(model.step().outcome, profile.to_dict()["totals"]) for _ in range(9)]

    _both(calls)


def test_runs_resets_and_new_programs_add_to_one_profile():
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        _program(ADD_CHAIN, lrs={7: 1})(model)
        # A copy: Python's report shares the profile's metadata dict.
        first = (model.run(max_cycles=2), copy.deepcopy(profile.to_dict()))
        model.reset(model.element_format())
        profile.metadata["case"] = "later"
        _program(DIAMOND, crs={7: 1})(model)
        return first, model.run(), model.alias_profile() is profile

    report, _ = _both(calls)
    assert report["metadata"]["case"] == "later"
    assert _count(report, "A15_SELECT", "conditional_select") == 1


@pytest.mark.parametrize("limit", [-1, 0, 3])
def test_a_cycle_limit_ends_the_profile_identically(limit):
    _both(_run(_program(LOOP, crs={6: 50}), max_cycles=limit))


def test_faulted_words_count_as_python_counts_them():
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        model.load_program(assemble("INC LR0 1 ;;\nINC LR0 1 ; INC LR0 2 ;;"))
        results = [model.run()]  # F-3 at the second word: it began
        model.reset(model.element_format())
        model.load_program(assemble("INC LR0 1 ;;"))
        model.set_fault_enable(FaultId.F1, True)
        results.append(model.run())  # F-2 past the program: it never began
        return results, profile.to_dict()["totals"]

    _, (results, totals) = _both(calls)
    assert [r.status.fault for r in results] == [FaultId.F3, FaultId.F2]
    assert totals["cycles"] == 3


def test_a_debug_run_fills_its_profile_once_it_returns():
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        _program(LOOP, crs={6: 5})(model)
        control = RunControl()
        control.add_breakpoint(5)
        seen = []

        def callback(model: ReferenceModel, cycles: int) -> DebugAction:
            # A host write at a stop reaches the words after it.
            model.write_register("cr", 9, 6)
            seen.append(cycles)
            return DebugAction.STEP if len(seen) < 3 else DebugAction.CONTINUE

        result = model.debug_run(callback, break_on_entry=True, control=control)
        return result, seen

    report, (result, _) = _both(calls)
    assert report["totals"]["cycles"] == result.cycles


def test_a_debug_run_quit_and_an_exception_fill_identically():
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        _program(LOOP, crs={6: 5})(model)
        quit_ = model.debug_run(lambda m, c: DebugAction.QUIT)
        try:
            model.debug_run(lambda m, c: 1 / 0)
        except ZeroDivisionError:
            pass
        return quit_, profile.to_dict()["totals"], model.run()

    _both(calls)


def test_attaching_is_checked_as_on_python():
    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        outcomes = []

        def attempt(call: Callable[[], Any]) -> None:
            try:
                call()
                outcomes.append("ok")
            except ConfigurationError as error:
                outcomes.append(str(error))

        _program(ADD_CHAIN)(model)
        model.step()
        attempt(lambda: model.attach_alias_profile(profile))  # the attached one again
        attempt(lambda: profile.fill(AliasProfile().to_dict()))  # only the model fills it
        attempt(lambda: model.attach_alias_profile("no profile"))  # type: ignore[arg-type]
        other = ReferenceModel(model.element_format(), backend=model.backend)
        other_profile = AliasProfile()
        other.attach_alias_profile(other_profile)
        attempt(lambda: model.attach_alias_profile(other_profile))
        replacement = AliasProfile()
        attempt(lambda: model.attach_alias_profile(replacement))
        model.run()
        return outcomes, replacement.to_dict(), model.alias_profile() is replacement

    _both(calls)


def test_a_filled_profile_is_refused_by_either_backend():
    for backend in ("python", "rust"):
        model = ReferenceModel(backend=backend)
        filled = AliasProfile()
        filled.fill(AliasProfile().to_dict())
        with pytest.raises(ConfigurationError, match="filled AliasProfile"):
            model.attach_alias_profile(filled)


def test_a_long_traced_and_profiled_run_crosses_in_batches_identically(tmp_path):
    """More records than one hand-over (the extension hands them to Python
    every 4096 words): the trace and the report still match Python's."""
    endless = ENDLESS

    def calls(model: ReferenceModel, profile: AliasProfile) -> Any:
        _program(endless, lrs={7: 2})(model)
        path = tmp_path / f"{model.backend}.jsonl"
        with TraceWriter(path, model.trace_header()) as trace:
            result = model.run(max_cycles=5000, trace=trace)
        return result, path.read_bytes()

    report, (result, _) = _both(calls)
    assert result.cycles == report["totals"]["cycles"] == 5000
    assert _count(report, "A15_SELECT", "scalar_add_chain") == 1250


def test_a_long_traced_or_profiled_run_holds_a_bounded_number_of_records(tmp_path):
    """The extension hands the records over while the run goes, so a long
    traced run, or a profiled debug run, never holds more than one hand-over."""
    model = ReferenceModel(backend="rust")
    native = model._model  # the RustModel, for its kept_peak test hook
    _program(ENDLESS, lrs={7: 2})(model)
    with TraceWriter(tmp_path / "run.jsonl", model.trace_header()) as trace:
        assert model.run(max_cycles=30_000, trace=trace).cycles == 30_000
    assert 4096 <= native.kept_peak() <= _MOST_KEPT
    model.reset(model.element_format())
    model.attach_alias_profile(AliasProfile())
    result = model.debug_run(lambda m, c: DebugAction.CONTINUE, max_cycles=9000)
    assert result.cycles == 9000
    assert 4096 <= native.kept_peak() <= _MOST_KEPT


# -- where the Rust backend's profile differs from Python's (reference-model-api.md)


def test_at_a_stop_the_rust_profile_reads_as_of_the_last_fill():
    """Python records into the profile as it runs; Rust fills it when the
    step, run or debug run returns, so a callback reads the report as it was
    before the debug run."""
    seen = {}
    for backend in ("python", "rust"):
        model = ReferenceModel(backend=backend)
        profile = AliasProfile()
        model.attach_alias_profile(profile)
        _program(ADD_CHAIN, lrs={7: 3})(model)
        model.step()
        before = profile.to_dict()["totals"]["cycles"]
        stops = []
        control = RunControl()
        control.add_breakpoint(2)
        model.debug_run(
            lambda m, c, p=profile, s=stops: s.append(p.to_dict()["totals"]["cycles"]),
            control=control,
        )
        seen[backend] = (before, stops, profile.to_dict()["totals"]["cycles"])
    assert seen["python"] == (1, [2], 3)
    assert seen["rust"] == (1, [1], 3)


def test_a_rust_profile_replaced_once_filled_cannot_be_attached_again():
    """A replaced Rust profile keeps its report, so it is filled: as any
    filled profile, it is a result. Python's is not filled and attaches."""
    outcomes = {}
    for backend in ("python", "rust"):
        model = ReferenceModel(backend=backend)
        first = AliasProfile()
        model.attach_alias_profile(first)
        _program(ADD_CHAIN, lrs={7: 3})(model)
        model.run()
        model.attach_alias_profile(AliasProfile())
        try:
            model.attach_alias_profile(first)
            outcomes[backend] = "attached"
        except ConfigurationError as error:
            outcomes[backend] = str(error)
    assert outcomes == {
        "python": "attached",
        "rust": "a filled AliasProfile is a result: attach a new one",
    }


def test_the_rust_report_holds_a_copy_of_the_metadata():
    """Python's report holds the profile's own metadata dict; Rust's holds a
    copy made at the last fill, so a later edit shows after the next one."""
    seen = {}
    for backend in ("python", "rust"):
        model = ReferenceModel(backend=backend)
        profile = AliasProfile(metadata={"kernel": "test"})
        model.attach_alias_profile(profile)
        _program(ADD_CHAIN, lrs={7: 3})(model)
        model.step()
        profile.metadata["late"] = "edit"
        late = "late" in profile.to_dict()["metadata"]
        model.step()
        seen[backend] = (late, "late" in profile.to_dict()["metadata"])
    assert seen == {"python": (True, True), "rust": (False, True)}
