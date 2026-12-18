"""The parity replay (planning/rust-port, #343): a captured program replayed
through ``ReferenceModel`` on both backends.

The Python backend is the reference: no expected value here comes from the Rust
side. The "Rust" model under test is a stand-in (:func:`_rust`): the Python
backend, refusing the instructions and host methods a test names as the Rust
backend refuses what it has not ported, or with a bug injected. So the replay's
own comparison is what is under test, and no test depends on what the Rust
backend has ported so far.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from pathlib import Path

import conftest
import emu_support
import parity_session
import pytest
from emu_support import QF_E4, assemble_program
from parity_capture import Unreplayable, case_of, expected_of, inputs_of
from parity_replay import Case, Expected, HostCall, ModelFactory, python_model, replay
from parity_session import ReplaySession

from ipu_as.lark_tree import assemble
from ipu_emu.emulator import DebugAction, load_program, run_until_complete, run_with_debug
from ipu_emu.ipu import Ipu
from ipu_emu.ipu_state import IpuState
from ipu_emu.reference import ConfigurationError, NotYetPortedError, ReferenceModel
from ipu_isa.codec.word import WORD_LAYOUT
from ipu_isa.formats import ElementFormat

# The states here run the faithful model, as the Rust backend does (D8), in a
# prototyping build too.
new_state = partial(emu_support.new_state, prototyping=False)
make_state = partial(emu_support.make_state, prototyping=False)
run = partial(emu_support.run, prototyping=False)


def _case(asm: str, *inputs, budget: int = 100) -> Case:
    return Case(ElementFormat.NX8, tuple(assemble(asm)), tuple(inputs), budget)


#: Instructions a stand-in refuses, as one word each (any operands).
_SET = "SET LR0 CR2 ;;"
_INC = "INC LR1 1 ;;"


def _rust(
    *,
    instructions: tuple[str, ...] = (),
    methods: tuple[str, ...] = (),
    base: type[ReferenceModel] = ReferenceModel,
) -> ModelFactory:
    """A stand-in for the Rust backend: *base* on the Python backend, raising
    ``NotYetPortedError`` as the Rust backend does for what it has not
    ported: at ``load_program`` for a program that uses the instruction of
    any word of *instructions* (whatever its operands), and for each call of
    a method in *methods*."""
    nop = assemble("NOP ;;")[0]
    opcodes = []  # (shift, mask, opcode, slot, mnemonic)
    for asm in instructions:
        word = assemble(asm)[0]
        for spec in WORD_LAYOUT:
            mask = (1 << spec.bits) - 1
            if spec.index == 0 and (word >> spec.shift) & mask != (nop >> spec.shift) & mask:
                mnemonic = asm.split()[0].upper()
                opcodes.append(
                    (spec.shift, mask, (word >> spec.shift) & mask, spec.slot.value, mnemonic)
                )

    class _Unported(base):  # type: ignore[valid-type, misc]
        def __getattribute__(self, name):
            if name in methods:
                raise NotYetPortedError(f"ReferenceModel.{name}")
            return super().__getattribute__(name)

        def load_program(self, words):
            for pc, word in enumerate(words):
                for shift, mask, opcode, slot, mnemonic in opcodes:
                    if (word >> shift) & mask == opcode:
                        raise NotYetPortedError(
                            f"{slot} {mnemonic}", slot=slot, mnemonic=mnemonic, pc=pc
                        )
            return super().load_program(words)

    return lambda fmt: _Unported(fmt, backend="python")


#: The Rust backend as of the first ticket: it refuses every read of a register.
_NO_REGISTER_READS = _rust(methods=("read_register",))


def test_a_program_with_every_read_compared_passes():
    # A "Rust" model that refuses no read: the Python backend itself.
    verdict = replay(_case("NOP ;;\nHALT ;;"), rust=python_model)
    assert (verdict.status, verdict.not_compared) == ("passed", ()), verdict.detail


def test_a_program_with_reads_the_rust_backend_refuses_is_partial_not_passed():
    verdict = replay(_case("NOP ;;\nNOP ;;\nHALT ;;"), rust=_NO_REGISTER_READS)
    assert (verdict.status, verdict.words) == ("partial", 3), verdict.detail
    assert "read_register" in verdict.not_compared


def test_a_program_with_unported_instructions_is_skipped_naming_every_one():
    verdict = replay(_case(f"{_SET}\nNOP ;;\nHALT ;;"), rust=_rust(instructions=(_SET,)))
    assert verdict.status == "skipped"
    assert verdict.blockers == ("lr SET",)


def test_every_unported_instruction_of_a_word_blocks():
    rust = _rust(instructions=(_SET, _INC))
    verdict = replay(_case("SET LR0 CR2 ;; INC LR1 1 ;;\nHALT ;;"), rust=rust)
    assert verdict.status == "skipped"
    assert verdict.blockers == ("lr INC", "lr SET")


class _WrongPc(ReferenceModel):
    """A Rust model whose third word reports the wrong next PC."""

    def step(self):
        record = super().step()
        if record.cycle == 2:
            return dataclasses.replace(record, pc_after=record.pc_after + 1)
        return record


def test_an_injected_record_bug_fails_naming_cycle_instruction_and_field():
    verdict = replay(_case("NOP ;;\nNOP ;;\nNOP ;;\nHALT ;;"), rust=_buggy(_WrongPc))
    assert verdict.status == "failed"
    assert verdict.detail == "cycle 2, PC 2 (no op): record field pc_after: python 3, rust 4"


class _LateHalt(ReferenceModel):
    """A Rust model whose statistics count one word too many."""

    def stats(self):
        stats = super().stats()
        return dataclasses.replace(stats, cycles=stats.cycles + 1)


def test_an_injected_stats_bug_fails_naming_the_read():
    verdict = replay(_case("NOP ;;\nHALT ;;"), rust=_buggy(_LateHalt))
    assert verdict.status == "failed"
    assert verdict.detail.startswith("after 2 words: stats(): python returned Stats(cycles=2,")


def test_an_input_the_rust_backend_refuses_skips_the_program_naming_the_method():
    preset = HostCall("write_register", ("lr", 5, 3))
    verdict = replay(_case("HALT ;;", preset), rust=_rust(methods=("write_register",)))
    assert (verdict.status, verdict.blockers) == ("skipped", ("host write_register",))


def test_refused_inputs_and_unported_instructions_all_block():
    presets = (HostCall("write_xmem", (0, b"\x01")), HostCall("write_register", ("lr", 5, 3)))
    rust = _rust(instructions=(_SET,), methods=("write_xmem", "write_register"))
    verdict = replay(_case(f"{_SET}\nHALT ;;", *presets), rust=rust)
    assert verdict.status == "skipped"
    assert verdict.blockers == ("lr SET", "host write_xmem", "host write_register")


def test_a_replay_that_does_not_end_as_the_captured_run_is_unreplayable():
    case = _case("NOP ;;\nHALT ;;")
    model = python_model(ElementFormat.NX8)
    model.load_program(list(case.words))
    model.step()  # the captured run stopped after one word: the replay runs two
    verdict = replay(dataclasses.replace(case, expected=Expected.of(model)), rust=_rust())
    assert verdict.status == "unreplayable"
    assert verdict.detail.startswith("capture incomplete: the test's run ended Status(")


def test_a_replay_that_ends_as_the_captured_run_is_judged():
    state = run("NOP ;;\nHALT ;;")
    case = dataclasses.replace(_case("NOP ;;\nHALT ;;"), expected=expected_of(state))
    assert replay(case, rust=_NO_REGISTER_READS).status == "partial"


def test_a_blocker_probe_that_raises_is_a_failure_not_an_exception():
    verdict = replay(_case("HALT ;;"), rust=_buggy(_CrashesOnLoad))
    assert verdict.status == "failed"
    assert "ZeroDivisionError" in verdict.detail


class _CrashesOnLoad(ReferenceModel):
    def load_program(self, words):
        return 1 // 0


def test_a_record_key_missing_on_one_side_fails():
    verdict = replay(_case("NOP ;;\nHALT ;;"), rust=_buggy(_ExtraRecordKey))
    assert verdict.status == "failed"
    assert "record field keys" in verdict.detail


class _ExtraRecordKey(ReferenceModel):
    """A Rust model whose commit records carry one key too many."""

    def step(self):
        record = super().step()
        to_json = record.to_json
        return _Record(record, lambda: {**to_json(), "extra": None})


class _Record:
    def __init__(self, record, to_json):
        self._record, self.to_json = record, to_json

    def __getattr__(self, name):
        return getattr(self._record, name)


def test_reads_the_rust_backend_refuses_are_listed_as_not_compared():
    verdict = replay(_case("HALT ;;"), rust=_rust(methods=("read_register", "read_xmem")))
    assert "read_register" in verdict.not_compared
    assert "read_xmem" not in verdict.not_compared  # nothing was written


def test_a_halt_program_never_fails_on_the_rust_backend():
    # The real Rust backend, whatever it has ported: NOP and HALT always are.
    verdict = replay(_case("NOP ;;\nHALT ;;"))
    assert verdict.status in ("passed", "partial"), verdict.detail


def test_an_error_on_one_backend_only_fails():
    verdict = replay(_case("HALT ;;"), rust=_buggy(_RefusesLoad))
    assert verdict.status == "failed"
    assert verdict.detail.startswith("load_program: python returned None, rust raised")


class _RefusesLoad(ReferenceModel):
    def load_program(self, words):
        raise ConfigurationError("refused")


def test_any_other_exception_fails():
    verdict = replay(_case("HALT ;;"), rust=_buggy(_Crashes))
    assert verdict.status == "failed"
    assert "ZeroDivisionError" in verdict.detail


class _Crashes(ReferenceModel):
    def step(self):
        return 1 // 0


def _buggy(cls):
    return _rust(base=cls)


# -- capturing a case from an emulator test's state ----------------------------

#: CR14.L, as emu_support presets it (QF_E4), the CR's only preset by default.
_CR14 = HostCall("write_register", ("cr", QF_E4, 14))


def test_a_new_states_inputs_are_its_cr14_half():
    assert inputs_of(new_state()) == (_CR14,)


def test_cr_presets_are_inputs_in_register_order():
    calls = inputs_of(new_state(cr={3: 7, 2: 0x12345678}))
    assert calls == (
        HostCall("write_register", ("cr", 0x12345678, 2)),
        HostCall("write_register", ("cr", 7, 3)),
        _CR14,
    )


def test_xmem_and_metadata_presets_are_inputs():
    def setup(state):
        state.xmem.write_address(300, b"\x00\x05\x00\x07")
        state.xmem.write_metadata(256, 0x1234)

    calls = inputs_of(new_state(setup=setup))
    assert HostCall("write_xmem", (301, b"\x05\x00\x07")) in calls
    assert HostCall("write_xmem_metadata", (256, 0x1234)) in calls


def test_vector_register_presets_are_inputs():
    def setup(state):
        state.regfile.set_register_bytes("r", 1, bytes(range(1, 129)))

    calls = inputs_of(new_state(setup=setup))
    assert HostCall("write_register_bytes", ("r", 128, bytes(range(1, 129)))) in calls


def test_state_the_api_cannot_set_is_not_replayable():
    def setup(state):
        state.set_activation_alphas(elu_alpha=0.5)

    with pytest.raises(Unreplayable, match="activation"):
        inputs_of(new_state(setup=setup))


def test_a_run_states_case_is_its_program_the_words_it_ran_and_its_end():
    state = run("NOP ;;\nNOP ;;\nHALT ;;")
    case = case_of(state, inputs_of(new_state()))
    assert case.words == tuple(assemble("NOP ;;\nNOP ;;\nHALT ;;"))
    assert case.budget == 4  # the three words run, and one more
    assert case.fmt is ElementFormat.NX8
    assert case.expected == expected_of(state)
    assert (case.expected.status.state.value, case.expected.counters[0]) == ("halted", 3)


# -- a session: every program a test ran, and the coverage report --------------


def _session_of(*programs: str, rust: ModelFactory) -> tuple[ReplaySession, list[str]]:
    session = ReplaySession(rust=rust)
    with session.recording("test_x"):
        for asm in programs:
            run(asm)
    return session, session.failures_of("test_x")


def test_a_session_replays_every_program_a_test_ran():
    rust = _rust(instructions=(_SET,), methods=("write_register",))
    session, failures = _session_of("NOP ;;\nHALT ;;", f"{_SET}\nHALT ;;", rust=rust)
    assert failures == []
    summary = session.summary()
    assert (summary["runs"], summary["programs"]) == (2, 2)
    assert (summary["passed"], summary["skipped"], summary["failed"]) == (0, 2, 0)
    assert summary["blockers"] == {
        "host write_register": {"programs": 2, "alone": 1},  # emu_support's CR14.L
        "lr SET": {"programs": 1, "alone": 0},
    }


def test_a_session_counts_parity_partial_and_incomplete_apart():
    session, _ = _session_of("NOP ;;\nHALT ;;", rust=python_model)
    summary = session.summary()
    assert (summary["passed"], summary["partial"], summary["incomplete"]) == (1, 0, 0)


def test_a_program_run_twice_counts_once():
    session, _ = _session_of("HALT ;;", "HALT ;;", rust=_rust())
    assert (session.summary()["runs"], session.summary()["programs"]) == (2, 1)


def test_a_test_that_patches_is_not_replayed_nor_judged():
    session = ReplaySession(rust=_buggy(_WrongPc))
    session.start("test_x", patched=True)
    run("NOP ;;\nHALT ;;")
    assert session.finish() == []
    summary = session.summary()
    assert (summary["runs"], summary["programs"]) == (1, 0)
    assert summary["unreplayable"] == {parity_session.PATCHED: 1}


def test_a_state_never_run_is_not_replayed():
    session = ReplaySession()
    with session.recording("test_x"):
        make_state("HALT ;;")
    assert session.summary()["runs"] == 0


def test_the_reads_not_compared_are_listed_and_the_program_is_partial():
    summary = _session_of("HALT ;;", rust=_NO_REGISTER_READS)[0].summary()
    assert (summary["passed"], summary["partial"]) == (0, 1)
    assert summary["not_compared"]["read_register"] == 1
    assert summary["partial_programs"][0]["tests"] == ["test_x"]
    assert "read_register" in summary["partial_programs"][0]["not_compared"]


def test_a_failure_fails_the_test_that_ran_it():
    # On the Python backend, which takes emu_support's CR14.L preset.
    session = ReplaySession(rust=_buggy(_WrongPc))
    with session.recording("test_x"):
        run("NOP ;;\nNOP ;;\nNOP ;;\nHALT ;;")
    (failure,) = session.failures_of("test_x")
    assert "cycle 2, PC 2 (no op): record field pc_after: python 3, rust 4" in failure
    assert session.summary()["failed"] == 1


class _LogsRegisterWrites(ReferenceModel):
    """A Rust model that logs the register presets the replay makes on it."""

    log: list[tuple[object, ...]] = []

    def write_register(self, *args):
        self.log.append(args)
        return super().write_register(*args)


def test_a_run_is_captured_with_the_presets_made_after_the_state_was_built():
    _LogsRegisterWrites.log = []
    session = ReplaySession(rust=_buggy(_LogsRegisterWrites))
    with session.recording("test_x"):
        state = make_state("HALT ;;")
        state.regfile.set_cr(5, 75)
        run_until_complete(state)
    assert ("cr", 75, 5) in _LogsRegisterWrites.log


def _ran_plain_state(runner) -> dict:
    """The summary of a session in which *runner* ran a state built without
    emu_support (so the hook on ``ipu_emu.emulator``'s run loops is what
    captured it), the Python backend standing in for Rust."""
    session = ReplaySession(rust=python_model)
    with session.recording("test_x"):
        state = IpuState(prototyping=False)
        load_program(state, assemble_program("NOP ;;\nHALT ;;"))
        runner(state)
    return session.summary()


def test_run_until_complete_is_captured():
    summary = _ran_plain_state(run_until_complete)
    assert (summary["runs"], summary["passed"]) == (1, 1), summary


def test_run_with_debug_is_captured():
    summary = _ran_plain_state(lambda state: run_with_debug(state, lambda *_: DebugAction.CONTINUE))
    assert (summary["runs"], summary["passed"]) == (1, 1), summary


def test_a_test_left_recording_is_finished_when_the_next_starts():
    outer = parity_session._recording
    session = ReplaySession()
    session.start("test_skipped_in_setup")  # no finish: its setup skipped
    session.start("test_next")
    session.finish()
    assert parity_session._recording is outer
    assert not session.is_recording


def test_a_state_stepped_by_hand_is_not_replayable():
    session = ReplaySession()
    with session.recording("test_x"):
        state = make_state("NOP ;;\nHALT ;;")
        engine = Ipu(state)
        engine.cycle.step()
    assert list(session.summary()["unreplayable"]) == [
        "stepped outside a run loop: the presets made after the state was built are not known"
    ]


def test_a_second_run_of_a_state_is_not_replayable():
    session = ReplaySession(rust=python_model)
    with session.recording("test_x"):
        state = make_state("HALT ;;")
        run_until_complete(state)
        run_until_complete(state, raise_on_fault=False)  # F-2: the PC is past IMEM
    summary = session.summary()
    assert (summary["runs"], summary["passed"]) == (2, 1)
    assert list(summary["unreplayable"]) == ["the API cannot preset a run already started"]


def test_the_report_names_the_coverage_and_the_blockers():
    rust = _rust(instructions=(_SET,), methods=("write_register",))
    report = _session_of("HALT ;;", f"{_SET}\nHALT ;;", rust=rust)[0].report()
    assert "ported: 0/2 programs" in report
    assert "lr SET" in report
    assert "host write_register" in report


# -- the conftest hooks ----------------------------------------------------------

pytest_plugins = ["pytester"]


def test_a_test_skipped_in_setup_leaves_no_recording_behind(pytester):
    # conftest.py, loaded as a plugin of a pytest run inside this test.
    pytester.makepyfile(replay_plugin=Path(conftest.__file__).read_text())
    pytester.makepyfile(
        test_inner="""
        import pytest
        from emu_support import run

        @pytest.fixture
        def skips():
            pytest.skip("in setup")

        def test_skipped(skips):
            pass

        def test_after():
            run("HALT ;;", prototyping=False)
        """
    )
    outer = parity_session._recording
    pytester.syspathinsert()
    result = pytester.runpytest_inprocess("-p", "replay_plugin", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, skipped=1)
    assert parity_session._recording is outer


def test_a_test_using_monkeypatch_is_not_replayed(pytester):
    pytester.makepyfile(replay_plugin=Path(conftest.__file__).read_text())
    pytester.makepyfile(
        test_inner="""
        from emu_support import run

        def test_patches(monkeypatch):
            run("HALT ;;", prototyping=False)

        def test_plain():
            run("NOP ;;\\nHALT ;;", prototyping=False)
        """
    )
    pytester.syspathinsert()
    result = pytester.runpytest_inprocess("-p", "replay_plugin", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2)
    if not conftest.build_enabled():
        result.stdout.fnmatch_lines(["*ported: 1/1 programs ran at parity (2 runs*"])
        result.stdout.fnmatch_lines([f"*1  {parity_session.PATCHED}"])
