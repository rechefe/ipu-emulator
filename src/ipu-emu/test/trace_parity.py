"""A pytest plugin: the trace of every replayed program, byte for byte on both
backends (planning/rust-port, #351).

Loaded with ``-p trace_parity`` beside ``conftest.py``'s parity replay. Each
program the replay judges ``passed`` or ``partial`` (every commit record of
its steps agreed) is run once more on each backend with ``run()`` and a
:class:`~ipu_emu.reference.TraceWriter`, from the same inputs; the two trace
files (trace.v1: the header line, then one record per line) must be the same
bytes, and the two runs must return the same result. Each run has an
:class:`~ipu_emu.reference.AliasProfile` attached, and the two reports
(``to_dict()``) must be equal. A difference turns the verdict into
``failed``, which fails the test that ran the program. A program whose alias
profile the Rust backend has not ported (a LOAD-slot instruction, #347) is
traced again on both backends with no profile attached: its traces and
results are compared, its profile is not (counted apart). A program neither
backend wrote a trace of (both raised the same error first) counts as not
compared, and the session fails when fewer programs than
``--trace-parity-minimum`` were compared.

The plugin wraps the replay function the session calls
(``parity_session.replay``) rather than editing the harness; the replay itself
is unchanged.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path
from typing import Any

import parity_session
import pytest
from parity_replay import Case, ModelFactory, Verdict, python_model, rust_model

from ipu_emu.errors import EmulatorError
from ipu_emu.prototyping import build_enabled
from ipu_emu.reference import AliasProfile, ReferenceModel, TraceWriter
from ipu_emu.rust_alias import PROFILED_SLOTS
from ipu_isa.slots import Slot

__all__ = ["counts", "report_difference", "trace_difference"]

#: The replay the session called before this plugin wrapped it.
_REPLAY = parity_session.replay

#: Verdicts whose records all agreed: their traces are compared.
_JUDGED = ("passed", "partial")

#: How many programs' traces and profiles were compared, how many differed,
#: and how many wrote no trace on either backend (not compared).
_COUNTS = {
    "compared": 0,
    "differed": 0,
    "profiles differed": 0,
    "profiles not ported": 0,
    "not compared": 0,
}

#: The start of the error the Rust backend raises for a program whose alias
#: profile it has not ported.
_PROFILE_NOT_PORTED = "not yet ported to the Rust backend: the alias profile of "


def _profile_not_ported(result: tuple[str, Any]) -> bool:
    """Whether *result* is Rust refusing the alias profile of an op in a slot
    it does not profile (LOAD, MULT, ...). The replay's own guards (a word
    that faults, an unexpected write, an op of a profiled slot) name no such
    slot, so a Rust bug they catch still fails the program."""
    if result[0] != "NotYetPortedError" or not result[1].startswith(_PROFILE_NOT_PORTED):
        return False
    slot = result[1][len(_PROFILE_NOT_PORTED) :].split(" ", 1)[0]
    return slot in {s.value for s in Slot} and slot not in PROFILED_SLOTS


def counts() -> dict[str, int]:
    """The session's counts so far: compared, differed, profiles differed,
    profiles not ported, not compared."""
    return dict(_COUNTS)


def _traced_run(
    model: ReferenceModel, case: Case, path: Path, profile: AliasProfile | None
) -> tuple[str, Any]:
    """Set *case* up on *model* and run it with a trace to *path* and
    *profile* attached (if any); the run's result, or the type and message of
    the emulator error it raised."""
    try:
        for call in case.inputs:
            call(model)
        if profile is not None:
            model.attach_alias_profile(profile)
        model.load_program(list(case.words))
        if case.start_pc:
            model.write_pc(case.start_pc)
        with TraceWriter(path, model.trace_header()) as trace:
            return "returned", model.run(max_cycles=case.budget, trace=trace)
    except EmulatorError as error:
        return type(error).__name__, str(error)


def trace_difference(case: Case, rust: ModelFactory = rust_model) -> str | None:
    """Where the backends' traces or alias profiles of *case* differ: the
    first differing line (or the run results, or the report's first differing
    entry); ``None`` when the traces are the same bytes and the reports equal."""
    runs = _traced_runs(case, rust, profiled=True)
    rust_result = runs["rust"][0]
    if _profile_not_ported(rust_result):
        _COUNTS["profiles not ported"] += 1
        runs = _traced_runs(case, rust, profiled=False)
    (python_result, python, expected_report) = runs["python"]
    (rust_result, traced, report) = runs["rust"]
    if rust_result == python_result and not python and not traced:
        _COUNTS["not compared"] += 1  # neither run got as far as its trace
        return None
    _COUNTS["compared"] += 1
    if rust_result != python_result:
        return f"traced run: python {python_result!r}, rust {rust_result!r}"
    if report != expected_report:
        _COUNTS["profiles differed"] += 1
        return f"alias profile: {report_difference(expected_report, report)}"
    if traced == python:
        return None
    expected, got = python.splitlines(), traced.splitlines()
    for line, (a, b) in enumerate(zip(expected, got, strict=False)):
        if a != b:
            return f"trace line {line}: python {a[:300]!r}, rust {b[:300]!r}"
    return f"trace: python has {len(expected)} lines, rust {len(got)}"


def _traced_runs(
    case: Case, rust: ModelFactory, *, profiled: bool
) -> dict[str, tuple[tuple[str, Any], bytes, Any]]:
    """*case* traced on each backend (profiled, or with no profile): its
    result, its trace's bytes and its alias report (``None`` unprofiled)."""
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, factory in (("python", python_model), ("rust", rust)):
            path = Path(tmp, f"{name}.jsonl")
            profile = AliasProfile(metadata={"case": "parity"}) if profiled else None
            result = _traced_run(factory(case.fmt), case, path, profile)
            report = None if profile is None else profile.to_dict()
            runs[name] = (result, path.read_bytes() if path.exists() else b"", report)
    return runs


def report_difference(expected: Any, got: Any, where: str = "report") -> str:
    """The first entry where two alias reports differ, by its path."""
    if isinstance(expected, dict) and isinstance(got, dict):
        for key in sorted(expected.keys() | got.keys(), key=str):
            if expected.get(key) != got.get(key):
                return report_difference(expected.get(key), got.get(key), f"{where}[{key!r}]")
    return f"{where}: python {str(expected)[:300]}, rust {str(got)[:300]}"


def _replay_with_traces(case: Case, *, rust: ModelFactory = rust_model) -> Verdict:
    verdict = _REPLAY(case, rust=rust)
    if verdict.status not in _JUDGED:
        return verdict
    try:
        difference = trace_difference(case, rust)
    except Exception as error:  # any other exception is a failure, as in the replay
        difference = f"traced run raised {type(error).__name__}: {error}"
    if difference is None:
        return verdict
    _COUNTS["differed"] += 1
    return dataclasses.replace(verdict, status="failed", detail=difference)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--trace-parity-minimum",
        type=int,
        default=0,
        help="fail the session if fewer programs' traces were compared",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    parity_session.replay = _replay_with_traces


def _minimum(config: pytest.Config) -> int:
    """The programs that must be compared: none in a prototyping build, where
    the parity replay is off (conftest.py) and nothing is replayed."""
    return 0 if build_enabled() else int(config.getoption("--trace-parity-minimum"))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    minimum = _minimum(session.config)
    if _COUNTS["compared"] < minimum and exitstatus == pytest.ExitCode.OK:
        # Too few compared is a failure, not a pass of nothing.
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.section("trace parity")
    terminalreporter.write_line(
        f"traces and alias profiles compared: {_COUNTS['compared']} programs, "
        f"{_COUNTS['differed']} differed (trace.v1, byte for byte), "
        f"{_COUNTS['profiles differed']} of them in the alias profile; "
        f"{_COUNTS['profiles not ported']} traced with no profile (not ported to Rust); "
        f"{_COUNTS['not compared']} wrote no trace (not compared)"
    )
    minimum = _minimum(terminalreporter.config)
    if _COUNTS["compared"] < minimum:
        terminalreporter.write_line(
            f"FAILED: fewer than {minimum} programs compared", red=True, bold=True
        )
