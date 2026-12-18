"""The parity replay of a test session (planning/rust-port, #343).

While a :class:`ReplaySession` records a test, every program the test runs is
captured (``parity_capture``): a run of ``run_until_complete`` or
``run_with_debug`` on any state, captured as the run starts, so the presets a
test makes after building the state are in; and a lockstep run of
``emu_support.run_both``, captured from the presets ``emu_support`` made. A
state the test steps by hand outside a run loop is reported as not
replayable: what the test preset after building it is not known. When the
test ends, each captured run is replayed on both backends (``parity_replay``),
once per distinct program and inputs; a ``failed`` verdict fails the test.
:meth:`summary` and :meth:`report` say how many programs ran at parity, how
many agreed on every record but left reads uncompared (``partial``), which
instructions and host inputs blocked the rest, and which runs the capture did
not reproduce. ``conftest.py`` records every emulator test this way.
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from parity_capture import Unreplayable, case_of, inputs_of, words_run
from parity_replay import Case, HostCall, ModelFactory, Verdict, replay, rust_model

from ipu_emu.ipu_state import IpuState
from ipu_emu.run_clock import RunClock

__all__ = ["ReplaySession", "ran", "watch"]

#: The session recording now, if any (``emu_support`` calls :func:`watch`).
_recording: ReplaySession | None = None


def watch(state: IpuState) -> None:
    """Capture *state*'s presets for the session recording now, if any.
    ``emu_support`` calls it once a state's presets are made."""
    if _recording is not None:
        _recording.watch(state)


def ran(state: IpuState) -> None:
    """Tell the session recording now, if any, that *state* finished a run
    (``emu_support``'s run helpers)."""
    if _recording is not None:
        _recording.ran(state)


#: The module whose run loops (``run_until_complete``, ``run_with_debug``) are
#: captured. ``ReferenceModel``'s Python backend starts a run clock per step:
#: its runs are not captured (the replay itself runs on it).
_RUN_LOOPS = "ipu_emu.emulator"

#: Why a state stepped by hand is not replayed.
_STEPPED_BY_HAND = (
    "stepped outside a run loop: the presets made after the state was built are not known"
)

#: Why a run whose Python replay ended otherwise than the test's is not judged.
_INCOMPLETE = "capture incomplete: the Python replay did not end as the test's run"

#: Why a run of a test that patches (``monkeypatch``) is not replayed: the
#: replay runs before the patch is undone, so the Python reference it is
#: judged against is the patched one.
PATCHED = "test patches the reference"


def _install_run_hooks() -> None:
    """Make every run loop's start and end known to the session recording now.

    ``RunClock.begin_run`` and ``end_run`` bracket each run of a run loop;
    they are wrapped once, and do nothing more while no session records.
    """
    begin, end = RunClock.begin_run, RunClock.end_run
    if getattr(begin, "parity_hook", False):
        return

    def begin_run(clock: RunClock, *args: Any, **kwargs: Any) -> None:
        if _recording is not None and sys._getframe(1).f_globals.get("__name__") == _RUN_LOOPS:
            _recording.run_starts(clock.state)
        begin(clock, *args, **kwargs)

    def end_run(clock: RunClock) -> None:
        try:
            end(clock)
        finally:
            if _recording is not None:
                _recording.run_ended(clock.state)

    begin_run.parity_hook = True  # type: ignore[attr-defined]
    RunClock.begin_run = begin_run  # type: ignore[method-assign]
    RunClock.end_run = end_run  # type: ignore[method-assign]


_install_run_hooks()


@dataclass
class _Program:
    """One distinct case and its verdict."""

    verdict: Verdict
    tests: list[str] = field(default_factory=list)


class ReplaySession:
    """The replays of one test session.

    Args:
        rust: Builds the Rust model (a test passes a wrapper that injects a bug).
    """

    def __init__(self, *, rust: ModelFactory = rust_model) -> None:
        self._rust = rust
        self._test = ""
        # State id -> the state and its inputs: built by emu_support, not run yet.
        self._watched: dict[int, tuple[IpuState, tuple[HostCall, ...] | Unreplayable]] = {}
        # State id -> the state and its inputs at the start of the run in progress.
        self._running: dict[int, tuple[IpuState, tuple[HostCall, ...] | Unreplayable]] = {}
        # What the test ran: a case, or why it cannot be replayed.
        self._ran: list[Case | Unreplayable] = []
        self._programs: dict[str, _Program] = {}
        self._unreplayable: Counter[str] = Counter()
        self._failures: dict[str, list[str]] = {}
        self._runs = 0
        self._outer: ReplaySession | None = None
        self._started = False
        self._patched = False

    # -- recording -------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        """Whether the session records a test now (started, not finished)."""
        return self._started

    def start(self, test: str, *, patched: bool = False) -> None:
        """Start recording *test*: the session captures the states built from
        now. A test still recorded (its :meth:`finish` never came) is
        finished first, so sessions never nest in themselves. A *patched*
        test's runs are not replayed (:data:`PATCHED`)."""
        global _recording
        if self._started:
            self.finish()
        self._started = True
        self._outer, _recording = _recording, self
        self._test = test
        self._patched = patched
        self._watched = {}
        self._running = {}
        self._ran = []

    def finish(self) -> list[str]:
        """Stop recording; replay every state the test ran. Returns the
        failures, one message each (also :meth:`failures_of`)."""
        global _recording
        if _recording is self:
            _recording = self._outer
        self._outer, self._started = None, False
        for state, _ in self._watched.values():
            self._capture(state, Unreplayable(_STEPPED_BY_HAND))
        self._watched = {}
        self._running = {}
        failures = [message for ran in self._ran if (message := self._replay(ran))]
        self._ran = []
        self._failures[self._test] = failures
        return failures

    @contextmanager
    def recording(self, test: str) -> Iterator[None]:
        """:meth:`start` then, on leaving the block, :meth:`finish`."""
        self.start(test)
        try:
            yield
        finally:
            self.finish()

    def failures_of(self, test: str) -> list[str]:
        """The failures of the replays of *test*."""
        return list(self._failures.get(test, ()))

    def watch(self, state: IpuState) -> None:
        """Capture *state*'s presets now, to replay it if ``run_both`` runs it."""
        self._watched[id(state)] = (state, _inputs(state))

    def ran(self, state: IpuState) -> None:
        """``run_both`` finished running *state* from the presets :meth:`watch`
        captured: capture its case now and let it go, so the session keeps no
        reference to it (a test may check it is freed)."""
        watched = self._watched.pop(id(state), None)
        if watched is not None:
            self._capture(*watched)

    def run_starts(self, state: IpuState) -> None:
        """A run loop starts running *state*: capture its presets as they are now."""
        self._watched.pop(id(state), None)
        self._running[id(state)] = (state, _inputs(state))

    def run_ended(self, state: IpuState) -> None:
        """The run loop's run of *state* ended, halted, faulted or stopped:
        capture its case now and let it go."""
        running = self._running.pop(id(state), None)
        if running is not None:
            self._capture(*running)

    def _capture(self, state: IpuState, inputs: tuple[HostCall, ...] | Unreplayable) -> None:
        if words_run(state) == 0 and state.halt is None:
            return  # the test never ran it
        if self._patched:
            inputs = Unreplayable(PATCHED)
        if isinstance(inputs, Unreplayable):
            self._ran.append(inputs)
            return
        try:
            self._ran.append(case_of(state, inputs))
        except Unreplayable as reason:
            self._ran.append(reason)
        except Exception as error:  # the test replaced part of the state
            self._ran.append(Unreplayable(f"the state could not be read ({type(error).__name__})"))

    def _replay(self, ran: Case | Unreplayable) -> str:
        self._runs += 1
        if isinstance(ran, Unreplayable):
            self._unreplayable[str(ran)] += 1
            return ""
        program = self._program(ran)
        program.tests.append(self._test)
        if program.verdict.status == "unreplayable":
            self._unreplayable[_INCOMPLETE] += 1
        if program.verdict.status != "failed":
            return ""
        return f"parity replay of a {len(ran.words)}-word program: {program.verdict.detail}"

    def _program(self, case: Case) -> _Program:
        key = hashlib.sha256(repr(case).encode()).hexdigest()
        if key not in self._programs:
            self._programs[key] = _Program(replay(case, rust=self._rust))
        return self._programs[key]

    # -- the report ------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """The session's numbers, JSON-ready.

        Returns:
            ``runs`` (replayable or not), ``programs`` (distinct cases),
            ``passed`` (at parity: every input made, every read compared),
            ``partial`` (every record agreed, some reads not compared: not
            parity), ``skipped``, ``failed``, ``incomplete`` (the capture did
            not reproduce the run: not judged); ``blockers`` (per unported
            instruction or ``host <method>`` input: the programs it blocks,
            and those it blocks ``alone``); ``not_compared`` (per read: the
            ``partial`` programs it was left out of); ``partial_programs``
            (tests and the reads not compared, per ``partial`` program);
            ``unreplayable`` (per reason: the runs); ``failures`` and
            ``incomplete_programs`` (tests and detail).
        """
        verdicts = [program.verdict for program in self._programs.values()]
        statuses = Counter(verdict.status for verdict in verdicts)
        blockers: dict[str, dict[str, int]] = {}
        for verdict in verdicts:
            for blocker in verdict.blockers:
                entry = blockers.setdefault(blocker, {"programs": 0, "alone": 0})
                entry["programs"] += 1
                entry["alone"] += len(verdict.blockers) == 1
        return {
            "runs": self._runs,
            "programs": len(verdicts),
            "passed": statuses["passed"],
            "partial": statuses["partial"],
            "skipped": statuses["skipped"],
            "failed": statuses["failed"],
            "incomplete": statuses["unreplayable"],
            "blockers": dict(sorted(blockers.items(), key=lambda kv: (-kv[1]["programs"], kv[0]))),
            "not_compared": _counted(v.not_compared for v in verdicts if v.status == "partial"),
            "partial_programs": [
                {"tests": program.tests, "not_compared": list(program.verdict.not_compared)}
                for program in self._of("partial")
            ],
            "unreplayable": dict(self._unreplayable.most_common()),
            "failures": [
                {"tests": program.tests, "detail": program.verdict.detail}
                for program in self._of("failed")
            ],
            "incomplete_programs": [
                {"tests": program.tests, "detail": program.verdict.detail}
                for program in self._of("unreplayable")
            ],
        }

    def _of(self, status: str) -> list[_Program]:
        return [p for p in self._programs.values() if p.verdict.status == status]

    def report(self) -> str:
        """The summary as text, for the test log."""
        s = self.summary()
        replayed = s["programs"]
        lines = [
            "Parity replay, Rust against Python through ReferenceModel (#343)",
            f"  ported: {s['passed']}/{replayed} programs ran at parity "
            f"({s['runs']} runs; partial {s['partial']}, skipped {s['skipped']}, "
            f"failed {s['failed']}, capture incomplete {s['incomplete']})",
        ]
        if s["unreplayable"]:
            lines.append(
                f"  not replayable through the API: {sum(s['unreplayable'].values())} runs"
            )
            lines += [f"    {count:5}  {reason}" for reason, count in s["unreplayable"].items()]
        if s["blockers"]:
            lines.append(
                "  unported instructions and host inputs: programs blocked (alone: the only blocker)"
            )
            lines += [
                f"    {name:24} {entry['programs']:5}  (alone {entry['alone']})"
                for name, entry in s["blockers"].items()
            ]
        if s["partial"]:
            lines.append(
                "  passed (partial), not counted as parity: every record agreed, "
                "these reads were not compared (Rust refuses them)"
            )
            groups = Counter(", ".join(p["not_compared"]) for p in s["partial_programs"])
            lines += [f"    {count:5} programs: {reads}" for reads, count in groups.items()]
        for program in s["incomplete_programs"]:
            lines.append(f"  NOT JUDGED {', '.join(program['tests'])}: {program['detail']}")
        for failure in s["failures"]:
            lines.append(f"  FAILED {', '.join(failure['tests'])}: {failure['detail']}")
        return "\n".join(lines)


def _inputs(state: IpuState) -> tuple[HostCall, ...] | Unreplayable:
    try:
        return inputs_of(state)
    except Unreplayable as reason:
        return reason


def _counted(groups: Iterator[tuple[str, ...]] | Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for group in groups:
        counts.update(group)
    return dict(counts.most_common())
