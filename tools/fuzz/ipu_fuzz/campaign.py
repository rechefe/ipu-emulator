"""A fuzz campaign: cases drawn from one seed, run on both backends until a
budget is spent or a case fails; a failure is shrunk, reported and saved as a
case file for the regression corpus.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ipu_emu.reference import ReferenceModel
from ipu_fuzz.case import FuzzCase, draw_case
from ipu_fuzz.compare import (
    ENDINGS,
    Capabilities,
    CaseResult,
    Divergence,
    FuzzModel,
    ModelFactory,
    compare_case,
    probe_capabilities,
)
from ipu_fuzz.pool import Pool
from ipu_fuzz.shrink import MAX_SECONDS, shrink
from ipu_isa.formats import ElementFormat

#: The retirement gate's fuzz budget (planning/rust-port D14): 0 mismatches
#: in this many cycles.
GATE_CYCLES = 10_000_000
#: Where the regression corpus lives, from the workspace root.
CORPUS_DIR = "tools/fuzz/corpus"
#: The most cases in a row that may compare 0 cycles: past it every load (or
#: preset) is refused alike, so a cycle budget would never be spent.
MAX_IDLE_CASES = 100


class StalledCampaignError(RuntimeError):
    """A campaign's cases stopped comparing any cycles (:data:`MAX_IDLE_CASES`)."""


def log_now(text: str) -> None:
    """Print ``text`` to stderr at once: a later timeout cannot lose it."""
    print(text, file=sys.stderr, flush=True)


def python_backend(fmt: ElementFormat) -> FuzzModel:
    """A Python-backend model: the expected results."""
    return ReferenceModel(fmt, backend="python")


def rust_backend(fmt: ElementFormat) -> FuzzModel:
    """A Rust-backend model: the backend under test."""
    return ReferenceModel(fmt, backend="rust")


@dataclass(frozen=True)
class Budget:
    """When a campaign stops: after ``cycles`` compared words or ``cases``
    cases, whichever comes first (``None``: no limit of that kind)."""

    cycles: int | None = None
    cases: int | None = None

    def spent(self, cycles: int, cases: int) -> bool:
        """Whether a campaign that has run this much stops."""
        return (self.cycles is not None and cycles >= self.cycles) or (
            self.cases is not None and cases >= self.cases
        )


@dataclass(frozen=True)
class Failure:
    """A failing case, before and after shrinking.

    Attributes:
        original: The case as drawn.
        shrunk: The smallest case that still fails.
        divergence: The shrunk case's first difference.
        tries: The candidates the shrinker ran.
        cut: The shrinker budget (``tries`` or ``time``) that stopped it
            before it finished, or ``None``.
        presets_applied: Whether the presets were written (``Capabilities``).
    """

    original: FuzzCase
    shrunk: FuzzCase
    divergence: Divergence
    tries: int
    cut: str | None = None
    presets_applied: bool = True

    def text(self) -> str:
        """The report of the failure: origin, the difference, the shrunk case."""
        origin = dict(self.original.origin)
        stopped = f" (its {self.cut} budget ran out: the smallest so far)" if self.cut else ""
        return (
            f"FUZZ MISMATCH (seed {origin.get('seed')}, case {origin.get('case')}): "
            f"{self.divergence}\n"
            f"shrunk from {len(self.original.program)} to {len(self.shrunk.program)} words "
            f"in {self.tries} tries{stopped}:\n{self.shrunk.listing(self.presets_applied)}"
        )

    def save(self, directory: Path) -> Path:
        """Write the shrunk case as a corpus case file in ``directory``.

        Returns:
            The file's path.
        """
        origin = dict(self.original.origin)
        origin["divergence"] = str(self.divergence)
        case = FuzzCase(
            self.shrunk.fmt, self.shrunk.program, self.shrunk.registers, self.shrunk.xmem, origin
        )
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"seed{origin.get('seed')}-case{origin.get('case')}.json"
        path.write_text(case.dumps(), encoding="utf-8")
        return path


@dataclass(frozen=True)
class Report:
    """What a campaign did.

    Attributes:
        seed: Its seed.
        first: Its first case's number.
        cases: The cases run.
        cycles: The words compared, over every case.
        pool: The instructions it drew (``slot MNEMONIC``), NOPs aside.
        capabilities: What it compared beyond running programs.
        failure: The first failing case, shrunk; ``None`` when all agreed.
        endings: How many cases ended each way (``compare.ENDINGS``).
        retired: How many times each pool instruction was in a retired word.
        retired_cases: How many cases retired each pool instruction at least once.
    """

    seed: int
    first: int
    cases: int
    cycles: int
    pool: tuple[str, ...]
    capabilities: Capabilities
    failure: Failure | None
    endings: Mapping[str, int] = field(default_factory=dict)
    retired: Mapping[str, int] = field(default_factory=dict)
    retired_cases: Mapping[str, int] = field(default_factory=dict)

    def _retired(self, name: str) -> str:
        return f"{name} {self.retired.get(name, 0)}/{self.retired_cases.get(name, 0)}"

    def summary(self) -> str:
        """A few lines for the test log: what ran, and progress to the gate."""
        verdict = "MISMATCH" if self.failure else "0 mismatches"
        share = 100 * self.cycles / GATE_CYCLES
        return (
            f"fuzz seed {self.seed}, cases {self.first}..{self.first + self.cases - 1}: "
            f"{self.cases} cases, {self.cycles:,} cycles compared, "
            f"{verdict}\n"
            f"case endings: {', '.join(f'{e} {self.endings.get(e, 0)}' for e in ENDINGS)}\n"
            f"this run's cycles toward the {GATE_CYCLES:,}-cycle gate (D14): "
            f"{self.cycles:,} ({share:.2f}%)\n"
            f"pool ({len(self.pool)} instructions besides NOP): {', '.join(self.pool) or '-'}\n"
            "retired (times/cases): "
            f"{', '.join(self._retired(n) for n in self.pool) or '-'}\n"
            f"compared: {self.capabilities.compared()}"
        )


class Campaign:
    """Runs cases on two backends; the Python one gives the expected results.

    Args:
        pool: What cases are drawn from.
        expected: Makes the Python backend's model.
        other: Makes the model of the backend under test.
        log: Where a failure is reported the moment it is found, before the
            shrinker runs.
        shrink_seconds: The shrinker's wall-clock budget.
    """

    def __init__(
        self,
        pool: Pool,
        expected: ModelFactory = python_backend,
        other: ModelFactory = rust_backend,
        log: Callable[[str], None] = log_now,
        shrink_seconds: float = MAX_SECONDS,
    ) -> None:
        self.pool = pool
        self.expected = expected
        self.other = other
        self.log = log
        self.shrink_seconds = shrink_seconds
        self.capabilities = probe_capabilities(expected, other)

    def compare(self, case: FuzzCase) -> CaseResult:
        """Run one case on both backends."""
        return compare_case(case, self.expected, self.other, self.capabilities)

    def shrink(self, case: FuzzCase) -> Failure:
        """Shrink a failing case and report it.

        Raises:
            ValueError: ``case`` does not fail.
        """
        shrunk = shrink(
            case,
            lambda c: self.compare(c).divergence is not None,
            self.pool.formats,
            max_seconds=self.shrink_seconds,
        )
        divergence = self.compare(shrunk.case).divergence
        if divergence is None:
            raise ValueError("the case does not fail")
        return Failure(
            case, shrunk.case, divergence, shrunk.tries, shrunk.cut, self.capabilities.presets
        )

    def run(self, seed: int, budget: Budget, first: int = 0) -> Report:
        """Draw and run cases ``first, first + 1, ...`` of ``seed`` until
        ``budget`` is spent or one fails.

        Raises:
            StalledCampaignError: :data:`MAX_IDLE_CASES` cases in a row
                compared 0 cycles.
        """
        cases = cycles = idle = 0
        endings: Counter[str] = Counter()
        retired: Counter[str] = Counter()
        retired_cases: Counter[str] = Counter()
        failure = None
        while not budget.spent(cycles, cases):
            case = draw_case(self.pool, seed, first + cases)
            result = self.compare(case)
            cases += 1
            cycles += result.cycles
            endings[result.ending] += 1
            retired.update(result.retired)
            retired_cases.update(result.retired.keys())
            if result.divergence is not None:
                self.log(
                    f"FUZZ MISMATCH (seed {seed}, case {first + cases - 1}), before shrinking: "
                    f"{result.divergence}\n{case.listing(self.capabilities.presets)}"
                )
                failure = self.shrink(case)
                break
            idle = idle + 1 if result.cycles == 0 else 0
            if idle >= MAX_IDLE_CASES:
                raise StalledCampaignError(
                    f"seed {seed}: cases {first + cases - idle}..{first + cases - 1} compared "
                    f"0 cycles each (endings so far: {dict(endings)}): every load or preset "
                    "is refused, so the cycle budget is never spent"
                )
        names = self.pool.names()
        return Report(
            seed,
            first,
            cases,
            cycles,
            names,
            self.capabilities,
            failure,
            dict(endings),
            dict(retired),
            dict(retired_cases),
        )


def failure_dir() -> Path:
    """Where a failing case is saved: a test's undeclared outputs, the
    workspace's corpus under ``bazel run``, else the working directory."""
    outputs = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if outputs:
        return Path(outputs)
    workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    return Path(workspace) / CORPUS_DIR if workspace else Path.cwd()


def failure_message(failure: Failure, saved: Path) -> str:
    """The failure report, and how to add the saved case to the corpus."""
    return (
        f"{failure.text()}\n\nsaved: {saved}\n"
        f"add it to the regression corpus: copy it to {CORPUS_DIR}/ (README.md, 'Corpus')"
    )
