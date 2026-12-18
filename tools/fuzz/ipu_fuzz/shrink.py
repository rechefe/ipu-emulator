"""Shrink a failing fuzz case to a small one that still fails.

Greedy and deterministic: each pass tries smaller variants of the case in a
fixed order and keeps the first that still fails, until no pass makes it
smaller or a budget (tries, or wall-clock seconds) is spent; a spent budget
gives the smallest failing case so far. The passes, largest step first: drop
presets; drop runs of words (halves, quarters, ... single words); empty an op's
slot instance (NOP); lower each operand code (to 0, then halved); the pool's
first element format.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from ipu_fuzz.case import FuzzCase, Op
from ipu_isa.formats import ElementFormat

#: Whether a case still fails.
Failing = Callable[[FuzzCase], bool]

#: The most candidate cases one shrink tries.
MAX_TRIES = 2000
#: The most wall-clock seconds one shrink takes: well inside a test's timeout,
#: so a slow shrink still reports (README.md, "When it fails").
MAX_SECONDS = 300.0


@dataclass(frozen=True)
class Shrunk:
    """What a shrink reached.

    Attributes:
        case: The smallest failing case found (the input if nothing smaller fails).
        tries: The candidates tried.
        cut: ``None`` when no pass makes the case smaller; ``"tries"`` or
            ``"time"`` when that budget ran out first (``case`` is then the
            best so far).
    """

    case: FuzzCase
    tries: int
    cut: str | None


def _without_presets(case: FuzzCase) -> Iterator[FuzzCase]:
    for k in range(len(case.registers)):
        yield dataclasses.replace(case, registers=case.registers[:k] + case.registers[k + 1 :])
    for k in range(len(case.xmem)):
        yield dataclasses.replace(case, xmem=case.xmem[:k] + case.xmem[k + 1 :])


def _without_words(case: FuzzCase) -> Iterator[FuzzCase]:
    size = len(case.program)
    chunk = size
    while chunk >= 1:
        for start in range(0, size, chunk):
            program = case.program[:start] + case.program[start + chunk :]
            yield dataclasses.replace(case, program=program)
        chunk //= 2


def _with_word(case: FuzzCase, pc: int, word: tuple[Op, ...]) -> FuzzCase:
    return dataclasses.replace(case, program=case.program[:pc] + (word,) + case.program[pc + 1 :])


def _without_ops(case: FuzzCase) -> Iterator[FuzzCase]:
    for pc, word in enumerate(case.program):
        for k in range(len(word)):
            yield _with_word(case, pc, word[:k] + word[k + 1 :])


def _lower_operands(case: FuzzCase) -> Iterator[FuzzCase]:
    for pc, word in enumerate(case.program):
        for k, op in enumerate(word):
            for i, (name, code) in enumerate(op.operands):
                for lower in dict.fromkeys((0, code // 2)):
                    if lower < code:
                        operands = op.operands[:i] + ((name, lower),) + op.operands[i + 1 :]
                        new = dataclasses.replace(op, operands=operands)
                        yield _with_word(case, pc, word[:k] + (new,) + word[k + 1 :])


def _first_format(case: FuzzCase, formats: Sequence[ElementFormat]) -> Iterator[FuzzCase]:
    if formats and case.fmt is not formats[0]:
        yield dataclasses.replace(case, fmt=formats[0])


_PASSES = (_without_presets, _without_words, _without_ops, _lower_operands)


def shrink(
    case: FuzzCase,
    failing: Failing,
    formats: Sequence[ElementFormat],
    max_tries: int = MAX_TRIES,
    max_seconds: float = MAX_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> Shrunk:
    """The smallest failing case the passes reach from ``case``.

    Args:
        case: A failing case.
        failing: Whether a case fails.
        formats: The pool's element formats; the last pass tries the first.
        max_tries: The most candidates to try.
        max_seconds: The most seconds (by ``clock``) to spend.
        clock: The clock ``max_seconds`` is measured by.

    Returns:
        The shrunk case, the candidates tried and the budget that cut it short.
    """
    passes = (*_PASSES, lambda c: _first_format(c, formats))
    deadline = clock() + max_seconds
    tries = 0
    progress = True
    while progress:
        progress = False
        for step in passes:
            for candidate in step(case):
                if tries >= max_tries:
                    return Shrunk(case, tries, "tries")
                if clock() >= deadline:
                    return Shrunk(case, tries, "time")
                tries += 1
                if failing(candidate):
                    case, progress = candidate, True
                    break
            if progress:
                break
    return Shrunk(case, tries, None)
