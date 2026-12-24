"""Whether a step waits for its arithmetic or for DRAM.

A step's compute time is its predicted cycles (or a run's). Its memory time is
the DRAM rows its tables move (:func:`ipu_compiler.memory.bank_scan`) at the
rate :class:`~ipu_compiler.memory.Hardware` assumes, reads and writes sharing
it. With the DMA working while the kernel runs, the step takes the longer of
the two, and that one *bounds* it; with no overlap at all, their sum.

An estimate, not a simulation: the DMA moves a table's own rows (not its last
bank's empty ones) at the full rate. Neither the wait for a first bank to fill
nor the DMA's setup is in it, and the host's own reads and writes are not either.

A streamed table is charged whole at each repetition, the rows the kernel skips
too. A step charged more rows than it has cycles, which read one each at most,
is marked (:attr:`Bound.skips`): its memory time is an upper bound, and
:attr:`Bound.least` the time of the rows it can read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from ipu_compiler.memory import Hardware, StepTables, in_place_of
from ipu_compiler.units import Choice

__all__ = ["Bound", "Option", "bounds", "options"]


@dataclass(frozen=True)
class Bound:
    """One step's compute and memory time, in cycles.

    Attributes:
        compute: Its cycles; ``None`` when no model predicts them.
        dram_bytes: The bytes it moves to and from DRAM.
        memory: The cycles they take.
        least: The cycles they take when no more rows are read than ``compute`` has cycles.
    """

    step: StepTables
    compute: float | None
    dram_bytes: int
    memory: float
    least: float

    @property
    def by(self) -> Literal["compute", "memory", "unknown"]:
        """What the step waits for."""
        if self.compute is None:
            return "unknown"
        return "memory" if self.memory > self.compute else "compute"

    @property
    def skips(self) -> bool:
        """Whether rows are charged that the kernel cannot read (:attr:`least`)."""
        return self.least < self.memory

    @property
    def needs(self) -> float | None:
        """The DRAM bytes a cycle below which memory bounds the step."""
        return self.dram_bytes / self.compute if self.compute else None

    @property
    def cycles(self) -> float:
        """Its time with the DMA overlapped (the memory time alone where the compute is unknown)."""
        return max(self.compute or 0.0, self.memory)


def bounds(
    tables: Sequence[StepTables], hw: Hardware, measured: Mapping[int, int] | None = None
) -> list[Bound]:
    """Each step's :class:`Bound`, under ``hw``'s DRAM rate.

    Args:
        tables: The steps' tables (:func:`~ipu_compiler.memory.bank_scan`).
        hw: The hardware assumed.
        measured: Cycles of an emulator run by step index, used before the predicted.
    """
    measured = measured or {}
    return [_bound(st, measured.get(st.step.index, st.step.predicted), hw) for st in tables]


def _bound(st: StepTables, compute: float | None, hw: Hardware) -> Bound:
    moved = (st.dram_reads + st.dram_writes) * hw.row_bytes
    read = st.dram_reads if compute is None else min(st.dram_reads, compute)
    least = (read + st.dram_writes) * hw.row_bytes / hw.dram_rate
    return Bound(st, compute, moved, moved / hw.dram_rate, least)


@dataclass(frozen=True)
class Option:
    """What a step would cost run by one of its choices, the others as they are."""

    choice: Choice
    bound: Bound

    @property
    def cycles(self) -> float | None:
        """The step's time with the DMA overlapped, and its hand-overs'
        conversions; ``None`` without a cycle model."""
        return None if self.bound.compute is None else self.bound.cycles + self.choice.conversion

    @property
    def runs(self) -> bool:
        """Whether it needs no host work and fits the banks and table IDs."""
        return not self.choice.host_rows and not self.bound.step.errors


def options(st: StepTables, hw: Hardware) -> list[Option]:
    """Each choice of ``st``'s step, the one that runs first: its predicted
    cycles and the DRAM time of its own tables in the banks ``st`` leaves it
    (:func:`~ipu_compiler.memory.in_place_of`). None for a step with one choice."""
    found = [
        Option(c, _bound(st if c.chosen else in_place_of(st, c, hw), c.predicted, hw))
        for c in st.step.choices
    ]
    return sorted(found, key=lambda o: not o.choice.chosen)
