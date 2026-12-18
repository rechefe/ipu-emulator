"""What the reference model reports about a run: its state and statistics.

Part of the reference-model API (``ipu_emu.reference``, ADR 0004), which
re-exports every name here; a tool imports them from there. They are split
out only to keep ``reference.py`` short.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from ipu_isa.faults import FaultId

__all__ = ["RunResult", "RunState", "Stats", "Status"]


class RunState(str, enum.Enum):
    """Whether the model runs, stopped normally, or stopped on a fault."""

    RUNNING = "running"
    HALTED = "halted"
    FAULTED = "faulted"


@dataclass(frozen=True)
class Status:
    """The model's run state.

    Attributes:
        state: Running (stepped and not stopped), halted (after reset, a
            program load, a HALT word, or a debugger quit that moved the PC
            past IMEM) or faulted.
        pc: The program counter; after a HALT word or a fault, that word's.
        fault: The fault, when faulted; else ``None``.
    """

    state: RunState
    pc: int
    fault: FaultId | None = None


@dataclass(frozen=True)
class RunResult:
    """How :meth:`ReferenceModel.run` ended.

    Attributes:
        status: The model's status when the run stopped.
        cycles: The words the run retired.
        quit: The debugger quit the run (:meth:`ReferenceModel.debug_run`:
            its callback returned ``QUIT``, or Ctrl-C); always ``False`` for
            :meth:`ReferenceModel.run` (1.3.0).
    """

    status: Status
    cycles: int
    quit: bool = False


@dataclass(frozen=True)
class Stats:
    """The run statistics since the program started (1.1.0).

    They count every word retired since the last :meth:`ReferenceModel.reset`
    or :meth:`ReferenceModel.load_program`, stepped or run (a faulting word
    retires nothing, so it adds nothing). They depend on operand values (a
    multiply by a constant 1.0 is an identity multiply), so a commit record
    does not carry them.

    Attributes:
        cycles: The words retired.
        mult_active_cycles: Words whose MULT slot was not NOP.
        acc_active_cycles: Words whose ACC slot was not NOP.
        xmem_reads: XMEM rows read.
        xmem_writes: XMEM rows written.
        mult_lane_ops: Multiplier lanes that carried data (passed the mask
            and lay within ``valid_elements``), summed over every multiply.
        mult_identity_lane_ops: The part of ``mult_lane_ops`` that multiplied
            by a constant 1.0 (data routing, not MACs).
        lane_occupancy: ``mult_lane_ops / (cycles * LANES)``; 0.0 before the
            first word.
        effective_mac_utilization: ``(mult_lane_ops - mult_identity_lane_ops)
            / (cycles * LANES)``, the fraction of peak MACs retired; 0.0
            before the first word.
    """

    cycles: int
    mult_active_cycles: int
    acc_active_cycles: int
    xmem_reads: int
    xmem_writes: int
    mult_lane_ops: int
    mult_identity_lane_ops: int
    lane_occupancy: float
    effective_mac_utilization: float
