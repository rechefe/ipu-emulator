"""Execution controls shared by debugger frontends, independent of curses."""

from __future__ import annotations

from collections.abc import Iterable

from ipu_debug.errors import DebugError
from ipu_emu.reference import RunControl
from ipu_isa.geometry import INST_MEM_WORDS


def validate_pc(pc: int) -> int:
    """*pc*, when it names an instruction memory word.

    Raises:
        DebugError: *pc* is outside instruction memory.
    """
    if not 0 <= pc < INST_MEM_WORDS:
        raise DebugError(f"PC must be between 0 and {INST_MEM_WORDS - 1}")
    return pc


class DebugControl(RunControl):
    """A debug run's controls as its frontends change them.

    Every change to the breakpoints or to a user-chosen PC goes through a
    method here, which validates it and then uses ``RunControl``'s public
    mutators; ``breakpoints`` is a read-only view. Whoever starts the run
    creates one and gives it to both the run
    (``ReferenceModel.debug_run(..., control=...)``) and its frontends.
    """

    def add_breakpoint(self, pc: int) -> None:
        super().add_breakpoint(validate_pc(pc))

    def remove_breakpoint(self, pc: int) -> None:
        """Remove the breakpoint at *pc*; nothing happens if there is none."""
        super().remove_breakpoint(validate_pc(pc))

    def set_breakpoints(self, pcs: Iterable[int]) -> None:
        super().set_breakpoints([validate_pc(pc) for pc in pcs])

    def toggle_breakpoint(self, pc: int) -> bool:
        """Flip the breakpoint at *pc*; return whether it is now set."""
        enabled = validate_pc(pc) not in self.breakpoints
        if enabled:
            self.add_breakpoint(pc)
        else:
            self.remove_breakpoint(pc)
        return enabled

    def run_until(self, pc: int, current_pc: int) -> bool:
        """Arm a one-stop target; return whether execution should resume."""
        validate_pc(pc)
        self.set_run_target(pc if pc != current_pc else None)
        return pc != current_pc
