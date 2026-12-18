"""What a debug run (``ReferenceModel.debug_run``) honours and reports.

The emulator's one seam for a debugger: the caller that shares these with a
frontend creates a :class:`RunControl` (or a subclass) and passes it in.
``ipu_emu.reference`` re-exports it (API 2.3.0).

A run touches its control only at its start, at each stop and at its end,
never per word: any backend can honour it without a per-cycle call into the
caller's language. It reads :attr:`RunControl.breakpoints` and
:attr:`RunControl.run_target` when it starts and again after each stop's
callback returns (the only times they may change), and writes the reported
fields through :meth:`RunControl.report_stop` and :meth:`RunControl.report_end`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

__all__ = ["RunControl"]


class RunControl:
    """Where a debug run stops, and what it last did.

    The breakpoints and the run target change only through the methods here;
    ``breakpoints`` is a read-only view. A subclass may check a change (the
    debugger's validates PCs) and then call these. The reported fields
    (:attr:`stop_reason`, :attr:`last_completed_pc`,
    :attr:`last_completed_instruction`) change only when the run reports.
    """

    def __init__(self) -> None:
        self._breakpoints: frozenset[int] = frozenset()
        self._run_target: int | None = None
        self._stop_reason = "paused"
        self._last_completed_pc: int | None = None
        self._last_completed_instruction: dict[str, int] | None = None

    # -- what the run honours ------------------------------------------------

    @property
    def breakpoints(self) -> frozenset[int]:
        """The PCs the run stops at, before their word runs."""
        return self._breakpoints

    def add_breakpoint(self, pc: int) -> None:
        """Stop at *pc*."""
        self._breakpoints = self._breakpoints | {pc}

    def remove_breakpoint(self, pc: int) -> None:
        """Stop no longer at *pc*; nothing happens if there is no breakpoint there."""
        self._breakpoints = self._breakpoints - {pc}

    def clear_breakpoints(self) -> None:
        """Remove every breakpoint."""
        self._breakpoints = frozenset()

    def set_breakpoints(self, pcs: Iterable[int]) -> None:
        """Replace the breakpoints with *pcs*."""
        self._breakpoints = frozenset(pcs)

    @property
    def run_target(self) -> int | None:
        """A PC to stop at once, or ``None``; the run clears it at its next
        stop and at its end."""
        return self._run_target

    def set_run_target(self, pc: int | None) -> None:
        """Stop once at *pc* (``None``: no target)."""
        self._run_target = pc

    # -- what the run reports ------------------------------------------------

    @property
    def stop_reason(self) -> str:
        """Why the run stopped last (``entry``, ``breakpoint``, ``run
        target``, ``step``, ``BREAK instruction``, joined by commas), or
        ``paused`` before the first stop."""
        return self._stop_reason

    @property
    def last_completed_pc(self) -> int | None:
        """The PC of the last word the run retired, as of its last report, or
        ``None`` before its first."""
        return self._last_completed_pc

    @property
    def last_completed_instruction(self) -> dict[str, int] | None:
        """That word, decoded (field name to value), or ``None``; a copy."""
        word = self._last_completed_instruction
        return None if word is None else dict(word)

    def report_stop(
        self,
        reason: str,
        last_completed_pc: int | None,
        last_completed_instruction: Mapping[str, int] | None,
    ) -> None:
        """The run stopped for *reason*: called by the run at each stop, before
        its callback. Records the reason and the last word this run retired
        (``None`` before its first), and clears the run target."""
        self._stop_reason = reason
        self._report_end(last_completed_pc, last_completed_instruction)

    def report_end(
        self, last_completed_pc: int | None, last_completed_instruction: Mapping[str, int] | None
    ) -> None:
        """The run ended (a ``HALT``, a fault, a quit or an error): called by
        the run once, last. Records the last word it retired and clears the
        run target; the stop reason stays."""
        self._report_end(last_completed_pc, last_completed_instruction)

    def _report_end(
        self, last_completed_pc: int | None, last_completed_instruction: Mapping[str, int] | None
    ) -> None:
        self._run_target = None
        self._last_completed_pc = last_completed_pc
        self._last_completed_instruction = (
            None if last_completed_instruction is None else dict(last_completed_instruction)
        )
