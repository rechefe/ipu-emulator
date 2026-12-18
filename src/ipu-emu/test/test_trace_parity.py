"""The trace comparison of ``trace_parity`` (#351): the same bytes pass, and
an injected difference in a record or a result is found and named.

The real comparison of every replayed program runs in ``test_rust_traces``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from parity_replay import Case, HostCall, python_model
from trace_parity import counts, trace_difference

from ipu_as.lark_tree import assemble
from ipu_emu.reference import NotYetPortedError, ReferenceModel, RunResult
from ipu_isa.formats import ElementFormat

LOOP = "SET LR2 CR6 ;;\nloop:\nINC LR0 1 ;;\nBLT.S LR0 LR2 loop ; BREAK ;;\nHALT ;;"


def _case(asm: str = LOOP, budget: int = 100) -> Case:
    preset = HostCall("write_register", ("cr", 5, 6))
    return Case(ElementFormat.NX8, tuple(assemble(asm)), (preset,), budget)


class _Shifted(ReferenceModel):
    """Writes each traced record with ``pc_after`` off by one."""

    def run(self, max_cycles: int | None = None, *, trace: Any = None) -> RunResult:
        class Writer:
            def write(self, record: Any) -> None:
                trace.write(dataclasses.replace(record, pc_after=record.pc_after + 1))

        return super().run(max_cycles, trace=None if trace is None else Writer())


class _Late(ReferenceModel):
    """Reports one more cycle than it ran."""

    def run(self, max_cycles: int | None = None, *, trace: Any = None) -> RunResult:
        result = super().run(max_cycles, trace=trace)
        return dataclasses.replace(result, cycles=result.cycles + 1)


def test_the_same_backend_traces_the_same_bytes():
    assert trace_difference(_case(), python_model) is None


def test_the_rust_backend_traces_a_loop_the_same_bytes():
    assert trace_difference(_case()) is None


def test_a_run_cut_by_its_budget_traces_the_same_bytes():
    assert trace_difference(_case(budget=4)) is None  # F-9 at the budget


def test_a_record_difference_names_the_first_differing_line():
    difference = trace_difference(_case(), lambda fmt: _Shifted(fmt, backend="python"))
    assert difference is not None
    assert difference.startswith("trace line 1:")  # line 0 is the header


def test_a_result_difference_is_found():
    difference = trace_difference(_case(), lambda fmt: _Late(fmt, backend="python"))
    assert difference is not None
    assert difference.startswith("traced run:")


def test_a_program_neither_backend_traces_is_not_compared():
    before = counts()
    unloadable = Case(ElementFormat.NX8, tuple(assemble(LOOP)) * 2000, (), 100)  # past IMEM
    assert trace_difference(unloadable) is None
    after = counts()
    assert after["not compared"] == before["not compared"] + 1
    assert after["compared"] == before["compared"]


#: A LOAD-slot program: Rust runs it, but not its alias profile.
LOADS = "LD.MULT R0 LR0 CR3 ;;\nLD.MASK LR0 CR3 ;;\nHALT ;;"


def test_a_program_whose_profile_rust_has_not_ported_is_traced_with_no_profile():
    before = counts()
    assert trace_difference(_case(LOADS)) is None
    after = counts()
    assert after["profiles not ported"] == before["profiles not ported"] + 1
    assert after["compared"] == before["compared"] + 1


def test_a_record_difference_is_found_with_no_profile():
    class _ShiftedUnprofiled(_Shifted):
        """Refuses the alias profile as the Rust backend does for LOAD."""

        def attach_alias_profile(self, profile: Any) -> None:
            raise NotYetPortedError("the alias profile of load LD.MULT")

    difference = trace_difference(
        _case(LOADS), lambda fmt: _ShiftedUnprofiled(fmt, backend="python")
    )
    assert difference is not None
    assert difference.startswith("trace line 1:")
