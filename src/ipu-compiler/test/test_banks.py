"""The banks: a streamed table's window, hand-overs resident or spilled by the
linear scan, a step that cannot fit failing the allocation."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from blocks import CASES
from torch import nn

from ipu_compiler.allocate import AllocationError, allocate
from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.memory import Hardware, bank_scan
from ipu_compiler.planner import Plan, plan

warnings.filterwarnings("ignore")


class Skip(nn.Module):
    """``a`` is read by the first Linear after it and again at the end: it
    lives across every step between."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(128, 128)
        self.layers = nn.Sequential(*(nn.Linear(128, 128) for _ in range(4)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.first(x)
        return self.layers(a) + a


def _plan(module: nn.Module, *shape: int) -> Plan:
    torch.manual_seed(0)
    return plan(capture(module.eval(), (torch.randn(*shape),)))


def test_window_rule():
    """The decided rule: 1 active bank with no reach back, else the banks it
    reaches but at least 2; plus the prefetch bank."""
    hw = Hardware()
    assert [hw.window(j) for j in (0, 1, 500, 1024, 1025, 3000)] == [2, 3, 3, 3, 3, 4]
    strict = Hardware(reach="strict")
    assert [strict.window(j) for j in (0, 500, 3000)] == [2, 3, 5]


def test_hand_overs_stay_resident_when_they_fit():
    covered = _plan(Skip(), 2, 64, 128)
    tables = bank_scan(covered)
    assert not any(st.errors for st in tables)
    handed = [t for st in tables for t in st.tables if t.source == "resident"]
    assert handed and all(t.resident for t in handed)
    assert all(t.dram_reads == 0 for t in handed)


def test_the_scan_spills_what_does_not_fit():
    """With the banks the all-spilled plan needs, keeping every hand-over
    resident does not fit: the scan spills some, and the plan still fits."""
    covered = _plan(Skip(), 2, 2048, 128)  # every activation 4 banks
    need = max(st.banks for st in bank_scan(covered, Hardware(handover=False)))
    assert max(st.banks for st in bank_scan(covered)) > need  # all resident: too many
    tight = Hardware(banks=need)
    tables = bank_scan(covered, tight)
    assert not any(st.errors for st in tables)
    assert max(st.banks for st in tables) <= need
    spilled = [t for st in tables for t in st.tables if t.source == "resident" and not t.resident]
    assert spilled
    assert all(t.dram_reads for t in spilled)


def test_a_step_that_cannot_fit_fails_the_allocation():
    covered = _plan(Skip(), 2, 64, 128)
    with pytest.raises(AllocationError, match="banks"):
        allocate(covered, hw=Hardware(banks=2))


def test_a_prefetch_gives_way_to_the_step_that_runs():
    """With the banks the steps' own tables need, the next step's first fetch
    has none: it waits, and the plan fits; one bank fewer does not."""
    covered = _plan(Skip(), 2, 64, 128)
    alone = bank_scan(covered, Hardware(handover=False, prefetch_next=False))
    need = max(st.banks for st in alone)
    tables = bank_scan(covered, Hardware(banks=need))
    assert not any(st.errors for st in tables)
    assert any(st.unfetched for st in tables)
    assert max(st.banks for st in tables) <= need
    assert any(st.errors for st in bank_scan(covered, Hardware(banks=need - 1)))


def test_one_value_read_twice_is_one_table():
    """``conv(y) + y``: ``x`` and ``r`` are the same rows, one table under two CRs."""
    make, shape, _ = CASES["cnn"]
    covered = _plan(make(), *shape)
    st = next(st for st in bank_scan(covered) if any(t.tensor == "r" for t in st.tables))
    r = next(t for t in st.tables if t.tensor == "r")
    assert r.same_as == "x" and r.banks == 0
    assert st.ids == len(st.tables) - 1 + st.held_ids


class Prefixes(nn.Module):
    """Two slices of one Linear's output, both from its first row, read by one
    step (its input and its residual)."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(64, 64), nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.a(x)
        return self.b(t[0:8]) + t[:, :64][0:8]


def test_reads_of_one_buffer_are_one_table_of_their_rows():
    torch.manual_seed(0)
    model, x = Prefixes().eval(), torch.randn(16, 64)
    covered = plan(capture(model, (x,)))
    st = next(st for st in bank_scan(covered) if any(t.tensor == "r" for t in st.tables))
    tables = {t.tensor: t for t in st.tables}
    shared = [t for t in tables.values() if t.same_as is not None]
    assert shared and all(t.banks == 0 for t in shared)
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        np.testing.assert_allclose(run.outputs[0], model(x).numpy(), atol=1e-5)


class Offset(nn.Module):
    """A slice of a Linear's output past its first row."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(64, 64), nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x)[4:12])


def test_a_read_past_a_buffers_first_row_is_copied_to_a_table_of_its_own():
    """A table starts at its buffer's first bank: ``permute_rows`` walks the
    buffer from there and copies the rows past it."""
    torch.manual_seed(0)
    model, x = Offset().eval(), torch.randn(16, 64)
    covered = plan(capture(model, (x,)))
    assert covered.seams() == []
    (copy,) = [s for s in covered.steps if s.kernel == "permute_rows"]
    assert copy.case.params["start"] > 0
    run = execute(covered, [x], check=True)
    assert run.host_writes == 0
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        np.testing.assert_allclose(run.outputs[0], model(x).numpy(), atol=1e-5)


def test_a_spill_a_later_one_made_needless_is_undone():
    """At 9 banks the llama block fits with one hand-over spilled; the scan
    spills two on its way there, and the first goes back to its banks."""
    make, shape, _ = CASES["llama"]
    tables = bank_scan(_plan(make(), *shape), Hardware(banks=9))
    assert all(not st.errors for st in tables)
    spilled = [t for st in tables for t in st.tables if t.source == "resident" and not t.resident]
    assert len(spilled) == 1
