"""Allocation: no two live blocks share a row, rows are reused once free, a
plan that does not fit says so."""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest
import torch
from torch import nn

from ipu_compiler.allocate import AllocationError, Memory, allocate, blocks, verify
from ipu_compiler.capture import capture
from ipu_compiler.planner import Plan, plan

warnings.filterwarnings("ignore")


class Deep(nn.Module):
    """Eight Linears in a row: two activations live at a time."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(*(nn.Linear(128, 128) for _ in range(8)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _deep() -> Plan:
    return plan(capture(Deep(), (torch.randn(2, 64, 128),)))


def test_rows_are_reused_once_a_buffer_is_dead():
    covered = _deep()
    memory = allocate(covered)
    verify(covered, memory)
    total = sum(b.rows for b in blocks(covered))
    assert memory.peak < total / 3


def test_every_step_writes_only_rows_it_was_given():
    covered = _deep()
    memory = allocate(covered)
    for step in covered.steps:
        given = memory.regions[step.index]
        (out,) = step.outputs
        assert {"w", "b", out} <= set(given)
        assert ("x" in given) == (step.index == 0)  # resident but the model input
        assert given[out] == memory.base[step.outputs[out].buffer]


def test_a_plan_that_does_not_fit_names_the_rows_it_needs():
    covered = _deep()
    with pytest.raises(AllocationError, match=r"needs \d+ XMEM rows .*XMEM has 100"):
        allocate(covered, capacity=100)


def test_two_inputs_of_one_step_may_be_one_buffer():
    class Twice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.a(x)
            return self.b(h) + h

    covered = plan(capture(Twice(), (torch.randn(2, 8, 128),)))
    memory = allocate(covered)
    verify(covered, memory)
    last = covered.steps[-1]
    assert {e.tensor for e in last.inputs if e.kind == "resident"} == {"x", "r"}


def test_verify_names_two_live_blocks_on_one_row():
    covered = _deep()
    memory = allocate(covered)
    live = [b for b in blocks(covered) if b.first <= 1 <= b.last]
    a, b = live[0], live[1]
    clash = Memory(dict(memory.base), memory.regions, memory.peak, memory.capacity)
    clash.base[b.name] = clash.base[a.name]
    with pytest.raises(AllocationError, match="are live together"):
        verify(covered, clash)


def test_verify_names_a_read_past_its_buffer():
    covered = _deep()
    memory = allocate(covered)
    step = covered.steps[1]
    edge = step.inputs[0]  # x: the first Linear's output, read in place
    step.inputs[0] = replace(edge, first_row=1)  # one row past the buffer's end
    with pytest.raises(AllocationError, match=f"step 1 reads x: rows 1..{edge.rows}"):
        verify(covered, memory)
