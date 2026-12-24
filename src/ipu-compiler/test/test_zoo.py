"""Every graph file in ``graphs/`` plans as ``expected_gaps.EXPECTED`` says:
the kernel steps, and exactly the ops the host runs (both ways: a new gap and
a closed one fail)."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from expected_gaps import EXPECTED

from ipu_compiler import archive
from ipu_compiler.allocate import allocate
from ipu_compiler.capture import from_program
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")

GRAPHS = Path(__file__).parent.parent / "graphs"


def test_every_graph_file_has_an_expectation_and_back():
    assert {p.stem for p in GRAPHS.glob("*.pt2")} == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_the_plan_is_the_expected_one(name):
    loaded = archive.load(GRAPHS / f"{name}.pt2")
    covered = plan(from_program(loaded.program))
    want = EXPECTED[name]
    assert dict(covered.gaps()) == want.host
    assert len(covered.steps) == want.steps
    allocate(covered)  # it fits (allocate verifies: no two live blocks share a row)
