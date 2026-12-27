"""Layout assignment: the PBQP solver against brute force, and a plan whose
step-by-step choice would repack."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler.capture import capture
from ipu_compiler.layout import solve
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")


def _brute(costs, edges):
    names = sorted(costs)
    best = None
    for choice in itertools.product(*(range(len(costs[n])) for n in names)):
        pick = dict(zip(names, choice, strict=True))
        total = sum(costs[n][pick[n]] for n in names)
        total += sum(m[pick[u], pick[v]] for (u, v), m in edges.items())
        best = total if best is None else min(best, total)
    return best


def _total(costs, edges, pick):
    return sum(costs[n][pick[n]] for n in costs) + sum(
        m[pick[u], pick[v]] for (u, v), m in edges.items()
    )


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("shape", ["chain", "tree", "cycle"])
def test_pbqp_is_exact_where_every_variable_has_two_neighbours_or_fewer(seed, shape):
    rng = np.random.default_rng(seed)
    names = [f"n{i}" for i in range(6)]
    costs = {n: rng.integers(0, 5, size=rng.integers(1, 4)).astype(float) for n in names}
    pairs = {
        "chain": list(itertools.pairwise(names)),
        "tree": [("n0", "n1"), ("n0", "n2"), ("n1", "n3"), ("n1", "n4"), ("n2", "n5")],
        "cycle": [*itertools.pairwise(names), ("n0", "n5")],
    }[shape]
    edges = {
        (u, v): rng.integers(0, 9, size=(len(costs[u]), len(costs[v]))).astype(float)
        for u, v in pairs
    }
    assert _total(costs, edges, solve(costs, edges)) == _brute(costs, edges)


def test_pbqp_with_a_dense_graph_still_chooses_every_variable():
    rng = np.random.default_rng(0)
    names = [f"n{i}" for i in range(5)]
    costs = {n: rng.random(3) for n in names}
    edges = {(u, v): rng.random((3, 3)) for u, v in itertools.combinations(names, 2)}
    pick = solve(costs, edges)
    assert set(pick) == set(names)
    assert _total(costs, edges, pick) <= _brute(costs, edges) * 1.5  # RN: a heuristic


class AddThenRowNorm(nn.Module):
    """``a + b`` of ``[1, C, T]``, then a LayerNorm over T: the add has a
    time-major variant (preferred: DP3's) and a token-rows one; only the
    rows one stores its sum as the LayerNorm reads it."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(128)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.norm(a + b)


def test_a_variant_is_chosen_for_its_reader_not_only_its_inputs():
    x = torch.randn(1, 16, 128)
    covered = plan(capture(AddThenRowNorm(), (x, x.clone())))
    assert [s.kernel for s in covered.steps] == ["gated_residual_rows", "layernorm_rows"]
    assert covered.steps[0].match.label.startswith("add ")  # the rows variant
    assert covered.seams() == []
