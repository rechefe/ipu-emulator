"""Cost-aware selection: a claim's variants ranked by their kernels' predicted
cycles, and the layout pass weighing those cycles against rows through the
host."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import torch
from blocks import CASES
from torch import nn

from ipu_compiler import cost
from ipu_compiler.capture import Graph, capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import Plan, fold_constants, legalize, plan
from ipu_compiler.report import render
from ipu_compiler.selection import Selection, select
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")

#: Blocks with a claim of more than one variant, every one with a model.
RANKED = ["cnn", "mobilevit"]


def _graph(name: str) -> Graph:
    module, shape, _ = CASES[name]
    torch.manual_seed(0)
    return capture(module().eval(), (torch.randn(*shape),))


def _selected(name: str) -> tuple[Graph, Selection]:
    """The block's graph as :func:`plan` selects over it, and the selection."""
    registry = default_registry()
    graph = legalize(fold_constants(_graph(name))[0], registry, "fp32")
    return graph, select(graph, registry, "fp32")


def _host_rows(p: Plan) -> int:
    return sum(e.rows for _, e in p.seams())


def _predicted(p: Plan) -> float:
    """The plan's predicted cycles; infinite when a step has no prediction
    (a plan is not cheaper for a kernel the model cannot price)."""
    return sum(float("inf") if s.predicted is None else s.predicted for s in p.steps)


def test_predicted_is_none_without_a_model_or_a_parameter():
    assert cost.predicted("no_such_kernel", {}) is None
    name = next(k for k in ("gemm_tm", "softmax_rows") if cost.known(k))
    assert cost.predicted(name, {}) is None
    records = json.loads(cost.DATA_FILE.read_text(encoding="utf-8"))["kernels"]
    unfitted = next(k for k, r in records.items() if "terms" not in r)
    assert cost.predicted(unfitted, {}) is None  # in the file, no model


@pytest.mark.parametrize("name", RANKED)
def test_a_ranked_block_has_a_claim_cycles_decide(name):
    """So the next test is not vacuous there: some claim has two variants,
    every one predicted, at different cycles."""
    _, selection = _selected(name)
    decided = [
        c
        for c in selection.claims.values()
        if len(c.variants) > 1
        and None not in (cycles := [v.cycles for v in c.variants])
        and len(set(cycles)) > 1
    ]
    assert decided, f"{name}: no claim is decided by cycles"


@pytest.mark.parametrize("name", [*RANKED, "llama", "cat_in"])
def test_no_cycles_saved_buys_a_row_through_the_host(name):
    graph = _graph(name)
    covered, reference = plan(graph), plan(graph, cycles=False)
    assert _host_rows(covered) == _host_rows(reference)
    assert _predicted(covered) <= _predicted(reference)


def test_the_report_gives_the_predicted_cycles():
    text = render(plan(_graph("mlp")))
    assert "predicted (~):" in text


class CatConv(nn.Module):
    """Two 3x3 convolutions concatenated along the height, read by a 1x1."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 3, padding=1)
        self.b = nn.Conv2d(channels, channels, 3, padding=1)
        self.c = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.c(torch.cat([self.a(x), self.b(y)], dim=2))


def test_layout_sees_the_host_concatenation_its_choices_cause():
    """At 64 channels, 8x8, the parts' fastest kernel stores two pixels a row,
    which the 1x1's fastest does not read: the concat step copies whole rows in
    the reader's storage, so layout picks kernels that agree rather than send
    the parts through the host."""
    torch.manual_seed(0)
    model = CatConv(64).eval()
    x, y = torch.randn(1, 64, 8, 8), torch.randn(1, 64, 8, 8)
    covered = plan(capture(model, (x, y)))
    assert covered.host_ops == [] and covered.seams() == []
    assert sum(s.kernel == "concat_rows" for s in covered.steps) == 1
    run = execute(covered, [x, y], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = model.double()(x.double(), y.double()).detach().numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-5, atol=1e-4)
