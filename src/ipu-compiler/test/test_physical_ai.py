"""Blocks of robot policies and world models (:mod:`physical_ai`): masks,
per-head norms, adaLN and FiLM, recurrent cells, resampling, small batches of
images and the actions' own arithmetic. Each is fully on kernels (no host op,
no repack; a run-time mask's limit aside) and equal to torch; what no kernel does stays on the host."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from physical_ai import CASES, HOST

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")


@pytest.mark.parametrize("name", CASES)
def test_the_block_is_all_kernels_and_computes_what_torch_does(name):
    torch.manual_seed(0)
    model, x = CASES[name]()
    covered = plan(capture(model.eval(), x))
    # A run-time mask is limited on the host, which writes it once: nothing else.
    masks = int(name.endswith("at run time"))
    assert [u.node.op for u in covered.host_ops] == ["aten.clamp.default"] * masks
    assert [edge.kind for _, edge in covered.seams()] == ["host_compute"] * masks
    run = execute(covered, x, check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        want = model.double()(*(t.double() for t in x)).numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-5, atol=1e-5 * max(1, abs(want).max()))


@pytest.mark.parametrize("name", HOST)
def test_what_no_kernel_does_stays_on_the_host_and_is_right(name):
    torch.manual_seed(0)
    model, x = HOST[name]()
    if name == "a mask of each batch's own":
        x[1][1, 0, 3, 0] = False
    covered = plan(capture(model.eval(), x))
    assert covered.host_ops
    run = execute(covered, x, check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        want = model.double()(*(t.double() if t.is_floating_point() else t for t in x)).numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-5, atol=1e-5)
