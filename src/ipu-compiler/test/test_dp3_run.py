"""The compiled DP3 step runs on the emulator and matches torch.

The quarter-channel config (every op and seam of the real network, a few
minutes on the reference model): every step held to its kernel's golden, the
output to torch in float64.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.models import dp3
from ipu_compiler.planner import plan


def test_small_dp3_step_matches_torch():
    warnings.filterwarnings("ignore")
    torch.manual_seed(0)
    model = dp3.ConditionalUnet1D(dp3.SMALL)
    inputs = dp3.example_inputs(dp3.SMALL)
    covered = plan(capture(model, inputs))
    run = execute(covered, inputs, check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    assert len(run.steps) == len(covered.steps) == 102
    want = model.double()(*(x.double() for x in inputs)).detach().numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-4, atol=1e-5)
    assert run.host_writes == 2  # the timestep embedding: sin and cos
