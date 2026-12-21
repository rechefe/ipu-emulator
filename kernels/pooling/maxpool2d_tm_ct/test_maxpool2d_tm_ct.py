"""maxpool2d_tm_ct: an output a broken kernel could not produce, the cycle
count, and the one-binary rule.

The golden comparison alone would pass a kernel that zero-pads (the inputs
are signed, so a zero pad wins at the edges) or pools only the first tile's
channels; the guards fail both.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import at_values, inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32

#: DreamerV3's encoder pools (k = 2 after each stride-1 k5 conv), full size.
DREAMER = {(64, 64, 96): 4290, (32, 32, 144): 2194, (16, 16, 192): 586, (8, 8, 192): 166}


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, inputs_for(case, plan).tensors


def _pool(x, k, pad_value):
    """float64 pool of x [h, w, c]: k = 3 3x3 s2 with a pad_value border, k = 2 2x2 s2."""
    t = torch.as_tensor(np.asarray(x, dtype=np.float64)).permute(2, 0, 1)[None]
    if k == 3:
        t = F.max_pool2d(F.pad(t, (1, 1, 1, 1), value=pad_value), 3, stride=2)
    else:
        t = F.max_pool2d(t, 2, stride=2)
    return t[0].permute(1, 2, 0).numpy()


def expected_cycles(p):
    """2 + h_out (ct (k^2 w_out + 3 + [k = 3] (1 + [w_out > 1])) + 3) + [k = 3, h_in odd, > 1]."""
    k, h, w = p.get("k", 3), p["h_in"], p["w_in"]
    ct = -(-p["channels"] // 128)
    if k == 3:
        h_out, w_out = (h - 1) // 2 + 1, (w - 1) // 2 + 1
        extra, bottom = 1 + (w_out > 1), h % 2 == 1 and h > 1
    else:
        h_out, w_out, extra, bottom = h // 2, w // 2, 0, False
    return 2 + h_out * (ct * (k * k * w_out + 3 + extra) + 3) + bottom


def test_the_output_is_the_pool_over_every_tile(kernel, cases, run_case):
    for name, k in (("k3[channels=200,h_in=5,w_in=7]", 3), ("default", 2)):
        case, ins = _case(kernel, cases, name)
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        y = np.asarray(result.outputs["y"], dtype=np.float64)
        x = np.asarray(ins["x"], dtype=np.float64)
        np.testing.assert_array_equal(y, _pool(x, k, -np.inf))
        assert np.all(y[..., 128:] != 0), "the second tile pooled"
        if k == 3:
            assert not np.array_equal(y, _pool(x, 3, 0.0)), "a zero pad would win at the edges"


def test_cycles_are_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        assert result.cycles == expected_cycles(case.values), case.name


def test_dreamer_full_size_formula_table():
    """A formula evaluation only (it cannot fail unless the formula or the table
    is edited): the header's counts at DreamerV3's full sizes. The emulator
    runs at these sizes are the next test."""
    for (h, w, c), cycles in DREAMER.items():
        assert expected_cycles({"channels": c, "h_in": h, "w_in": w, "k": 2}) == cycles
    assert sum(DREAMER.values()) == 7236


def test_dreamer_full_sizes_run_in_the_formula_cycles(kernel, cases, run_case):
    """Every full-size pool (up to 64 x 64 x 96, about 1 s each) run on the
    emulator: the measured cycles are the header's count and the output
    matches the golden."""
    default = next(case for case in cases if case.name == "default")
    for (h, w, c), cycles in DREAMER.items():
        values = {"channels": c, "h_in": h, "w_in": w, "k": 2}
        result = run_case(at_values(default, f"dreamer_{h}x{w}x{c}", values), FP32)
        assert result.passed, result.describe()
        assert result.cycles == cycles, (h, w, c)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1
