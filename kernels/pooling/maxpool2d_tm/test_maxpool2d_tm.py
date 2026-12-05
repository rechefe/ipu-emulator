"""maxpool2d_tm: an output a broken kernel could not produce, the raw P64 rows
layer1 reads, the cycle count, and the one-binary rule.

The golden comparison alone would pass a kernel that zero-pads (the inputs
are signed, so a zero pad wins at the edges) or reads only the centre tap;
the guard fails both. The layout test reads y's XMEM rows directly: output
pixel 2c in lanes 0..63 and 2c + 1 in lanes 64.. of row oh * groups + c.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_harness.runner import RunOptions, run_kernel
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HALF = 64
ROW_BYTES = 512


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def _pool(x, pad_value):
    """float64 3x3 s2 p1 max pool of x [h, w, c], the border filled with pad_value."""
    t = torch.as_tensor(np.asarray(x, dtype=np.float64)).permute(2, 0, 1)[None]
    t = F.pad(t, (1, 1, 1, 1), value=pad_value)
    return F.max_pool2d(t, 3, stride=2)[0].permute(1, 2, 0).numpy()


def expected_cycles(p):
    """The header's count: 4 + h_out (groups 9 g + 4 + [groups > 1]) + [h_in odd, > 1]."""
    g = 2 if p["channels"] <= HALF else 1
    h_out, w_out = (p["h_in"] - 1) // 2 + 1, (p["w_in"] - 1) // 2 + 1
    groups = -(-w_out // g)
    bottom = p["h_in"] % 2 == 1 and p["h_in"] > 1
    return 4 + h_out * (groups * 9 * g + 4 + (groups > 1)) + bottom


def test_the_output_is_the_pool_over_in_range_taps(kernel, cases, run_case):
    for name in ("default", "wide[channels=100,w_in=7]"):
        case, _, ins = _case(kernel, cases, name)
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        y = np.asarray(result.outputs["y"], dtype=np.float64)
        x = np.asarray(ins["x"], dtype=np.float64)
        np.testing.assert_array_equal(y, _pool(x, -np.inf))
        assert not np.array_equal(y, _pool(x, 0.0)), "a zero pad would win at the edges"
        assert not np.allclose(y, x[::2, ::2], atol=1e-2), "the centre tap alone"


def test_the_p64_rows_are_what_layer1_reads(kernel, cases):
    case, plan, ins = _case(kernel, cases, "default")
    h_out, w_out, groups = 4, 5, 3
    got = {}

    def execute(context):
        model, region = context.model, context.placement.regions["y"]
        model.run(context.cycle_limit)
        raw = model.read_xmem(region.base_row * ROW_BYTES, region.rows * ROW_BYTES)
        got["rows"] = np.frombuffer(raw, dtype="<f4").reshape(-1, LANES)

    run_kernel(kernel, case, FP32, RunOptions(executor=execute))
    want = _pool(np.asarray(ins["x"], dtype=np.float64), -np.inf)
    rows = got["rows"]
    assert rows.shape[0] == h_out * groups
    for oh in range(h_out):
        for ow in range(w_out):
            lanes = rows[oh * groups + ow // 2, HALF * (ow % 2) : HALF * (ow % 2) + HALF]
            np.testing.assert_array_equal(lanes, want[oh, ow])


def test_cycles_are_four_plus_h_out_times_groups_9g_plus_4_or_5(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        assert result.cycles == expected_cycles(case.values), case.name


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1
