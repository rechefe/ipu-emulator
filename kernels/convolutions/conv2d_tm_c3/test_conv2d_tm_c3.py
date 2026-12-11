"""conv2d_tm_c3: outputs a broken kernel could not produce, its cycle model,
the layouts, and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard checks that both pixels of
a pair are the conv at their own column (a kernel that slid the weight
window by the wrong step, or wrote A into both halves, fails) and that the
ReLU clipped something. The cycle test pins the measured count to the
header's formula; the stem test prints the model shapes' numbers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HALF = 64
HERE = Path(__file__).parent
STEM = dict(cin=3, cout=64, kh=7, kw=7, sh=2, sw=2, ph=3, pw=3, act=1)


def _load(name):
    spec = importlib.util.spec_from_file_location(f"conv2d_tm_c3_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def conv(x, wb, p):
    """float64 Conv2d of x [h, w, cin] (no activation) -> [ho, wo, cout]."""
    w = torch.as_tensor(np.asarray(wb[:, :-1], dtype=np.float64))
    w = w.reshape(wb.shape[0], p["cin"], p["kh"], p["kw"])
    t = torch.as_tensor(np.asarray(x, dtype=np.float64)).permute(2, 0, 1)[None]
    y = F.conv2d(
        t,
        w,
        torch.as_tensor(np.asarray(wb[:, -1], dtype=np.float64)),
        stride=(p["sh"], p["sw"]),
        padding=(p["ph"], p["pw"]),
    )
    return y[0].permute(1, 2, 0).numpy()


def expected_cycles(p):
    """The header's count: 4 + pairs (nl + 1)."""
    g = PACK.geometry(p)
    return 4 + g["pairs"] * (g["L"] + 1)


def test_the_output_is_the_conv_at_each_pixels_own_column(kernel, cases, run_case):
    case, _, ins = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = case.values
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    pre = conv(ins["x"], ins["wb"], p)
    np.testing.assert_allclose(y, np.maximum(pre, 0), atol=1e-5)
    assert (pre < 0).any() and (pre > 0).any(), "the ReLU clipped nothing"
    assert not np.allclose(y[:, 1::2], y[:, 0::2], atol=1e-2), "B is A"
    shifted = np.maximum(conv(ins["x"][:, 1:], ins["wb"], p), 0)
    assert not np.allclose(y[:, : shifted.shape[1]], shifted, atol=1e-2), "a one-column shift"


def test_silu_is_the_float64_silu_of_the_conv(kernel, cases, run_case):
    """The YOLOv8n stem (3x3 s2 p1, SiLU): y = pre sigmoid(pre), both signs seen."""
    case, _, ins = _case(kernel, cases, "yolo")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    pre = conv(ins["x"], ins["wb"], case.values)
    np.testing.assert_allclose(y, pre / (1 + np.exp(-pre)), atol=1e-5)
    assert (pre < -0.5).any() and (pre > 0.5).any(), "SiLU saw one sign only"


@pytest.mark.parametrize("name", ["default", "odd", "yolo", "gray", "k5", "nopad"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p)
        assert result.cycles == want, (case.name, result.cycles, want)


def test_the_stem_formula():
    """The stem at ACT's 480x640, ResNet's 224 and Diffusion Policy's 84 / 76
    crops: 77.4% of 147 x 64 MACs a pixel (gemm_tm: 12 + 133 a pixel, 55.3%)."""
    for side, want in (
        ((480, 640), 7_296_004),
        ((224, 224), 1_191_684),
        ((84, 84), 167_584),
        ((76, 76), 137_184),
    ):
        p = dict(STEM, h_in=side[0], w_in=side[1])
        g = PACK.geometry(p)
        pixels = g["h_out"] * g["w_out"]
        cycles = expected_cycles(p)
        assert cycles == want, (side, cycles)
        util = pixels * 147 * 64 / (LANES * cycles)
        assert 0.77 < util < 0.778, (side, util)
        assert cycles < 0.72 * (12 + 133 * pixels)


def test_the_layouts(kernel, cases):
    """Pair P's union taps in MULT order at Ra o + 1 ..; the schedule holds
    the bias row at 254, the chain's first row at 255; both round-trip."""
    _, plan, ins = _case(kernel, cases, "default")
    p = plan.params
    g = PACK.geometry(p)
    assert (g["L"], g["o"]) == (189, 66)
    order = PACK.slices(p)
    assert [c for _, _, c in order[:9]] == [8, 6, 4, 2, 0, 7, 5, 3, 1]
    x = ins["x"].astype(np.float64)
    rows = PACK.c3_pairs.to_rows(x, plan)
    assert rows.shape == (2 * g["pairs"] + 1, LANES) and not rows[-1].any()
    # pair 3 = (oh 1, j 1): dh 4, ci 2, union column 5 -> image (2 - 3 + 4, 4 - 3 + 5)
    m = order.index((4, 2, 5))
    assert rows[:-1].reshape(-1, 256)[3, g["o"] + 1 + m] == x[3, 6, 2]
    np.testing.assert_array_equal(PACK.c3_pairs.from_rows(rows, plan, x.shape)[:, :7], x[:, :7])
    wb = ins["wb"].astype(np.float64)
    t = PACK.c3_weights.to_rows(wb, plan)
    w = wb[:, :-1].reshape(64, 3, 7, 7)
    assert (t[254, :HALF] == wb[:, -1]).all() and (t[254, HALF:] == wb[:, -1]).all()
    assert not t[255, :HALF].any() and (t[255, HALF:] == w[:, 0, 0, 6]).all()  # (0 | w6)
    assert (t[g["o"] + 1, :HALF] == w[:, 0, 0, 4]).all()  # stream row 2: w4 | w2
    np.testing.assert_array_equal(PACK.c3_weights.from_rows(t, plan, wb.shape), wb)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
