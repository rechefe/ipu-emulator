"""conv2d_tm_c64b: outputs a broken kernel could not produce, its cycle model,
the weight layout, the one-binary rule and the gain over conv2d_tm_c64.

The guard fails an output that is constant, the bias alone, the centre tap
alone, or a pair whose two pixels are equal; every block kind (corner, edge,
interior) is in the default case, so a merge or edge path that dropped a
partial sum fails the golden comparison there. The cycle test pins the
measured count to the formula in the header.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HALF = 64
HERE = Path(__file__).parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(f"conv2d_tm_c64b_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack", HERE / "pack.py")
TABLES = _load("tables", HERE / "tables.py")
C64 = _load("c64_test", HERE.parent / "conv2d_tm_c64" / "test_conv2d_tm_c64.py")


def conv2d(x, w, b):
    """float64 pixel-major 3x3 s1 p1 Conv2d: x [h, w, cin] -> [h, w, cout]."""
    return C64.conv2d(x, w, b, (1, 1, 1, 1))


def expected_cycles(p):
    """The header's count: start + dispatch + the end test + HALT, a word per
    full block row, per full block its VA, VB, H1, H2 words and MACs and the
    tail store; then the odd tails (conv2d_tm_c64b.asm, ODD SIZES)."""
    res = int(p["residual"])
    odd_w, odd_h = p["w_in"] % 2, p["h_in"] % 2
    mode = 4 + res if p["act"] == 2 else p["act"] + 2 * res  # the dispatch test that branches
    total = 6 + mode + p["h_in"] // 2
    for _, top, bottom, left, right in TABLES.blocks(p):
        total += 1 + (4 + 384 - 128 * left) + (4 + 384 - 128 * right)
        total += 3 + res if top else 5 + res + 256 - 64 * left - 63 * right
        total += 2 + res if bottom else 4 + 256 - 64 * left - 63 * right
    if odd_w or odd_h:
        total += 1  # no HALT after the end test; the tails' entry and the half row's test
        total += odd_w + (not odd_h)  # the column's second setup word; HALT with no half row
    for _, top, bottom in TABLES.half_column(p):
        total += 16 + res + 512 - top * (1 + 128) - bottom * (2 - res + 128)
    if odd_h:
        total += 1  # the half row's setup word
        for _, left, right in TABLES.half_row(p):
            total += 12 + res + 640 - 128 * left - 128 * right
        total += 1 + (8 + res + 256 if odd_w else 1)  # the corner test; the corner or HALT
    return total


def check_not_degenerate(actual, x, w, b):
    """Raise AssertionError unless ``actual`` is a conv that used every tap."""
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, np.broadcast_to(b, actual.shape), atol=1e-3):
        raise AssertionError("output is the bias alone")
    centre = np.zeros_like(w)
    centre[:, :, 1, 1] = w[:, :, 1, 1]
    if np.allclose(actual, conv2d(x, centre, b), atol=1e-3):
        raise AssertionError("output uses the centre tap only")
    if np.allclose(actual[:, 1::2], actual[:, 0::2], atol=1e-3):
        raise AssertionError("a pair's two pixels are equal")
    np.testing.assert_allclose(actual, conv2d(x, w, b), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def _split(ins, p):
    w = ins["wb"][:, :-1].reshape(p["cout"], p["cin"], 3, 3)
    return w, ins["wb"][:, -1]


def test_the_output_is_not_degenerate(kernel, cases, run_case):
    case, plan, ins = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    w, b = _split(ins, plan.params)
    y = np.asarray(result.outputs["y"])
    pre = conv2d(ins["x"], w, b) + ins["r"]
    np.testing.assert_allclose(y, np.maximum(pre, 0), rtol=1e-4, atol=1e-4)
    assert (pre < 0).mean() > 0.2 and (y > 0).mean() > 0.2, "relu saw one sign only"
    check_not_degenerate(pre - ins["r"], ins["x"], w, b)


def test_silu_is_the_float64_silu_of_the_conv(kernel, cases, run_case):
    """act 2: y = pre sigmoid(pre), pre = conv + b (+ r), both signs seen."""
    for case in [c for c in cases if c.name.split("[")[0] == "silu"]:
        _, plan, ins = _case(kernel, cases, case.name)
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        w, b = _split(ins, plan.params)
        pre = conv2d(ins["x"], w, b) + (ins["r"] if plan.params["residual"] else 0)
        y = np.asarray(result.outputs["y"])
        np.testing.assert_allclose(y, pre / (1 + np.exp(-pre)), rtol=1e-4, atol=1e-4)
        assert (pre < -0.5).any() and (pre > 0.5).any(), (case.name, "one sign only")


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "default")
    w, b = _split(ins, plan.params)
    x = ins["x"]
    good = conv2d(x, w, b)
    check_not_degenerate(good, x, w, b)
    centre = np.zeros_like(w)
    centre[:, :, 1, 1] = w[:, :, 1, 1]
    twin = good.copy()
    twin[:, 1::2] = good[:, 0::2]
    bad = (np.full_like(good, 0.3), np.broadcast_to(b, good.shape), conv2d(x, centre, b), twin)
    for out in bad:
        with pytest.raises(AssertionError):
            check_not_degenerate(out, x, w, b)


@pytest.mark.parametrize(
    "name",
    ["default", "plain", "one_block", "part", "tall", "silu", "odd_w", "odd_h", "odd_both"],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p)
        assert result.cycles == want, (case.name, result.cycles, want)


def test_resnet_layer1_formula():
    """ResNet-18 at 224: layer1 (56 x 56, 64 -> 64, 3x3 s1 p1) is 89%
    utilised here against conv2d_tm_c64's 74% (the pair ceiling 75%); 28 x 28
    89.5%. An interior block: 1299 words for 1152 rows of work. The odd
    sizes (Diffusion Policy 19 x 19 and 21 x 21) keep 87% with the half-block
    tails."""
    for size, lo in ((56, 0.89), (28, 0.89), (21, 0.87), (19, 0.865)):
        for res in (False, True):
            p = dict(cin=64, cout=64, h_in=size, w_in=size, kh=3, kw=3, sh=1, sw=1)
            p.update(ph=1, pw=1, act=1, residual=res)
            util = C64.in_range_macs(p) / (LANES * expected_cycles(p))
            old = C64.in_range_macs(p) / (LANES * C64.expected_cycles(p))
            assert lo < util < 0.91 and old < 0.76, (size, res, util, old)


def test_the_weight_layout(kernel, cases):
    """Row 0 is the bias in both halves; a VA row holds pixel a's tap in the
    lo half and d's in the hi half; an H row's corner scalar serves one pixel;
    the last row repeats row 1; the layout round-trips."""
    _, plan, ins = _case(kernel, cases, "part")
    p = plan.params
    wb = ins["wb"].astype(np.float64)
    rows = PACK.conv2d_tm_c64b_weights.to_rows(wb, plan)
    assert rows.shape == (PACK.ROWS, LANES) == (1282, LANES)
    w, b = _split({"wb": wb}, p)
    j, i = 4, 3
    assert rows[0, j] == rows[0, HALF + j] == b[j]
    va = rows[1 + 64 + i]  # VA s0, column c (dx 0): a (dh 1, dw 1), d (dh 0, dw 1)
    assert va[j] == w[j, i, 1, 1] and va[HALF + j] == w[j, i, 0, 1]
    h1b = rows[1 + 768 + 63 - i]  # H1 seg b (descending), column c + 2: b's (0, 2) only
    assert h1b[j] == 0 and h1b[HALF + j] == w[j, i, 0, 2]
    np.testing.assert_array_equal(rows[-1], rows[1])
    assert not rows[:, p["cout"] : HALF].any() and not rows[:, HALF + p["cout"] :].any()
    np.testing.assert_array_equal(PACK.conv2d_tm_c64b_weights.from_rows(rows, plan, wb.shape), wb)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
