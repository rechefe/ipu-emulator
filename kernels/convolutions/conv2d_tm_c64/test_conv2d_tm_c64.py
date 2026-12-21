"""conv2d_tm_c64: outputs a broken kernel could not produce, its cycle model,
the packed layouts, and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, or the centre tap alone, and checks that both
pixels of a packed pair are the conv at their own column (a pair kernel
that wrote one pixel's result into both halves fails). The cycle test pins
the measured count to the formula in the header.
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


def _load(name):
    spec = importlib.util.spec_from_file_location(f"conv2d_tm_c64_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")
_SPEC = importlib.util.spec_from_file_location("conv2d_tm_c64_family_pack", HERE.parent / "pack.py")
FAMILY_PACK = importlib.util.module_from_spec(_SPEC)  # the family's P64 transforms
_SPEC.loader.exec_module(FAMILY_PACK)
TABLES = _load("tables")


def conv2d(x, w, b, geo):
    """float64 pixel-major Conv2d: x [h, w, cin], w [cout, cin, kh, kw] -> [ho, wo, cout]."""
    sh, sw, ph, pw = geo
    h_in, w_in, _ = x.shape
    kh, kw = w.shape[2:]
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    xp = np.zeros((h_in + 2 * ph + kh, w_in + 2 * pw + kw, x.shape[2]))
    xp[ph : ph + h_in, pw : pw + w_in] = x
    y = np.tile(np.asarray(b, dtype=np.float64), (h_out, w_out, 1))
    for dh in range(kh):
        for dw in range(kw):
            patch = xp[dh : dh + sh * h_out : sh, dw : dw + sw * w_out : sw][:h_out, :w_out]
            y += patch @ np.asarray(w[:, :, dh, dw], dtype=np.float64).T
    return y


def expected_cycles(p):
    """The header's count: start, per output row its row words, per group
    ST, S1-S3, its segments (SEG, MACs, x-row crossings, SEND) and its clips."""
    d = TABLES.geometry(p)
    g, w2, sw, pw = d["g"], d["w2"], p["sw"], p["pw"]
    par = pw % 2
    aw = par + d["kwu"]
    d1 = (aw - 1) // 2
    xre, xrr = w2 - 1 - d1, (p["w_in"] - aw) // 2
    total = 6 + p["act"] + 3 * p["residual"]
    total += sum(3 + (ho * p["sh"] - p["ph"] + p["kh"] > p["h_in"]) for ho in range(d["h_out"]))
    for _, gi, _, khmin, khend, wlo, fs, fe in TABLES.group_windows(p):
        xr0 = -((pw + 1) // 2) + gi * (g * sw // 2)
        assert wlo == 2 * xr0 + par
        nkh, nrows, ncols = khend - khmin, fe // 2 - fs // 2 + 1, fe - fs + 1
        total += 4 + nkh * (nrows + 1 + HALF * ncols)
        total += (khmin > 0) * (1 + khmin) + (xr0 < 0) * (2 - xr0)
        total += (xr0 > xrr) * (4 + xr0 - xre)
    return total


def check_not_degenerate(actual, x, w, b, p):
    """Raise AssertionError unless ``actual`` is a conv that used every tap."""
    geo = (p["sh"], p["sw"], p["ph"], p["pw"])
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, np.broadcast_to(b, actual.shape), atol=1e-3):
        raise AssertionError("output is the bias alone")
    kh, kw = w.shape[2:]
    centre = np.zeros_like(w)
    centre[:, :, kh // 2, kw // 2] = w[:, :, kh // 2, kw // 2]
    if kh * kw > 1 and np.allclose(actual, conv2d(x, centre, b, geo), atol=1e-3):
        raise AssertionError("output uses the centre tap only")
    if actual.shape[1] > 1 and np.allclose(actual[:, 1::2], actual[:, 0:-1:2], atol=1e-3):
        raise AssertionError("a pair's two pixels are equal")
    np.testing.assert_allclose(actual, conv2d(x, w, b, geo), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def test_the_output_is_not_degenerate(kernel, cases, run_case):
    case, plan, ins = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    w = ins["wb"][:, :-1].reshape(p["cout"], p["cin"], p["kh"], p["kw"])
    b = ins["wb"][:, -1]
    y = np.asarray(result.outputs["y"])
    pre = conv2d(ins["x"], w, b, (1, 1, 1, 1)) + ins["r"]
    np.testing.assert_allclose(y, np.maximum(pre, 0), rtol=1e-4, atol=1e-4)
    assert (pre < 0).mean() > 0.2 and (y > 0).mean() > 0.2, "relu saw one sign only"
    check_not_degenerate(pre - ins["r"], ins["x"], w, b, p)


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "default")
    p = plan.params
    x = ins["x"]
    w = ins["wb"][:, :-1].reshape(p["cout"], p["cin"], p["kh"], p["kw"])
    b = ins["wb"][:, -1]
    geo = (1, 1, 1, 1)
    good = conv2d(x, w, b, geo)
    check_not_degenerate(good, x, w, b, p)
    centre = np.zeros_like(w)
    centre[:, :, 1, 1] = w[:, :, 1, 1]
    twin = good.copy()
    twin[:, 1::2] = good[:, 0::2]
    bad = (np.full_like(good, 0.3), np.broadcast_to(b, good.shape), conv2d(x, centre, b, geo), twin)
    for out in bad:
        with pytest.raises(AssertionError):
            check_not_degenerate(out, x, w, b, p)


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "odd",
        "resnet_shortcut",
        "part_g1",
        "corners",
        "one_pixel",
        "rect",
        "nopad",
        "single",
    ],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p)
        assert result.cycles == want, (case.name, result.cycles, want)


def in_range_macs(p):
    """MACs of the taps inside the image (the padding's are not work)."""
    h_out = (p["h_in"] + 2 * p["ph"] - p["kh"]) // p["sh"] + 1
    w_out = (p["w_in"] + 2 * p["pw"] - p["kw"]) // p["sw"] + 1
    rows = [
        min(p["kh"], p["h_in"] - (o * p["sh"] - p["ph"])) - max(0, p["ph"] - o * p["sh"])
        for o in range(h_out)
    ]
    cols = [
        min(p["kw"], p["w_in"] - (o * p["sw"] - p["pw"])) - max(0, p["pw"] - o * p["sw"])
        for o in range(w_out)
    ]
    return sum(rows) * sum(cols) * p["cin"] * p["cout"]


def test_resnet_layer1_formula():
    """ResNet-18 at 224: layer1 (56 x 56, 64 -> 64, 3x3 p1) is 72% utilised
    (75% is the pair ceiling: 4 columns walked for 3 used), the stage exit's
    3x3 s2 conv 96%."""
    base = dict(cin=64, h_in=56, w_in=56, kh=3, kw=3, ph=1, pw=1, act=1, residual=True)
    layer1 = dict(base, cout=64, sh=1, sw=1)
    down = dict(base, cout=128, sh=2, sw=2, residual=False)
    for p, lo in ((layer1, 0.72), (down, 0.96)):
        util = in_range_macs(p) / (LANES * expected_cycles(p))
        assert lo < util < 0.99, (p["cout"], util)


def test_the_layouts(kernel, cases):
    """P64 puts pixel w in lanes 64 (w % 2) of row h w2 + w // 2; more than 64
    channels take a row a pixel; the weights hold each pair pixel's taps at
    its own union columns; both round-trip."""
    _, plan, ins = _case(kernel, cases, "odd")
    rng = np.random.default_rng(5)
    img = rng.normal(size=(3, 5, 7))
    rows = FAMILY_PACK.pixels64.to_rows(img, plan)
    assert rows.shape == (FAMILY_PACK.pixels64.rows(img.shape, plan), LANES) == (9, LANES)
    assert rows[1 * 3 + 2, 2] == img[1, 4, 2] and rows[1 * 3 + 1, HALF + 6] == img[1, 3, 6]
    assert not rows[2::3, HALF:].any() and not rows[:, 7:HALF].any()
    np.testing.assert_array_equal(FAMILY_PACK.pixels64.from_rows(rows, plan, img.shape), img)
    wide = rng.normal(size=(2, 3, 100))
    np.testing.assert_array_equal(FAMILY_PACK.pixels64.to_rows(wide, plan)[4, :100], wide[1, 1])

    p = plan.params
    wb = ins["wb"].astype(np.float64)
    wrows = PACK.conv2d_tm_c64_weights.to_rows(wb, plan)
    kwu = p["kw"] + p["sw"]
    assert wrows.shape == (1 + p["kh"] * kwu * HALF, LANES)
    w = wb[:, :-1].reshape(p["cout"], p["cin"], p["kh"], p["kw"])
    dh, c, i, j = 2, 1, 3, 4  # column 1: pixel 0's tap 1, pixel 1's tap 0
    row = wrows[1 + (dh * kwu + c) * HALF + i]
    assert row[j] == w[j, i, dh, 1] and row[HALF + j] == w[j, i, dh, 0]
    assert wrows[1 + (dh * kwu + 3) * HALF + i, j] == 0  # column 3: pixel 1's only
    assert wrows[0, j] == wrows[0, HALF + j] == wb[j, -1]
    np.testing.assert_array_equal(PACK.conv2d_tm_c64_weights.from_rows(wrows, plan, wb.shape), wb)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
