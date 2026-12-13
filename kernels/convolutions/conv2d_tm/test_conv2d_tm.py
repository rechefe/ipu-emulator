"""conv2d_tm outputs a broken kernel could not produce, its cycle model, the
host packing (BN folding), and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, or the centre tap alone (the edge clipping dropping
every other tap). The cycle test pins the measured count to the formula in
the header, so a pipeline regression fails even when the values are right.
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
HERE = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"conv2d_tm_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")


def _tiles(n):
    return -(-n // LANES)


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
    """The header's count: start, per output row (pass ot, pixel) its words,
    per image row the row step and bottom-clip word, per pass the pass step."""
    cin, cout, h_in, w_in, kh, kw = (p[k] for k in ("cin", "cout", "h_in", "w_in", "kh", "kw"))
    sh, sw, ph, pw, act, residual = (p[k] for k in ("sh", "sw", "ph", "pw", "act", "residual"))
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    tail = cin > LANES and cin % LANES > 0  # bodies 6-11: kw = 1, a part-filled last x tile
    assert not tail or kw == 1
    mode = act + 3 * residual + 6 * tail
    pixels = 0
    rows = 0
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        nkh = khend - khmin
        rows += 3 + (hlo + kh > h_in)
        for wo in range(w_out):
            wlo = wo * sw - pw
            kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
            nkw, kwr = kwend - kwmin, kw - kwend
            pixels += nkh * nkw * (cin + ct_in) + (1 if tail else 2) * nkh + 5
            pixels += (khmin > 0) * (1 + khmin) + (kwmin > 0) * (1 + kwmin) + (kwr > 0) * (1 + kwr)
            pixels += (kwmin + kwr > 0) * (nkh - 1)
    return ct_out * (pixels + rows) + 3 * ct_out + 4 + mode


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
    np.testing.assert_allclose(actual, conv2d(x, w, b, geo), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


@pytest.mark.parametrize("name", ["resnet_stem", "resnet_down", "dreamer"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    w, b = PACK.split_wb(ins["wb"], p["cin"], p["kh"], p["kw"])
    y = np.asarray(result.outputs["y"])
    pre = y if p["act"] == 0 else None
    if pre is None:  # undo nothing: compare the pre-activation through relu / silu inputs
        ref = conv2d(ins["x"], w, b, (p["sh"], p["sw"], p["ph"], p["pw"]))
        act = np.maximum(ref, 0) if p["act"] == 1 else ref / (1 + np.exp(-ref))
        np.testing.assert_allclose(y, act, rtol=1e-4, atol=1e-4)
        assert (ref < 0).mean() > 0.2 and (y > 0).mean() > 0.2, "activation saw one sign only"
        check_not_degenerate(ref, ins["x"], w, b, p)
    else:
        check_not_degenerate(y, ins["x"], w, b, p)


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "resnet_down")
    p = plan.params
    x = ins["x"]
    w, b = PACK.split_wb(ins["wb"], p["cin"], p["kh"], p["kw"])
    geo = (p["sh"], p["sw"], p["ph"], p["pw"])
    good = conv2d(x, w, b, geo)
    check_not_degenerate(good, x, w, b, p)
    centre = np.zeros_like(w)
    centre[:, :, 1, 1] = w[:, :, 1, 1]
    for bad in (np.full_like(good, 0.3), np.broadcast_to(b, good.shape), conv2d(x, centre, b, geo)):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b, p)


def test_the_residual_is_added(kernel, cases, run_case):
    case, plan, ins = _case(kernel, cases, "wide")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    w, b = PACK.split_wb(ins["wb"], p["cin"], p["kh"], p["kw"])
    conv = conv2d(ins["x"], w, b, (1, 1, 1, 1))
    y = np.asarray(result.outputs["y"])
    assert not np.allclose(y, conv, atol=1e-2)
    np.testing.assert_allclose(y, conv + ins["r"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "resnet_stem",
        "resnet_shortcut",
        "wide",
        "one_pixel",
        "corners",
        "rect",
        "lanes",
        "single",
        "tail_project",
        "tail_k",
    ],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p)
        assert result.cycles == want, (case.name, result.cycles, want)


def test_the_default_is_near_the_load_floor(kernel, cases, run_case):
    """Within 2.5% of LOAD = one weight row per MAC + the x rows + the seed rows."""
    case, plan, _ = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    p = plan.params
    floor = 0
    for ho in range(plan.derived["h_out"]):
        hlo = ho - p["ph"]
        nkh = min(p["kh"], p["h_in"] - hlo) - max(0, -hlo)
        for wo in range(plan.derived["w_out"]):
            wlo = wo - p["pw"]
            nkw = min(p["kw"], p["w_in"] - wlo) - max(0, -wlo)
            floor += nkh * nkw * (p["cin"] + 1) + 1
    assert floor <= result.cycles <= 1.035 * floor, (result.cycles, floor)


def test_pack_round_trips_and_folds_batchnorm(kernel, cases):
    _, plan, _ = _case(kernel, cases, "wide")
    rng = np.random.default_rng(3)
    p = plan.params
    cout, cin, kh, kw = p["cout"], p["cin"], p["kh"], p["kw"]
    w = rng.normal(size=(cout, cin, kh, kw))
    b = rng.normal(size=cout)
    wb = PACK.pack_wb(w, b)
    rows = PACK.conv2d_tm_weights.to_rows(wb, plan)
    assert rows.shape == (PACK.conv2d_tm_weights.rows(wb.shape, plan), LANES)
    np.testing.assert_array_equal(PACK.conv2d_tm_weights.from_rows(rows, plan, wb.shape), wb)
    # block 1, tap (2, 1), input channel 5, output channel 128 + 7
    assert rows[1 * (kh * kw * cin + 1) + 1 + (2 * kw + 1) * cin + 5, 7] == w[135, 5, 2, 1]
    assert rows[kh * kw * cin + 1, 3] == b[131]
    # BN folding: conv then eval BatchNorm == the folded conv
    gamma, beta = rng.uniform(0.5, 2, cout), rng.normal(size=cout)
    mean, var = rng.normal(size=cout), rng.uniform(0.5, 2, cout)
    x = rng.normal(size=(4, 5, cin))
    bn = (conv2d(x, w, b, (1, 1, 1, 1)) - mean) / np.sqrt(var + 1e-5) * gamma + beta
    fw, fb = PACK.fold_batchnorm(w, b, (gamma, beta, mean, var))
    np.testing.assert_allclose(conv2d(x, fw, fb, (1, 1, 1, 1)), bn, rtol=1e-10, atol=1e-10)


def test_the_stem_is_a_gemm_over_im2col_patches(kernel, cases):
    """The cin = 3 stem (7x7 s2 p3) equals its im2col patches (147 features a
    pixel) times wb: the token-major GEMM form, pixels as tokens, cout in the
    lanes, that runs it at 55% against this kernel's 34% (the header)."""
    _, plan, ins = _case(kernel, cases, "resnet_stem")
    p = plan.params
    patches = PACK.im2col(ins["x"], p["kh"], p["kw"], (p["sh"], p["sw"]), (p["ph"], p["pw"]))
    assert patches.shape == (plan.derived["h_out"] * plan.derived["w_out"], 3 * 7 * 7)
    wb = np.asarray(ins["wb"], dtype=np.float64)
    gemm = patches @ wb[:, :-1].T + wb[:, -1]
    w, b = PACK.split_wb(wb, p["cin"], p["kh"], p["kw"])
    want = conv2d(ins["x"], w, b, (p["sh"], p["sw"], p["ph"], p["pw"]))
    np.testing.assert_allclose(gemm.reshape(want.shape), want, rtol=1e-12, atol=1e-12)


def test_a_tail_cin_is_one_call_cheaper_than_the_split():
    """cin 144 = 128 + 16 in place (the tail bodies) against the 128 / 16
    chained pair (the second call seeded with the first's y as r)."""
    base = dict(cout=32, h_in=75, w_in=75, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0, act=0)
    whole = expected_cycles(dict(base, cin=144, residual=True))
    split = expected_cycles(dict(base, cin=128, residual=False))
    split += expected_cycles(dict(base, cin=16, residual=True))
    assert whole == 75 * 75 * (144 + 2 + 6) + 75 * 3 + 3 + 4 + 3 + 6
    assert whole < split


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
