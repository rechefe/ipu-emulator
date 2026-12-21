"""dwconv2d_tm outputs a broken kernel could not produce, its cycle model, the
pack layout, and the one-binary rule."""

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
    spec = importlib.util.spec_from_file_location(f"dwconv2d_tm_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")


def _tiles(n):
    return -(-n // LANES)


def dwconv2d(x, w, b, geo):
    """float64 pixel-major depthwise conv: x [h, w, C], w [C, kh, kw] -> [ho, wo, C]."""
    sh, sw, ph, pw = geo
    h_in, w_in, c = x.shape
    kh, kw = w.shape[1:]
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    xp = np.zeros((h_in + 2 * ph + kh, w_in + 2 * pw + kw, c))
    xp[ph : ph + h_in, pw : pw + w_in] = x
    y = np.tile(np.asarray(b, dtype=np.float64), (h_out, w_out, 1))
    for dh in range(kh):
        for dw in range(kw):
            y += (
                xp[dh : dh + sh * h_out : sh, dw : dw + sw * w_out : sw][:h_out, :w_out]
                * w[:, dh, dw]
            )
    return y


def expected_cycles(p):
    """The header's count (dwconv2d_tm.asm CYCLES)."""
    channels, h_in, w_in, kh, kw = (p[k] for k in ("channels", "h_in", "w_in", "kh", "kw"))
    sh, sw, ph, pw, act = (p[k] for k in ("sh", "sw", "ph", "pw", "act"))
    ct = _tiles(channels)
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    pixels = rows = 0
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        nkh = khend - khmin
        rows += 3 + (hlo + kh > h_in)
        for wo in range(w_out):
            wlo = wo * sw - pw
            kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
            nkw, kwr = kwend - kwmin, kw - kwend
            pixels += 2 * nkh * nkw + 2 * nkh + 4
            pixels += (khmin > 0) * (1 + khmin) + (kwmin > 0) * (1 + kwmin) + (kwr > 0) * (1 + kwr)
            pixels += (kwmin + kwr > 0) * (nkh - 1)
    return ct * (pixels + rows) + 3 * ct + 4 + act


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


@pytest.mark.parametrize("name", ["k5_s2", "k5_small"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    wb = ins["wb"]
    w, b = wb[:, :-1].reshape(-1, p["kh"], p["kw"]), wb[:, -1]
    geo = (p["sh"], p["sw"], p["ph"], p["pw"])
    pre = dwconv2d(ins["x"], w, b, geo)
    y = np.asarray(result.outputs["y"])
    want = pre / (1 + np.exp(-pre)) if p["act"] == 2 else pre
    np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-5)
    assert pre.std() > 0.1
    centre = np.zeros_like(w)
    centre[:, p["kh"] // 2, p["kw"] // 2] = w[:, p["kh"] // 2, p["kw"] // 2]
    assert not np.allclose(pre, dwconv2d(ins["x"], centre, b, geo), atol=1e-2), "centre tap only"
    # channels do not mix: zeroing channel 0's input changes channel 0 only
    x2 = ins["x"].copy()
    x2[:, :, 0] = 0
    d = dwconv2d(x2, w, b, geo) - pre
    assert np.abs(d[:, :, 1:]).max() == 0 and np.abs(d[:, :, 0]).max() > 0


@pytest.mark.parametrize(
    "name", ["default", "k5_s2", "k3_s2", "k5_small", "rect", "one_pixel", "single"]
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p)
        assert result.cycles == want, (case.name, result.cycles, want)


def test_pack_round_trips(kernel, cases):
    _, plan, _ = _case(kernel, cases, "k5_s2")
    rng = np.random.default_rng(5)
    w, b = rng.normal(size=(192, 1, 5, 5)), rng.normal(size=192)
    wb = PACK.pack_wb(w, b)
    rows = PACK.dwconv2d_tm_weights.to_rows(wb, plan)
    assert rows.shape == (PACK.dwconv2d_tm_weights.rows(wb.shape, plan), LANES)
    np.testing.assert_array_equal(PACK.dwconv2d_tm_weights.from_rows(rows, plan, wb.shape), wb)
    assert rows[26 + 1 + 3 * 5 + 2, 9] == w[137, 0, 3, 2]
    assert rows[26, 9] == b[137]


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
