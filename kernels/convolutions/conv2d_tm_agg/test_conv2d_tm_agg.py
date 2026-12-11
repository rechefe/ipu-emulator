"""conv2d_tm_agg: outputs a broken kernel could not produce, its cycle model,
the cost claim against conv2d_tm, the real shapes, and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, or the centre tap alone (the edge clipping dropping
every other tap). The cycle test pins the measured count to the formula in
the header.
"""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.expressions import evaluate
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load(HERE / "pack.py", "conv2d_tm_agg_pack")
FAMILY_PACK = _load(HERE.parent / "pack.py", "conv2d_tm_agg_family_pack")  # P64 transforms
CONV2D_TM = _load(HERE.parent / "conv2d_tm" / "test_conv2d_tm.py", "conv2d_tm_agg_conv2d_tm_test")
conv2d = CONV2D_TM.conv2d
check_not_degenerate = CONV2D_TM.check_not_degenerate


def _tiles(n):
    return -(-n // LANES)


def shape(cin, cout, h_in, w_in, k=3, **geo):
    """A k x k stride-1 'same' conv's parameters unless ``geo`` says."""
    p = dict(cin=cin, cout=cout, h_in=h_in, w_in=w_in, kh=k, kw=k, sh=1, sw=1)
    return p | dict(ph=k // 2, pw=k // 2, act=0, residual=False, y_p64=0) | geo


def expected_cycles(p):
    """The header's count: per pixel its words, per output row the row step,
    the start, the dispatch (mode + 1) and HALT."""
    cin, cout, h_in, w_in, kh, kw = (p[k] for k in ("cin", "cout", "h_in", "w_in", "kh", "kw"))
    sh, sw, ph, pw, act = (p[k] for k in ("sh", "sw", "ph", "pw", "act"))
    ct = _tiles(cin)
    mode = act + 3 * p["residual"] + 6 * p["y_p64"]
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    total = 0
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        nkh = khend - khmin
        total += 3 + (hlo + kh > h_in)
        for wo in range(w_out):
            wlo = wo * sw - pw
            kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
            nkw, kwr = kwend - kwmin, kw - kwend
            total += nkh * nkw * ct * (cout + 1) + 2 * nkh + 5
            total += (khmin > 0) * (1 + khmin) + (kwmin > 0) * (1 + kwmin) + (kwr > 0) * (1 + kwr)
            total += (kwmin + kwr > 0) * (nkh - 1)
    return total + 5 + mode


def conv2d_tm_cycles(p):
    """conv2d_tm's pinned formula on the same conv (plain output)."""
    return CONV2D_TM.expected_cycles({k: v for k, v in p.items() if k != "y_p64"})


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def _named(cases, prefix):
    return [c.name for c in cases if c.name.split("[")[0] == prefix]


@pytest.mark.parametrize("prefix", ["default", "refinenet", "strided"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, prefix):
    for name in _named(cases, prefix):
        case, plan, ins = _case(kernel, cases, name)
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan.params
        wb = np.asarray(ins["wb"], dtype=np.float64)
        w = wb[:, :-1].reshape(p["cout"], p["cin"], p["kh"], p["kw"])
        b = wb[:, -1]
        geo = (p["sh"], p["sw"], p["ph"], p["pw"])
        ref = conv2d(ins["x"], w, b, geo)
        y = np.asarray(result.outputs["y"])
        if p["act"]:
            act = np.maximum(ref, 0) if p["act"] == 1 else ref / (1 + np.exp(-ref))
            np.testing.assert_allclose(y, act, rtol=1e-4, atol=1e-4)
        else:
            ref = y
        check_not_degenerate(ref, ins["x"], w, b, p)


def test_the_residual_is_added(kernel, cases, run_case):
    for name in _named(cases, "residual"):
        case, plan, ins = _case(kernel, cases, name)
        p = plan.params
        if p["act"]:
            continue
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        wb = np.asarray(ins["wb"], dtype=np.float64)
        w = wb[:, :-1].reshape(p["cout"], p["cin"], p["kh"], p["kw"])
        conv = conv2d(ins["x"], w, wb[:, -1], (1, 1, 1, 1))
        y = np.asarray(result.outputs["y"])
        assert not np.allclose(y, conv, atol=1e-2)
        np.testing.assert_allclose(y, conv + ins["r"], rtol=1e-4, atol=1e-4)


def test_the_stored_rows_are_the_layouts(kernel, cases, run_case):
    """Plain: lanes past cout are 0. P64: pixel w in lanes 64 (w % 2) + o."""
    for name in _named(cases, "refinenet"):
        case, plan, ins = _case(kernel, cases, name)
        result = run_case(case, FP32)
        y = np.asarray(result.outputs["y"])
        rows = FAMILY_PACK.pixels_y_p64.to_rows(y, plan)
        if plan.params["y_p64"]:
            assert rows.shape[0] == y.shape[0] * ((y.shape[1] + 1) // 2)
            np.testing.assert_array_equal(rows[0, 64:128], y[0, 1])
        else:
            assert rows.shape[0] == y.shape[0] * y.shape[1]
            np.testing.assert_array_equal(rows[1, :64], y[0, 1])


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p)
        assert result.cycles == want, (case.name, result.cycles, want)


def test_the_formula_is_conv2d_tm_with_ct_cout_a_tap():
    """Same program shape: the difference is (cin - ct cout) a tap in range,
    + 2 (conv2d_tm's pass word) - 6 y_p64 (the P64 bodies' dispatch)."""
    for cin, cout in ((96, 16), (128, 64), (64, 64), (5, 7), (256, 100)):
        for h, w in ((1, 1), (3, 4), (6, 5)):
            for k, s, pad in ((3, 1, 1), (4, 2, 1), (5, 1, 0), (2, 1, 1)):
                for y_p64 in (0, 1):
                    p = shape(cin, cout, h, w, k=k, sh=s, sw=s, ph=pad, pw=pad, y_p64=y_p64)
                    if y_p64 and cout > 64:
                        continue
                    taps = sum(
                        (min(k, h - (ho * s - pad)) - max(0, pad - ho * s))
                        * (min(k, w - (wo * s - pad)) - max(0, pad - wo * s))
                        for ho in range((h + 2 * pad - k) // s + 1)
                        for wo in range((w + 2 * pad - k) // s + 1)
                    )
                    ct = _tiles(cin)
                    diff = taps * (cin - ct * cout) + 2 - 6 * y_p64
                    assert conv2d_tm_cycles(p) - expected_cycles(p) == diff, p


def test_the_cost_routes_only_where_the_formula_wins(kernel):
    """kernel.toml's cost is -1 exactly where this kernel's count is below
    conv2d_tm's (or conv2d_tm refuses: cin > 128 not a multiple of 128): its
    th * tw is the taps in range, counted here by brute force. With y_p64 the
    layout alone routes (conv2d_tm writes no P64), but the sign still holds."""
    grid = itertools.product(
        (1, 16, 63, 64, 65, 96, 128, 192, 256, 384),
        (1, 16, 63, 64, 96, 128),
        ((1, 1), (2, 3), (5, 7), (8, 8)),
        ((3, 1, 1), (4, 2, 1), (5, 1, 2), (3, 2, 0), (7, 2, 3), (2, 1, 1), (3, 3, 2)),
        (0, 1),
    )
    for cin, cout, (h, w), (k, s, pad), y_p64 in grid:
        if (y_p64 and cout > 64) or h + 2 * pad < k or w + 2 * pad < k:
            continue
        p = shape(cin, cout, h, w, k=k, sh=s, sw=s, ph=pad, pw=pad, y_p64=y_p64)
        d = plan_case(kernel, p, FP32).derived
        assert d["refused"] == (cin > 128 and cin % 128 > 0)
        taps = sum(
            (min(k, h - (ho * s - pad)) - max(0, pad - ho * s))
            * (min(k, w - (wo * s - pad)) - max(0, pad - wo * s))
            for ho in range((h + 2 * pad - k) // s + 1)
            for wo in range((w + 2 * pad - k) // s + 1)
        )
        assert d["th"] * d["tw"] == taps, p
        cost = evaluate(kernel.cost, {**p, **d})
        if d["refused"]:
            assert cost == -1
            continue
        new, old = expected_cycles(p), conv2d_tm_cycles(p)
        assert (cost < 0) == (new < old), (p, new, old)


def test_the_real_shapes():
    """DreamerV3's 96 -> 144 3x3 at 32 x 32 (conv2d_tm alone, two output
    tiles, against conv2d_tm 96 -> 128 + this 96 -> 16), and Depth Anything
    V2-S (518 px) layer2/3/4_rn, 3x3 -> 64 at 74 / 37 / 19: conv2d_tm (the
    cin 192 one as the 128 + 64 split chain) against this kernel."""
    dreamer = shape(96, 144, 32, 32, act=2)
    old = conv2d_tm_cycles(dreamer)
    new = conv2d_tm_cycles(dict(dreamer, cout=128)) + expected_cycles(dict(dreamer, cout=16))
    assert (old, new) == (1737294, 1030418)
    pins = {
        (96, 74): (4755706, 3206904),
        (192, 37): (2335709, 1559924),
        (384, 19): (1174821, 594019),
    }
    for (cin, size), (want_old, want_new) in pins.items():
        p = shape(cin, 64, size, size)
        if cin % 128 and cin > 128:
            old = conv2d_tm_cycles(dict(p, cin=128)) + conv2d_tm_cycles(
                dict(p, cin=cin - 128, residual=True)
            )
        else:
            old = conv2d_tm_cycles(p)
        assert (old, expected_cycles(p)) == (want_old, want_new), (cin, old, expected_cycles(p))


def test_the_weight_layout_round_trips(kernel, cases):
    for name in _named(cases, "refinenet"):
        _, plan, ins = _case(kernel, cases, name)
        wb = ins["wb"]
        p = plan.params
        rows = PACK.conv2d_tm_agg_weights.to_rows(wb, plan)
        assert rows.shape == (PACK.conv2d_tm_agg_weights.rows(wb.shape, plan), LANES)
        np.testing.assert_array_equal(
            PACK.conv2d_tm_agg_weights.from_rows(rows, plan, wb.shape), wb
        )
        w = np.asarray(wb)[:, :-1].reshape(p["cout"], p["cin"], 3, 3)
        # tap (2, 1), tile 1, output 5: input channels 128 .. 191
        np.testing.assert_array_equal(
            rows[1 + ((2 * 3 + 1) * 2 + 1) * 64 + 5, :64], w[5, 128:, 2, 1]
        )
        assert not rows[1 + ((2 * 3 + 1) * 2 + 1) * 64 + 5, 64:].any()
        assert rows[0, 64:].any() == bool(p["y_p64"])


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
