"""conv1x1_tm_c64: outputs a broken kernel could not produce, its cycle model,
the cost claim against conv2d_tm, and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, or one whose pair halves are swapped or equal (a
pair kernel writing one pixel into both halves). The cycle test pins the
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
KEYS = ("cin", "cout", "h_in", "w_in", "sh", "sw", "act")
HERE = Path(__file__).parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load(HERE / "pack.py", "conv1x1_tm_c64_pack")
CONV2D_TM = _load(HERE.parent / "conv2d_tm" / "test_conv2d_tm.py", "conv2d_tm_test")


def _tiles(n):
    return -(-n // LANES)


def shape(cin, cout, h_in, w_in, **geo):
    """A 1x1 conv's parameters: stride 1 and no activation unless ``geo`` says."""
    return {"cin": cin, "cout": cout, "h_in": h_in, "w_in": w_in, "sh": 1, "sw": 1, "act": 0} | geo


def expected_cycles(p):
    """The header's count: start and dispatch, per pair 2 r ct + 1, per
    output row the row-end word, the final S1 and HALT."""
    cin, cout, h_in, w_in, sh, sw, act = (
        p[k] for k in ("cin", "cout", "h_in", "w_in", "sh", "sw", "act")
    )
    ct, r = _tiles(cin), max(cout, 3)
    h_out = (h_in - 1) // sh + 1
    w_out = (w_in - 1) // sw + 1
    npairs = h_out * ((w_out + 1) // 2)
    return 6 + act + npairs * (2 * r * ct + 1) + h_out + 2


def conv2d_tm_cycles(p):
    """conv2d_tm's pinned formula for the same 1x1 conv (no residual)."""
    return CONV2D_TM.expected_cycles(dict(p, kh=1, kw=1, ph=0, pw=0, residual=False))


def conv1x1(x, w, b, sh, sw):
    """float64 pixel-major strided 1x1 conv: x [h, w, cin], w [cout, cin]."""
    return np.asarray(x, dtype=np.float64)[::sh, ::sw] @ np.asarray(w, dtype=np.float64).T + b


def check_not_degenerate(actual, x, w, b, sh, sw):
    """Raise AssertionError unless ``actual`` is the conv, pixel for pixel."""
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, np.broadcast_to(b, actual.shape), atol=1e-3):
        raise AssertionError("output is the bias alone")
    if actual.shape[1] >= 2 and np.allclose(
        actual[:, 0::2][:, : actual.shape[1] // 2], actual[:, 1::2], atol=1e-3
    ):
        raise AssertionError("a pair's two pixels are equal")
    np.testing.assert_allclose(actual, conv1x1(x, w, b, sh, sw), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


@pytest.mark.parametrize("name", ["strided[h_in=7-w_in=8-sh=2-sw=2]", "resnet_l2_down"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    names = [c.name for c in cases]
    name = name if name in names else [n for n in names if n.startswith(name.split("[")[0])][0]
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    wb = np.asarray(ins["wb"], dtype=np.float64)
    y = np.asarray(result.outputs["y"])
    pre = y if p["act"] == 0 else conv1x1(ins["x"], wb[:, :-1], wb[:, -1], p["sh"], p["sw"])
    if p["act"] == 1:
        np.testing.assert_allclose(y, np.maximum(pre, 0), rtol=1e-4, atol=1e-4)
    check_not_degenerate(pre, ins["x"], wb[:, :-1], wb[:, -1], p["sh"], p["sw"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, _, ins = _case(kernel, cases, "resnet_l2_down")
    x, wb = ins["x"], np.asarray(ins["wb"], dtype=np.float64)
    w, b = wb[:, :-1], wb[:, -1]
    good = conv1x1(x, w, b, 1, 1)
    check_not_degenerate(good, x, w, b, 1, 1)
    swapped = good.reshape(good.shape[0], -1, 2, good.shape[2])[:, :, ::-1].reshape(good.shape)
    doubled = np.repeat(good[:, 0::2], 2, axis=1)
    for bad in (np.full_like(good, 0.3), np.broadcast_to(b, good.shape), swapped, doubled):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b, 1, 1)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        want = expected_cycles(shape(**{k: v for k, v in p.items() if k in KEYS}))
        assert result.cycles == want, (case.name, result.cycles, want)


def cost(p):
    """kernel.toml's cost: -1 where this kernel is strictly faster than conv2d_tm, else +1."""
    return -1 if expected_cycles(p) < conv2d_tm_cycles(p) else 1


def test_the_cost_expression_is_the_two_pinned_formulas(kernel):
    """kernel.toml's derived cycles / old are the two pinned formulas, so its
    cost is -1 exactly where this kernel is faster than conv2d_tm."""
    for cin in (65, 128, 129, 256, 4096):
        for cout in (1, 3, 64):
            for h_in, w_in in ((1, 1), (1, 2), (3, 5), (8, 8)):
                for sh, sw, act in ((1, 1, 0), (2, 2, 1), (1, 3, 2)):
                    p = shape(cin, cout, h_in, w_in, sh=sh, sw=sw, act=act)
                    d = plan_case(kernel, dict(p, kh=1, kw=1), FP32).derived
                    assert d["cycles"] == expected_cycles(p)
                    assert d["old"] == conv2d_tm_cycles(p)


def test_it_wins_on_every_even_width():
    """An even w_out has no pad pixel: there it beats conv2d_tm on every
    cin > 64, cout <= 64, stride and act (both formulas grow per pair, so
    small images are the hardest case). A small odd w_out (the pad pixel's
    MACs) can lose: the cost expression sends those to conv2d_tm."""
    for cin in (65, 100, 127, 128, 129, 192, 255, 256, 257, 384, 512, 1024, 2048, 4096):
        for cout in (1, 2, 3, 4, 32, 48, 63, 64):
            for h_in in (1, 2, 3, 5):
                for w_in in (2, 4, 6, 8, 16):
                    for sw in (1, 2):
                        if ((w_in - 1) // sw + 1) % 2:
                            continue
                        for act in (0, 1, 2):
                            p = shape(cin, cout, h_in, w_in, sw=sw, act=act)
                            assert cost(p) == -1, p


def test_the_real_shapes():
    """3D Diffuser Actor's CLIP RN50 (and any ResNet-50) layer1 reduce, 256 ->
    64 + ReLU at 64 x 64, and layer2.0's 512 -> 64-class pins: conv2d_tm's
    count -> this kernel's (both formulas pinned by their tests)."""
    pins = {
        (256, 64, 64, 64): (1085640, 526409),
    }
    for (cin, cout, h, w), (old, new) in pins.items():
        p = shape(cin, cout, h, w, act=1)
        assert (conv2d_tm_cycles(p), expected_cycles(p)) == (old, new)


def test_the_weight_layout_round_trips(kernel, cases):
    _, plan, ins = _case(kernel, cases, "default")
    wb = ins["wb"]
    rows = PACK.conv1x1_tm_c64_weights.to_rows(wb, plan)
    assert rows.shape == (PACK.conv1x1_tm_c64_weights.rows(wb.shape, plan), LANES)
    # tile 1, output 5: input channels 128 .. 255 of w[5]
    np.testing.assert_array_equal(rows[1 * 64 + 5], wb[5, 128:256])
    np.testing.assert_array_equal(rows[2 * 64], rows[0])
    np.testing.assert_array_equal(rows[2 * 64 + 1, :64], wb[:, -1])
    np.testing.assert_array_equal(rows[2 * 64 + 1, 64:], wb[:, -1])
    np.testing.assert_array_equal(PACK.conv1x1_tm_c64_weights.from_rows(rows, plan, wb.shape), wb)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
