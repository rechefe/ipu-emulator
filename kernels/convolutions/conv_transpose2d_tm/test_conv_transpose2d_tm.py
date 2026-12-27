"""conv_transpose2d_tm: the sub-pixel split against torch, outputs a broken
kernel could not produce, its cycle model against today's GEMM + regroup on
the real shapes, and the one-binary rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _tiles(n):
    return -(-n // LANES)


def by_subpixel(x, w, b, k, act=0):
    """The header's split: y[k y + dy, k x + dx] = b + x[y, x] @ w[:, :, dy, dx], float64."""
    h, wd, _ = x.shape
    y = np.zeros((k * h, k * wd, w.shape[1]))
    for dy in range(k):
        for dx in range(k):
            y[dy::k, dx::k] = x.astype(np.float64) @ w[:, :, dy, dx].astype(np.float64) + b
    return np.maximum(y, 0) if act else y


def test_the_subpixel_split_is_torch_conv_transpose2d():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    for cin, cout, h, wd, k in [(3, 5, 1, 2, 2), (4, 2, 3, 2, 4), (6, 7, 2, 3, 3)]:
        x = rng.standard_normal((h, wd, cin))
        w = rng.standard_normal((cin, cout, k, k))
        b = rng.standard_normal(cout)
        want = (
            torch.nn.functional.conv_transpose2d(
                torch.tensor(x).permute(2, 0, 1)[None], torch.tensor(w), torch.tensor(b), stride=k
            )[0]
            .permute(1, 2, 0)
            .numpy()
        )
        np.testing.assert_allclose(by_subpixel(x, w, b, k), want, rtol=1e-12, atol=1e-12)


def check_not_degenerate(actual, x, w, b, k, act):
    """Raise AssertionError unless ``actual`` is the upsampling with a distinct
    learned slice per sub-pixel (not a nearest-neighbour copy, no slice dropped)."""
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual[0::k, 0::k], actual[k - 1 :: k, k - 1 :: k], atol=1e-3):
        raise AssertionError("sub-pixels repeat -- not a learned upsampling")
    for dy, dx in [(0, 0), (k - 1, k - 1), (0, k - 1)]:
        dropped = w.copy()
        dropped[:, :, dy, dx] = 0
        if np.allclose(actual, by_subpixel(x, dropped, b, k, act), atol=1e-3):
            raise AssertionError(f"output ignores sub-pixel ({dy}, {dx})")
    np.testing.assert_allclose(actual, by_subpixel(x, w, b, k, act), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    case = [c for c in cases if c.name.split("[")[0] == name][0]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


_CYCLES = cycle_formula(load_manifest(Path(__file__).parent))


def expected_cycles(cin, cout, h_in, w_in, k, act=0):
    """cycles.py's count, for the tests here and the chains that add it up."""
    return _CYCLES({"cin": cin, "cout": cout, "h_in": h_in, "w_in": w_in, "k": k, "act": act})


def gemm_tm_cycles(tokens, cin, out):
    """Today's GEMM (gemm_tm, bias, no act, VE tiles): its header's count."""
    ct_in, n_ve = _tiles(cin), _tiles(out)
    return 9 + tokens * (2 + n_ve * (cin + ct_in + 1) + 1)


@pytest.mark.parametrize("name", ["default", "k4", "sam2"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = case.values
    check_not_degenerate(
        np.asarray(result.outputs["y"]), ins["x"], ins["w"], ins["b"], p["k"], p["act"]
    )


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    case, _, ins = _case(kernel, cases, "default")
    x, w, b, k = ins["x"], ins["w"], ins["b"], 2
    good = by_subpixel(x, w, b, k, 1)
    check_not_degenerate(good, x, w, b, k, 1)
    nearest = np.repeat(np.repeat(good[0::2, 0::2], 2, axis=0), 2, axis=1)
    no_slice = w.copy()
    no_slice[:, :, 1, 1] = 0
    for bad in (np.full_like(good, 0.3), nearest, by_subpixel(x, no_slice, b, k, 1)):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b, k, 1)


@pytest.mark.parametrize("name", ["default", "k4", "dpt", "sam2", "odd"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        want = expected_cycles(p["cin"], p["cout"], p["h_in"], p["w_in"], p["k"], p["act"])
        assert result.cycles == want, (case.name, result.cycles, want)


#: The real ConvTs (cin, cout, h_in, w_in, k): PointPillars' neck, Depth
#: Anything's reassemble, SAM 2's mask decoder.
REAL = {
    "pointpillars_k2": (128, 128, 124, 108, 2),
    "pointpillars_k4": (256, 128, 62, 54, 4),
    "dpt_resize1": (48, 48, 37, 37, 4),
    "dpt_resize2": (96, 96, 37, 37, 2),
    "sam2_up1": (256, 64, 64, 64, 2),
    "sam2_up2": (64, 32, 128, 128, 2),
}


def test_old_vs_new_on_the_real_shapes():
    """This kernel against today's route, gemm_tm to k^2 cout + a 1-cycle-a-
    output-row-tile regroup: it wins where cout fills its tiles (PointPillars,
    cout = 128) and loses where k^2 cout packs into fewer tiles than k^2
    ceil(cout / 128) (Depth Anything, SAM 2: those keep the GEMM)."""
    new, old = {}, {}
    for name, (cin, cout, h, w, k) in REAL.items():
        new[name] = expected_cycles(cin, cout, h, w, k, act=1)
        old[name] = gemm_tm_cycles(h * w, cin, k * k * cout) + k * k * h * w * _tiles(cout)
    assert new == {
        "pointpillars_k2": 6_965_085,
        "pointpillars_k4": 13_876_225,
        "dpt_resize1": 1_096_463,
        "dpt_resize2": 537_023,
        "sam2_up1": 4_244_101,
        "sam2_up2": 4_326_661,
    }
    for name in ("pointpillars_k2", "pointpillars_k4"):
        assert new[name] < old[name], (name, new[name], old[name])
    for name in ("dpt_resize1", "dpt_resize2", "sam2_up1", "sam2_up2"):
        assert new[name] > old[name], (name, new[name], old[name])


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
