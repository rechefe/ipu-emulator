"""conv_transpose1d_tm: the parity split against torch, outputs a broken
kernel could not produce, its cycle model, and the one-binary rule."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _tiles(n):
    return -(-n // LANES)


def by_parity(x, w, b):
    """The header's split: y[2m] = b + W1 x[m] + W3 x[m-1], y[2m+1] = b + W2
    x[m] + W0 x[m+1], Wk = w[:, :, k] (``[cin, cout]``), float64."""
    t_in = x.shape[0]
    xp = np.zeros((t_in + 2, x.shape[1]))
    xp[1 : t_in + 1] = x  # xp[m + 1] = x[m]
    wk = [w[:, :, k].astype(np.float64) for k in range(4)]
    y = np.tile(b.astype(np.float64), (2 * t_in, 1))
    y[0::2] += xp[1:-1] @ wk[1] + xp[:-2] @ wk[3]
    y[1::2] += xp[1:-1] @ wk[2] + xp[2:] @ wk[0]
    return y


def test_the_parity_split_is_torch_conv_transpose1d():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    for cin, cout, t_in in [(3, 5, 1), (4, 2, 2), (6, 7, 5)]:
        x = rng.standard_normal((t_in, cin))
        w = rng.standard_normal((cin, cout, 4))
        b = rng.standard_normal(cout)
        want = torch.nn.functional.conv_transpose1d(
            torch.tensor(x.T[None]), torch.tensor(w), torch.tensor(b), stride=2, padding=1
        )[0].T.numpy()
        np.testing.assert_allclose(by_parity(x, w, b), want, rtol=1e-12, atol=1e-12)


def check_not_degenerate(actual, x, w, b):
    """Raise AssertionError unless ``actual`` is the upsampling conv that used
    all four taps (not a nearest-neighbour copy of one tap per parity)."""
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual[0::2], actual[1::2], atol=1e-3):
        raise AssertionError("odd rows repeat the even rows -- not a learned upsampling")
    for k in range(4) if x.shape[0] > 1 else (1, 2):  # t_in = 1: W0, W3 meet only padding
        dropped = w.copy()
        dropped[:, :, k] = 0
        if np.allclose(actual, by_parity(x, dropped, b), atol=1e-3):
            raise AssertionError(f"output ignores tap {k}")
    np.testing.assert_allclose(actual, by_parity(x, w, b), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def expected_cycles(cin, cout, t_in):
    """The header's count: init, per output step its bound words, per output
    row ntaps * (cin + ct_in) + 3, the final step words and HALT."""
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    cycles = 4 + (ct_in > 1) + 3
    for j in range(2 * t_in):
        tlo = j // 2 - 1 + j % 2
        ntaps = min(2, t_in - tlo) - max(0, -tlo)
        cycles += 2 * (j > 0) + 2 + (tlo < 0) + (tlo + 2 > t_in)
        cycles += ct_out * (ntaps * (cin + ct_in) + 3)
    return cycles


@pytest.mark.parametrize("name", ["default", "reduced", "one_step"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, _, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    check_not_degenerate(np.asarray(result.outputs["y"]), ins["x"], ins["w"], ins["b"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, _, ins = _case(kernel, cases, "reduced")
    x, w, b = ins["x"], ins["w"], ins["b"]
    good = by_parity(x, w, b)
    check_not_degenerate(good, x, w, b)
    nearest = np.repeat(good[0::2], 2, axis=0)
    no_w0 = w.copy()
    no_w0[:, :, 0] = 0
    for bad in (np.full_like(good, 0.3), nearest, by_parity(x, no_w0, b)):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b)


@pytest.mark.parametrize("name", ["one_step", "channels", "long", "reduced"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        want = expected_cycles(p["cin"], p["cout"], p["t_in"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
