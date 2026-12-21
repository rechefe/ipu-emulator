"""conv1d_tm outputs a broken kernel could not produce, its cycle model, and
the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, or the centre tap alone (the edge-tap bounds
dropping every other tap). The cycle test pins the measured count to the
formula in the header, so a pipeline regression (a bubble per MULT, a lost
prefetch) fails even when the values are right.
"""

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


def conv1d(x, w, b, stride, pad):
    """float64 time-major Conv1d: x [t_in, cin], w [cout, cin, k] -> [t_out, cout]."""
    t_in, k = x.shape[0], w.shape[2]
    t_out = (t_in + 2 * pad - k) // stride + 1
    xp = np.zeros((t_in + 2 * pad + k, x.shape[1]))
    xp[pad : pad + t_in] = x
    y = np.tile(b.astype(np.float64), (t_out, 1))
    for kk in range(k):
        y += xp[kk : kk + stride * t_out : stride][:t_out] @ w[:, :, kk].T.astype(np.float64)
    return y


def check_not_degenerate(actual, x, w, b, stride, pad):
    """Raise AssertionError unless ``actual`` is a conv that used every tap."""
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, np.broadcast_to(b, actual.shape), atol=1e-3):
        raise AssertionError("output is the bias alone")
    k = w.shape[2]
    centre = np.zeros_like(w)
    centre[:, :, k // 2] = w[:, :, k // 2]
    if k > 1 and np.allclose(actual, conv1d(x, centre, b, stride, pad), atol=1e-3):
        raise AssertionError("output uses the centre tap only")
    np.testing.assert_allclose(actual, conv1d(x, w, b, stride, pad), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def expected_cycles(cin, cout, t_in, k, stride, pad):
    """The header's count: init, per output step its bound words, per output
    row ntaps * (cin + ct_in) + 3, the final step word and HALT."""
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    t_out = (t_in + 2 * pad - k) // stride + 1
    cycles = 3 + (ct_in > 1) + 2
    for t in range(t_out):
        tlo = t * stride - pad
        ntaps = min(k, t_in - tlo) - max(0, -tlo)
        cycles += (t > 0) + 2 + (tlo < 0) + (tlo + k > t_in)
        cycles += ct_out * (ntaps * (cin + ct_in) + 3)
    return cycles


@pytest.mark.parametrize("name", ["default", "dp3_first", "downsample"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins["w"], ins["b"], p["stride"], p["pad"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "default")
    x, w, b = ins["x"], ins["w"], ins["b"]
    good = conv1d(x, w, b, 1, 2)
    check_not_degenerate(good, x, w, b, 1, 2)
    centre = np.zeros_like(w)
    centre[:, :, 2] = w[:, :, 2]
    for bad in (
        np.full_like(good, 0.3),
        np.broadcast_to(b, good.shape),
        conv1d(x, centre, b, 1, 2),
    ):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b, 1, 2)


@pytest.mark.parametrize(
    "name",
    ["single", "one_step", "even_taps", "wide_taps", "strides", "channels"],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        want = expected_cycles(p["cin"], p["cout"], p["t_in"], p["k"], p["stride"], p["pad"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_the_default_runs_at_the_load_floor(kernel, cases, run_case):
    """Within 0.2% of LOAD = one weight row per MULT + the x rows + the bias."""
    case, plan, _ = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    p = plan.params
    ct_in, ct_out = _tiles(p["cin"]), _tiles(p["cout"])
    floor = 0
    for t in range(plan.derived["t_out"]):
        tlo = t * p["stride"] - p["pad"]
        ntaps = min(p["k"], p["t_in"] - tlo) - max(0, -tlo)
        floor += ct_out * (ntaps * (p["cin"] + ct_in) + 1)
    assert floor <= result.cycles <= 1.002 * floor, (result.cycles, floor)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
