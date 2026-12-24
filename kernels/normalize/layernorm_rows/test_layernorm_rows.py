"""layernorm_rows outputs a broken kernel could not produce, its cycle model,
the one-binary rule and the padding lanes.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the input passed through, beta alone, or not normalized per sample
(gamma and beta undone, each sample must have mean 0 and variance
var / (var + eps)). The cycle test pins the measured count to the header's
formula, so a pipeline regression (a bubble at a stage seam, a lost
prefetch) fails even when the values are right.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.cycles import cycle_formula
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _tiles(n):
    return -(-n // LANES)


def _mish(y):
    return y * np.tanh(np.logaddexp(0.0, y))


def _gelu(y):
    return y * 0.5 * (1.0 + np.vectorize(math.erf)(y / math.sqrt(2.0)))


ACTS = (lambda y: y, lambda y: np.maximum(y, 0.0), _mish, lambda y: y / (1.0 + np.exp(-y)), _gelu)


def layernorm(x, gamma, beta, eps, act=0):
    """float64 LayerNorm over the last axis (biased variance), then act
    (0 none, 1 relu, 2 mish, 3 silu, 4 gelu)."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps) * gamma + beta
    return ACTS[act](y)


def check_not_degenerate(actual, x, gamma, beta, eps):
    """Raise AssertionError unless ``actual`` ([batch, features], no relu) is
    a LayerNorm of ``x`` over its features."""
    if not actual.std() > 0.1:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, x, rtol=1e-2, atol=1e-2):
        raise AssertionError("output equals the input -- a pass-through")
    if np.allclose(actual, np.broadcast_to(beta, actual.shape), atol=1e-3):
        raise AssertionError("output is beta alone")
    z = (np.asarray(actual, dtype=np.float64) - beta) / gamma
    x64 = np.asarray(x, dtype=np.float64)
    var = x64.var(axis=1)
    np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-4, err_msg="a sample is not centred")
    np.testing.assert_allclose(
        z.var(axis=1), var / (var + eps), rtol=1e-4, err_msg="a sample is not unit variance"
    )
    np.testing.assert_allclose(actual, layernorm(x, gamma, beta, eps), rtol=1e-4, atol=1e-5)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


_CYCLES = cycle_formula(load_manifest(Path(__file__).parent))


def expected_cycles(batch, features):
    """cycles.py's count, for the tests here and the chains that add it up."""
    return _CYCLES({"batch": batch, "features": features})


@pytest.mark.parametrize(
    "name", ["default", "siglip", "widths[batch=3,features=300]", "tiles[features=4096]"]
)
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins["gamma"], ins["beta"], plan.params["eps"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "siglip")
    x, g, b, eps = ins["x"], ins["gamma"], ins["beta"], plan.params["eps"]
    good = layernorm(x, g, b, eps)
    check_not_degenerate(good, x, g, b, eps)
    mu = x.mean(axis=1, keepdims=True)
    for bad in (
        np.full_like(good, 0.3),
        x.astype(np.float64),
        np.broadcast_to(b, good.shape),
        (x - mu) * g + b,  # not scaled
        x / x.std(axis=1, keepdims=True) * g + b,  # not centred
    ):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, g, b, eps)


def test_the_two_pass_variance_beats_one_pass(kernel, cases, run_case):
    """The offset data (|mean| up to 4 standard deviations of 0.25..2) is where
    E[x^2] - mu^2 in FP32 loses digits: the kernel's error stays well under
    that of an FP32 one-pass variance."""
    case, plan, ins = _case(kernel, cases, "siglip")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    x, g, b, eps = ins["x"], ins["gamma"], ins["beta"], plan.params["eps"]
    want = layernorm(x, g, b, eps)
    x32 = x.astype(np.float32)
    mu = x32.mean(axis=1, keepdims=True, dtype=np.float32)
    ex2 = (x32 * x32).mean(axis=1, keepdims=True, dtype=np.float32)
    one_pass = (x32 - mu) / np.sqrt(ex2 - mu * mu + np.float32(eps)) * g + b
    kernel_err = np.abs(np.asarray(result.outputs["y"]) - want).max()
    one_pass_err = np.abs(one_pass - want).max()
    assert kernel_err < 1e-5 < one_pass_err, (kernel_err, one_pass_err)


def test_relu_zeroes_exactly_the_negative_outputs(kernel, cases, run_case):
    case, plan, ins = _case(kernel, cases, "relu[batch=4,features=768]")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"])
    pre = layernorm(ins["x"], ins["gamma"], ins["beta"], plan.params["eps"])
    assert 0.2 < (pre < 0).mean() < 0.8, "the data must cross relu's knee"
    assert np.all(y[pre < -1e-5] == 0.0)
    assert np.all(y[pre > 1e-5] > 0.0)


@pytest.mark.parametrize(
    "name",
    [
        "acts[features=64,act=2]",
        "acts[features=300,act=3]",
        "acts[features=64,act=4]",
        "acts[features=300,act=4]",
        "tdmpc2",
        "hpt",
    ],
)
def test_mish_and_silu_match_the_float64_reference(kernel, cases, run_case, name):
    """The EXACT stores apply the act named, on the normalized value: a
    float64 LN then mish / silu, and the data reaches the negative lobe."""
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    pre = layernorm(ins["x"], ins["gamma"], ins["beta"], p["eps"])
    assert 0.2 < (pre < 0).mean() < 0.8
    y = np.asarray(result.outputs["y"])
    np.testing.assert_allclose(y, ACTS[p["act"]](pre), rtol=1e-4, atol=1e-5)
    for other in {0, 1, 2, 3, 4} - {p["act"]}:
        assert not np.allclose(y, ACTS[other](pre), rtol=1e-3, atol=1e-3), other


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "siglip",
        "widths",
        "tiles",
        "wide",
        "widest",
        "relu",
        "constant",
        "acts",
        "tdmpc2",
        "hpt",
    ],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["batch"], p["features"])
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize(
    ("batch", "features", "cycles"),
    [(2, 4608, 554), (1, 28672, 1803), (1, 32768, 2059), (512, 512, 15884)],
)
def test_the_wide_model_widths_cost_what_the_formula_says(batch, features, cycles):
    """GR00T N1.5's LN(4608), OpenVLA-OFT's LN(28672), the declared max and
    TD-MPC2's LN(512) -> Mish over 512 tokens (every act costs the same),
    pinned by hand so a formula edit cannot move them silently. 15884 is the
    nightly case tdmpc2_512's count, and siglip_1024's 46094 (the header's)
    the same formula's; both ran in the emulator at exactly these counts, but
    the nightly tier does not run this folder's tests, so they stay formula
    values here."""
    assert expected_cycles(batch, features) == cycles


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


@pytest.mark.parametrize("features", [1, 64, 129, 300])
def test_the_padding_lanes_stay_zero(kernel, features):
    """y keeps x's layout: the lanes past features of each sample's last row
    are 0 in XMEM (a consumer that reduces over the lanes may read them)."""
    rng = np.random.default_rng(features)
    batch = 3
    x = (rng.uniform(-3.0, 3.0, (batch, features)) + 2.0).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, features).astype(np.float32)
    beta = rng.uniform(-0.5, 0.5, features).astype(np.float32)
    chain = Chain(FP32)
    step = chain.run(
        kernel,
        {"batch": batch, "features": features},
        {"x": x, "gamma": gamma, "beta": beta},
        check=True,
    )
    assert step.result.passed, step.result.describe()
    t = _tiles(features)
    rows = chain.read(step.resident["y"]).reshape(batch, t * LANES)
    assert np.all(rows[:, features:] == 0.0)
    np.testing.assert_allclose(rows[:, :features], layernorm(x, gamma, beta, 1e-5), atol=1e-5)
