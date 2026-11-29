"""rmsnorm_rows outputs a broken kernel could not produce, its cycle model,
the one-binary rule and the padding lanes.

The guard fails an output that is constant, the input passed through, not
normalized per token (w undone, each token's RMS must be
sqrt(ms / (ms + eps))) or normalized with another token's scale (a lane
off by one in the per-token scalar). The cycle test pins the measured count
to the header's formula, so a lost pipeline slot fails even when the values
are right.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _tiles(n):
    return -(-n // LANES)


def rmsnorm(x, w, eps):
    """float64 LlamaRMSNorm over the last axis (w None: no weight)."""
    x = np.asarray(x, dtype=np.float64)
    y = x / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps)
    return y if w is None else y * w


def check_not_degenerate(actual, x, w, eps):
    """Raise AssertionError unless ``actual`` ([tokens, features]) is an
    RMSNorm of ``x`` over its features."""
    if not actual.std() > 0.1:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, x, rtol=1e-2, atol=1e-2):
        raise AssertionError("output equals the input -- a pass-through")
    z = np.asarray(actual, dtype=np.float64) / (1.0 if w is None else w)
    x64 = np.asarray(x, dtype=np.float64)
    ms = (x64 * x64).mean(axis=1)
    np.testing.assert_allclose(
        np.sqrt((z * z).mean(axis=1)),
        np.sqrt(ms / (ms + eps)),
        rtol=1e-4,
        err_msg="a token is not unit RMS",
    )
    np.testing.assert_allclose(actual, rmsnorm(x, w, eps), rtol=1e-4, atol=1e-5)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def expected_cycles(tokens, features, weight):
    """The header's count: weight 3 tokens T + G (T + 5) + 6, without
    2 tokens T + 5 G + 6 (G = groups of 128 tokens)."""
    t, g = _tiles(features), -(-tokens // LANES)
    if weight:
        return 3 * tokens * t + g * (t + 5) + 6
    return 2 * tokens * t + 5 * g + 6


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "expert",
        "groups[tokens=129,features=256]",
        "unweighted[tokens=241,features=960]",
        "wide",
    ],
)
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins.get("w"), plan.params["eps"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "expert")
    x, w, eps = ins["x"], ins["w"], plan.params["eps"]
    good = rmsnorm(x, w, eps)
    check_not_degenerate(good, x, w, eps)
    r = 1.0 / np.sqrt((x.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + eps)
    for bad in (
        np.full_like(good, 0.3),
        x.astype(np.float64),
        x * w,  # not normalized
        np.roll(good, 1, axis=0),  # another token's rows
        x * np.roll(r, 1, axis=0) * w,  # the next lane's scalar
        rmsnorm(x, None, eps),  # w dropped
    ):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, eps)


@pytest.mark.parametrize("name", ["default", "expert", "widths", "groups", "unweighted", "wide"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["tokens"], p["features"], p["weight"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


@pytest.mark.parametrize(("tokens", "features"), [(3, 1), (3, 64), (130, 129), (2, 300)])
def test_the_padding_lanes_stay_zero(kernel, tokens, features):
    """y keeps x's layout: the lanes past features of each token's last row
    are 0 in XMEM (the GEMM that follows reduces over them)."""
    rng = np.random.default_rng(features)
    x = rng.uniform(-3.0, 3.0, (tokens, features)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, features).astype(np.float32)
    chain = Chain(FP32)
    step = chain.run(kernel, {"tokens": tokens, "features": features}, {"x": x, "w": w}, check=True)
    assert step.result.passed, step.result.describe()
    rows = chain.read(step.resident["y"]).reshape(tokens, _tiles(features) * LANES)
    assert np.all(rows[:, features:] == 0.0)
    np.testing.assert_allclose(rows[:, :features], rmsnorm(x, w, 1e-5), atol=1e-5)
