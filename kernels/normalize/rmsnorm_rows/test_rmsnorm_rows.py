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


def expected_cycles(tokens, features, weight, modulate=False):
    """cycles.py's count, for the tests here and the chains that add it up."""
    formula = cycle_formula(load_manifest(Path(__file__).parent))
    params = {"tokens": tokens, "features": features, "weight": weight, "modulate": modulate}
    return formula(params)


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


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "expert",
        "widths",
        "groups",
        "unweighted",
        "wide",
        "widest",
        "adarms",
        "adarms_shapes",
        "acts",
        "dreamer",
        "dreamer_conv",
    ],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["tokens"], p["features"], p["weight"], p["modulate"])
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


@pytest.mark.parametrize("name", ["adarms[tokens=50]", "adarms_shapes[tokens=129,features=300]"])
def test_adarms_is_a_modulated_rmsnorm(kernel, cases, run_case, name):
    """pi0.5's adaRMS: undoing the shift and the 1 + scale leaves unit-RMS
    tokens, and the output is neither the plain RMSNorm nor the modulation."""
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    s1, shift = (np.asarray(v, dtype=np.float64) for v in ins["ws"])
    x, eps = ins["x"], plan.params["eps"]
    check_not_degenerate((y - shift) / s1, x, None, eps)
    plain = rmsnorm(x, None, eps)
    assert not np.allclose(y, plain, atol=1e-2), "modulation lost"
    assert not np.allclose(y, plain * s1, atol=1e-2), "shift lost"
    assert not np.allclose(y, plain + shift, atol=1e-2), "scale lost"


def test_qwen3_qk_norm_runs_as_rows_of_one_head(kernel):
    """Qwen3's q_norm / k_norm (head_dim 128, eps 1e-6, one weight for all
    heads): token-major q [tokens, heads * 128] is rmsnorm_rows' [tokens *
    heads, 128] in the same XMEM rows, so the per-head norm needs no kernel."""
    tokens, heads, d, eps = 5, 16, 128, 1e-6
    rng = np.random.default_rng(7)
    q = (rng.standard_normal((tokens, heads, d)) * rng.uniform(0.1, 3, (tokens, heads, 1))).astype(
        np.float32
    )
    w = rng.uniform(0.5, 1.5, d).astype(np.float32)
    step = Chain(FP32).run(
        kernel,
        {"tokens": tokens * heads, "features": d, "eps": eps},
        {"x": q.reshape(tokens * heads, d), "w": w},
        check=True,
    )
    assert step.result.passed, step.result.describe()
    y = np.asarray(step.result.outputs["y"], dtype=np.float64).reshape(tokens, heads, d)
    q64 = q.astype(np.float64)
    want = q64 / np.sqrt((q64 * q64).mean(axis=-1, keepdims=True) + eps) * w
    np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-6)


ACTS = {
    1: lambda v: np.maximum(v, 0.0),
    2: lambda v: v * np.tanh(np.log1p(np.exp(v))),
    3: lambda v: v / (1.0 + np.exp(-v)),
}


@pytest.mark.parametrize(
    "name",
    [
        "acts[tokens=1,features=300,act=1]",
        "acts[tokens=129,features=64,act=2]",
        "acts[tokens=2,features=300,act=3]",
        "dreamer",
    ],
)
def test_the_act_is_applied_to_the_weighted_norm(kernel, cases, run_case, name):
    """relu / mish / silu act on x * r * w (not before w), every act at the
    weight path's cycle count, and the data reaches the negative side."""
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    pre = rmsnorm(ins["x"], ins["w"], p["eps"])
    assert 0.2 < (pre < 0).mean() < 0.8, "the data must cross the act's knee"
    y = np.asarray(result.outputs["y"])
    np.testing.assert_allclose(y, ACTS[p["act"]](pre), rtol=1e-4, atol=1e-5)
    for other in {0, 1, 2, 3} - {p["act"]}:
        want = pre if other == 0 else ACTS[other](pre)
        assert not np.allclose(y, want, rtol=1e-3, atol=1e-3), other
    assert result.cycles == expected_cycles(p["tokens"], p["features"], True)


def test_act_is_refused_off_the_weight_path(kernel):
    for extra in ({"weight": False}, {"modulate": True}):
        with pytest.raises(Exception) as refused:  # noqa: B017 -- the assembler's parse error, by its text below
            assemble(plan_case(kernel, {"tokens": 2, "features": 64, "act": 3, **extra}, FP32))
        assert "act_needs_weight_mode_without_modulate" in str(refused.value), refused.value
