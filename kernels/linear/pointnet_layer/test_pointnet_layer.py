"""pointnet_layer outputs a broken kernel could not produce, its cycle model,
and the one-binary rule.

The golden comparison sees the weights as the region holds them, centred over
the outputs (pack.py); these checks hold the kernel to a numpy LayerNorm of
the RAW torch weights instead, with a large per-column offset in W and b, so
a kernel (or pack) that skipped the mean subtraction would be far off. They
also fail a constant output and one with no ReLU, and pin the measured cycles
to the header's formula, so a pipeline bubble fails even when the values are
right.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent
EPS = 1e-5


def layer(x, w, b, gamma, beta, centre=True):
    """float64 Linear -> LayerNorm over the outputs (axis 0) -> ReLU, channel-major."""
    z = w.astype(np.float64) @ x.astype(np.float64) + b.astype(np.float64)[:, None]
    mu = z.mean(axis=0) if centre else 0.0
    var = ((z - mu) ** 2).mean(axis=0)
    return np.maximum(0.0, (z - mu) / np.sqrt(var + EPS) * gamma[:, None] + beta[:, None])


def cycle_model(cin, cout, points):
    """The header's cycle count."""
    tiles = -(-points // LANES)
    crossings = (cout - 2) // 64 if cout >= 2 else 0
    per_tile = 4 * cout + 8 + 2 * crossings + (crossings > 0) + ((cout - 1) % 64 == 0 and cout > 1)
    per_tile -= cout == 1
    return 7 + cout * (tiles * (cin + 1) + 3) + tiles * per_tile


def check_not_degenerate(y, x, w, b, gamma, beta):
    """Raise AssertionError unless ``y`` is relu(LayerNorm(W x + b)) of the raw weights."""
    if not y.std() > 0.1:
        raise AssertionError("output is (near) constant -- degenerate result")
    zeros = np.mean(y == 0.0)
    if not 0.05 < zeros < 0.95:
        raise AssertionError(f"{zeros:.0%} of the outputs are 0: no ReLU, or nothing but ReLU")
    if np.allclose(y, layer(x, w, b, gamma, beta, centre=False), rtol=1e-2, atol=1e-2):
        raise AssertionError("output is not mean-subtracted")
    np.testing.assert_allclose(y, layer(x, w, b, gamma, beta), rtol=1e-4, atol=2e-5)


def _raw(cin, cout, points, seed):
    """Torch-like weights with a large shared offset per input column (and in b),
    which LayerNorm removes: only a kernel that subtracts the mean ignores it."""
    rng = np.random.default_rng(seed)
    bound = 1.0 / np.sqrt(cin)
    x = rng.uniform(-1.0, 1.0, (cin, points)).astype(np.float32)
    w = (rng.uniform(-bound, bound, (cout, cin)) + rng.uniform(-2, 2, (1, cin))).astype(np.float32)
    b = (rng.uniform(-bound, bound, cout) + 1.5).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, cout).astype(np.float32)
    beta = rng.uniform(-0.5, 0.5, cout).astype(np.float32)
    return x, w, b, gamma, beta


@pytest.mark.parametrize(("cin", "cout", "points"), [(3, 64, 1024), (64, 128, 300), (20, 129, 130)])
def test_the_output_is_layernorm_of_the_raw_weights(kernel, cin, cout, points):
    x, w, b, gamma, beta = _raw(cin, cout, points, seed=cin * 1000 + cout)
    step = Chain(FP32).run(
        kernel,
        {"cin": cin, "cout": cout, "points": points},
        {"x": x, "wb": np.concatenate([w, b[:, None]], axis=1), "gb": np.stack([gamma, beta])},
        check=True,
    )
    assert step.result.passed, step.result.describe()
    check_not_degenerate(np.asarray(step.result.outputs["y"]), x, w, b, gamma, beta)
    assert step.result.cycles == cycle_model(cin, cout, points)


def test_the_guard_fails_on_broken_outputs():
    x, w, b, gamma, beta = _raw(16, 48, 200, seed=7)
    right = layer(x, w, b, gamma, beta)
    check_not_degenerate(right, x, w, b, gamma, beta)
    with pytest.raises(AssertionError):  # no mean subtraction
        check_not_degenerate(layer(x, w, b, gamma, beta, centre=False), x, w, b, gamma, beta)
    with pytest.raises(AssertionError):  # no ReLU
        z = w.astype(np.float64) @ x + b[:, None]
        mu, sd = z.mean(axis=0), z.std(axis=0)
        check_not_degenerate((z - mu) / sd * gamma[:, None] + beta[:, None], x, w, b, gamma, beta)
    with pytest.raises(AssertionError):
        check_not_degenerate(np.full_like(right, 0.5), x, w, b, gamma, beta)


@pytest.mark.parametrize("name", ["layer1", "couts[cout=1]", "couts[cout=65]", "couts[cout=129]"])
def test_the_cycle_count_is_the_header_formula(cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = case.values
    assert result.cycles == cycle_model(p["cin"], p["cout"], p["points"])


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


def test_the_manifest_is_this_folder():
    assert load_manifest(HERE).name == "pointnet_layer"
