"""DP3's obs_encoder final_projection on one Chain: kernels/linear/gemv_act
(Linear 256 -> 64, batch 2) into layernorm_rows (LayerNorm(64)), against
torch's Linear + LayerNorm in float64.

gemv_act is another family's kernel (a declared use: FAMILY_DEPS normalize
-> linear, and the whole tree is this test's data, tests_tree). Its y,
["batch", "out_features"] with a sample's features in the lanes and zero
past them, is layernorm_rows' x as it lies in XMEM (``Resident``): no host
copy, no repack. Random weights of the real shapes (torch's default Linear
initialisation, LayerNorm affine perturbed from 1 / 0); the pooled point
features feeding the projection are post-ReLU maxima, so x is positive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.registry import kernel_tree
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def projection(seed, inp, out):
    """final_projection = Linear(inp, out) + LayerNorm(out), FP32 weights in float64."""
    torch.manual_seed(seed)
    linear, norm = nn.Linear(inp, out), nn.LayerNorm(out)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.uniform_(-0.5, 0.5)
    return nn.Sequential(linear, norm).float().double()


def run_projection(feature, module, act=0):
    """The two-step chain on ``feature`` ([batch, in]); returns y [batch, out],
    the y rows as they lie in XMEM, and each step's cycles."""
    batch, inp = feature.shape
    linear, norm = module[0], module[1]
    out = linear.out_features
    gemv = load_manifest(kernel_tree() / "linear" / "gemv_act")
    ln = load_manifest(Path(__file__).parent / "layernorm_rows")
    chain = Chain(FP32)
    f32 = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
    first = chain.run(
        gemv,
        {"batch": batch, "in_features": inp, "out_features": out},
        {"x": feature.astype(np.float32), "w": f32(linear.weight), "b": f32(linear.bias)},
        check=True,
    )
    assert first.result.passed, first.result.describe()
    second = chain.run(
        ln,
        {"batch": batch, "features": out, "eps": norm.eps, "act": act},
        {"x": first.resident["y"], "gamma": f32(norm.weight), "beta": f32(norm.bias)},
        check=True,
    )
    assert second.result.passed, second.result.describe()
    rows = chain.read(second.resident["y"])
    y = np.asarray(second.result.outputs["y"], dtype=np.float64)
    return y, rows, (first.result.cycles, second.result.cycles)


@pytest.mark.parametrize(("batch", "inp", "out"), [(2, 256, 64), (3, 256, 200)])
def test_the_projection_matches_torch(batch, inp, out):
    rng = np.random.default_rng(out)
    feature = rng.uniform(0.0, 3.0, (batch, inp)).astype(np.float32)
    module = projection(seed=out, inp=inp, out=out)

    y, rows, cycles = run_projection(feature, module)

    with torch.no_grad():
        want = module(torch.from_numpy(feature).double()).numpy()
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-5)
    # Not degenerate: the samples differ and each is normalized; the lanes
    # past out stay 0 in XMEM.
    assert np.abs(y[0] - y[1]).max() > 0.1
    tiles = -(-out // LANES)
    assert np.all(rows.reshape(batch, tiles * LANES)[:, out:] == 0.0)
    print(f"batch={batch} {inp}->{out}: gemv_act {cycles[0]}, layernorm_rows {cycles[1]} cycles")


def test_the_relu_option_matches_torch():
    rng = np.random.default_rng(7)
    feature = rng.uniform(0.0, 3.0, (2, 256)).astype(np.float32)
    module = projection(seed=7, inp=256, out=64)
    y, _, _ = run_projection(feature, module, act=1)
    with torch.no_grad():
        want = torch.relu(module(torch.from_numpy(feature).double())).numpy()
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-5)
    assert 0.2 < (want == 0).mean() < 0.8


def test_the_mish_option_matches_torch():
    """TD-MPC2's block: Linear -> LayerNorm -> Mish (act 2)."""
    rng = np.random.default_rng(11)
    feature = rng.uniform(0.0, 3.0, (2, 256)).astype(np.float32)
    module = projection(seed=11, inp=256, out=200)
    y, _, _ = run_projection(feature, module, act=2)
    with torch.no_grad():
        want = torch.nn.functional.mish(module(torch.from_numpy(feature).double())).numpy()
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-5)
    assert (want < 0).mean() > 0.2, "the data must reach mish's negative lobe"
