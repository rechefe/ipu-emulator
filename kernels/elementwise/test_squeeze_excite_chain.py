"""Squeeze-excite (EfficientNet MBConv, RT-1's EfficientNet-B3) on one Chain:
global_avgpool_tm -> gemm_tm (FC reduce + bias + SiLU) -> gemm_tm (FC expand
+ bias) -> channel_scale_rows (sigmoid gate), against torchvision's
SqueezeExcitation math in float64.

The pool is kernels/pooling/global_avgpool_tm and the FCs kernels/linear/
gemm_tm (declared uses: FAMILY_DEPS elementwise -> pooling, linear). The map
is pixel-major [H * W, C] (conv2d_tm's layout); the FCs are one-token
linears, gemm_tm's x and y being one row a tile, the pool's and the scale's
layout. Each step's output stays in XMEM (``Resident``).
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


def squeeze_excite(x, fc1, fc2):
    """torchvision.ops.SqueezeExcitation (SiLU, sigmoid) on a pixel-major map."""
    s = x.mean(0, keepdim=True)
    return x * torch.sigmoid(fc2(nn.functional.silu(fc1(s))))


@pytest.mark.parametrize(("pixels", "channels", "squeeze"), [(49, 144, 6), (9, 300, 75)])
def test_squeeze_excite_matches_torch(pixels, channels, squeeze):
    torch.manual_seed(pixels)
    fc1, fc2 = nn.Linear(channels, squeeze), nn.Linear(squeeze, channels)
    fc1, fc2 = fc1.float().double(), fc2.float().double()
    rng = np.random.default_rng(channels)
    x = rng.uniform(-2.0, 2.0, (pixels, channels)).astype(np.float32)

    pool = load_manifest(kernel_tree() / "pooling" / "global_avgpool_tm")
    gemm = load_manifest(kernel_tree() / "linear" / "gemm_tm")
    scale = load_manifest(Path(__file__).parent / "channel_scale_rows")
    chain = Chain(FP32)
    cycles = []

    def run(manifest, dims, inputs):
        step = chain.run(manifest, dims, inputs, check=True)
        assert step.result.passed, step.result.describe()
        cycles.append(step.result.cycles)
        return step

    def linear(fc):
        return {
            "w": fc.weight.detach().numpy().astype(np.float32),
            "b": fc.bias.detach().numpy().astype(np.float32),
        }

    xs = chain.run(pool, {"pixels": pixels, "channels": channels}, {"x": x}, check=True)
    assert xs.result.passed, xs.result.describe()
    cycles.append(xs.result.cycles)
    dims = {"tokens": 1, "has_bias": True}
    h = run(
        gemm,
        dims | {"in_features": channels, "out_features": squeeze, "act_out": 1},
        {"x": xs.resident["y"], **linear(fc1)},
    )
    e = run(
        gemm,
        dims | {"in_features": squeeze, "out_features": channels},
        {"x": h.resident["y"], **linear(fc2)},
    )
    out = run(
        scale,
        {"rows": pixels, "features": channels, "gate": 1},
        {"x": x, "s": e.resident["y"]},
    )

    with torch.no_grad():
        want = squeeze_excite(torch.from_numpy(x).double(), fc1, fc2).numpy()
    got = np.asarray(out.result.outputs["out"], dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    # Not degenerate: the gate is neither 0, 1 nor constant over the channels.
    g = got / np.where(np.abs(x) > 1e-3, x, np.nan)
    gate = np.nanmean(g, axis=0)
    assert 0.05 < gate.min() and gate.max() < 0.95 and gate.std() > 0.01
    assert len(cycles) == 4
