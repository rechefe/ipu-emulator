"""DP3's PointNetEncoderXYZ on one Chain: three pointnet_layer steps, then
maxpool_points, against the torch module's math in float64.

The encoder (DP3 ``pointnet_extractor.py``, ``use_layernorm=True``,
``final_norm='layernorm'``): per point Linear 3 -> 64, LayerNorm, ReLU,
Linear 64 -> 128, LayerNorm, ReLU, Linear 128 -> 256, LayerNorm, ReLU; then
``torch.max`` over the points of each frame; then ``final_projection`` =
Linear 256 -> 64 + LayerNorm(64). Random weights of the real shapes (torch's
default Linear initialisation, LayerNorm affine perturbed from 1 / 0), two
frames.

The pool is another family's kernel, kernels/pooling/maxpool_points/ (a
declared use: FAMILY_DEPS linear -> pooling, and its files are this test's
data). The steps hand their outputs over in XMEM (``Resident``): layer k's y is
layer k+1's x, layer 3's y is the pool's x. Points ride the lanes
frame-major, each frame starting on a 128-point tile (maxpool_points'
layout): 512 points fill 4 tiles a frame exactly; 100 points take one tile a
frame, the 28 lanes past a frame's points zero in the point cloud and
whatever the layers make of them after that (the pool never reads them).
The 2 x 512 chain is about 351k cycles (several minutes in the emulator).

final_projection runs on the host here (float64, on the pool's output): on
the IPU it is a batch-2 features-in-lanes linear (kernels/linear/gemv_act)
plus a 64-wide LayerNorm, outside this chain.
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
FRAMES = 2
WIDTHS = [3, 64, 128, 256]


def encoder(seed):
    """PointNetEncoderXYZ's layers (mlp, final_projection) in float64."""
    torch.manual_seed(seed)
    layers = []
    for cin, cout in zip(WIDTHS, WIDTHS[1:], strict=False):
        norm = nn.LayerNorm(cout)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
        layers += [nn.Linear(cin, cout), norm, nn.ReLU()]
    projection = nn.Sequential(nn.Linear(256, 64), nn.LayerNorm(64))
    # The IPU holds the weights in FP32: the reference uses those values.
    mlp = nn.Sequential(*layers).float().double()
    return mlp, projection.float().double()


def run_encoder(cloud, mlp):
    """The chain on ``cloud`` ([frames, points, 3]); returns the pooled [frames, 256]
    and each step's cycles."""
    frames, points, _ = cloud.shape
    ftiles = -(-points // LANES)
    lanes = frames * ftiles * LANES
    x = np.zeros((3, frames, ftiles * LANES), dtype=np.float32)
    x[:, :, :points] = cloud.transpose(2, 0, 1)
    x = x.reshape(3, lanes)

    layer = load_manifest(Path(__file__).parent / "pointnet_layer")
    pool = load_manifest(kernel_tree() / "pooling" / "maxpool_points")
    chain = Chain(FP32)
    cycles = []
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    norms = [m for m in mlp if isinstance(m, nn.LayerNorm)]
    for lin, norm in zip(linears, norms, strict=True):
        wb = torch.cat([lin.weight, lin.bias[:, None]], dim=1).detach().numpy()
        gb = torch.stack([norm.weight, norm.bias]).detach().numpy()
        dims = {"cin": lin.in_features, "cout": lin.out_features, "points": lanes}
        step = chain.run(
            layer,
            dims,
            {"x": x, "wb": wb.astype(np.float32), "gb": gb.astype(np.float32)},
            check=True,
        )
        assert step.result.passed, step.result.describe()
        cycles.append(step.result.cycles)
        x = step.resident["y"]
    step = chain.run(
        pool, {"channels": 256, "frames": frames, "points": points}, {"x": x}, check=True
    )
    assert step.result.passed, step.result.describe()
    cycles.append(step.result.cycles)
    return np.asarray(step.result.outputs["y"], dtype=np.float64), cycles


@pytest.mark.parametrize("points", [512, 100])
def test_the_encoder_matches_torch(points):
    rng = np.random.default_rng(points)
    cloud = rng.uniform(-1.0, 1.0, (FRAMES, points, 3)).astype(np.float32)
    mlp, projection = encoder(seed=points)

    pooled, cycles = run_encoder(cloud, mlp)

    with torch.no_grad():
        want = torch.max(mlp(torch.from_numpy(cloud).double()), dim=1)[0]  # [frames, 256]
        np.testing.assert_allclose(pooled, want.numpy(), rtol=1e-4, atol=1e-5)
        feature = projection(torch.from_numpy(pooled)).numpy()  # final_projection on the host
        np.testing.assert_allclose(feature, projection(want).numpy(), rtol=1e-4, atol=1e-4)

    # Not degenerate: the frames differ, the features are spread and mostly
    # positive (a max of ReLU outputs; a channel negative at every point is 0).
    # The padding lanes are in the layers' outputs but not in the torch max,
    # so the match above also shows the pool never read them.
    assert np.abs(pooled[0] - pooled[1]).max() > 0.1
    assert pooled.std() > 0.1 and np.mean(pooled > 0) > 0.6
    macs = FRAMES * points * sum(a * b for a, b in zip(WIDTHS, WIDTHS[1:], strict=False))
    print(
        f"points={points} cycles per step {cycles}, total {sum(cycles)}, "
        f"useful MAC utilization {macs / (sum(cycles) * LANES):.1%}"
    )
