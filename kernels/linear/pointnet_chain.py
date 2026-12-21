"""DP3's PointNetEncoderXYZ on one Chain, shared by test_pointnet_chain.py
(100 points a frame, the default tier) and test_full_pointnet_chain.py (512,
the heavy tier): three pointnet_layer steps, maxpool_points, then the
final_projection's Linear 256 -> 64 on gemv_act, against the torch module's
math in float64 (data of the family's tests, loaded by path).

The encoder (DP3 ``pointnet_extractor.py``, ``use_layernorm=True``,
``final_norm='layernorm'``): per point Linear 3 -> 64, LayerNorm, ReLU,
Linear 64 -> 128, LayerNorm, ReLU, Linear 128 -> 256, LayerNorm, ReLU; then
``torch.max`` over the points of each frame; then ``final_projection`` =
Linear 256 -> 64 + LayerNorm(64). Random weights of the real shapes (torch's
default Linear initialisation, LayerNorm affine perturbed from 1 / 0), two
frames.

The pool is another family's kernel, kernels/pooling/maxpool_points/ (a
declared use: FAMILY_DEPS linear -> pooling, and its files are the tests'
data). The steps hand their outputs over in XMEM (``Resident``): layer k's y is
layer k+1's x, layer 3's y is the pool's x, the pool's y (features in the
lanes, a frame a batch row) gemv_act's x. Points ride the lanes frame-major,
each frame starting on a 128-point tile (maxpool_points' layout): 512 points
fill 4 tiles a frame exactly; 100 points take one tile a frame, the 28 lanes
past a frame's points zero in the point cloud and whatever the layers make of
them after that (the pool never reads them). The 64-wide LayerNorm of the
projection runs on the host, on gemv_act's output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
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
HERE = Path(__file__).parent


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


def run_encoder(cloud, mlp, projection):
    """The chain on ``cloud`` ([frames, points, 3]): the pooled [frames, 256],
    the projection's Linear [frames, 64] (gemv_act) and each step's cycles."""
    frames, points, _ = cloud.shape
    ftiles = -(-points // LANES)
    lanes = frames * ftiles * LANES
    x = np.zeros((3, frames, ftiles * LANES), dtype=np.float32)
    x[:, :, :points] = cloud.transpose(2, 0, 1)
    x = x.reshape(3, lanes)

    layer = load_manifest(HERE / "pointnet_layer")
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
    pooled = np.asarray(step.result.outputs["y"], dtype=np.float64)
    lin = projection[0]
    step = chain.run(
        load_manifest(HERE / "gemv_act"),
        {"batch": frames, "in_features": 256, "out_features": 64},
        {
            "x": step.resident["y"],
            "w": lin.weight.detach().numpy().astype(np.float32),
            "b": lin.bias.detach().numpy().astype(np.float32),
        },
        check=True,
    )
    assert step.result.passed, step.result.describe()
    cycles.append(step.result.cycles)
    return pooled, np.asarray(step.result.outputs["y"], dtype=np.float64), cycles


def check_the_encoder(points):
    """Run the chain at ``points`` a frame and hold it to torch."""
    rng = np.random.default_rng(points)
    cloud = rng.uniform(-1.0, 1.0, (FRAMES, points, 3)).astype(np.float32)
    mlp, projection = encoder(seed=points)

    pooled, linear, cycles = run_encoder(cloud, mlp, projection)

    with torch.no_grad():
        want = torch.max(mlp(torch.from_numpy(cloud).double()), dim=1)[0]  # [frames, 256]
        np.testing.assert_allclose(pooled, want.numpy(), rtol=1e-4, atol=1e-5)
        # final_projection: its Linear ran on the IPU (gemv_act), its LayerNorm here.
        feature = projection[1](torch.from_numpy(linear)).numpy()
        np.testing.assert_allclose(feature, projection(want).numpy(), rtol=1e-4, atol=1e-4)

    # Not degenerate: the frames differ, the features are spread and mostly
    # positive (a max of ReLU outputs; a channel negative at every point is 0).
    # The padding lanes are in the layers' outputs but not in the torch max,
    # so the match above also shows the pool never read them.
    assert np.abs(pooled[0] - pooled[1]).max() > 0.1
    assert pooled.std() > 0.1 and np.mean(pooled > 0) > 0.6
    bias = projection[0].bias.detach().numpy()
    assert np.abs(linear - bias).max() > 0.1, "gemv_act's output is its bias alone"
    macs = FRAMES * points * sum(a * b for a, b in zip(WIDTHS, WIDTHS[1:], strict=False))
    print(
        f"points={points} cycles per step {cycles}, total {sum(cycles)}, "
        f"useful MAC utilization {macs / (sum(cycles[:4]) * LANES):.1%}"
    )
