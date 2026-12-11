"""ResNet-18's front on one Chain: the RGB stem as a token-major GEMM over
host im2col patches, and the 64-channel stage (two basic blocks, then
layer2.0's 3x3 s2 conv and 1x1 s2 downsample) on conv2d_tm_c64, against
torch in float64.

The stage stays packed: every 64-channel tensor is conv2d_tm_c64's P64
layout (two pixels a row), each conv's y is the next conv's x and the
second block's residual r in XMEM (``Resident``), and the stage exit's 3x3
s2 / 1x1 s2 convs read P64 and write one pixel a row (conv2d_tm's layout).
BatchNorm is folded into the convs (conv2d_tm's pack.fold_batchnorm).

The stem uses kernels/linear/gemm_tm (a declared use: FAMILY_DEPS
convolutions -> linear): pixels are tokens, the 147 = 3 * 7 * 7 patch
features (conv2d_tm's pack.im2col, wb's column order) the reduction, the 64
output channels the lanes (gemm_tm's AGG tile): 12 + 133 cycles a pixel,
55% of the lanes at 224 x 224 against conv2d_tm's 34%.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.registry import kernel_tree
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent


def _load(path):
    spec = importlib.util.spec_from_file_location(f"resnet_chain_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONV_PACK = _load(HERE / "conv2d_tm" / "pack.py")


def conv(rng, cin, cout, k):
    """A conv + eval BatchNorm folded, FP32-held: (w [cout, cin, k, k], b)."""
    bound = 1.0 / np.sqrt(cin * k * k)
    w = rng.uniform(-bound, bound, (cout, cin, k, k))
    bn = (
        rng.uniform(0.5, 1.5, cout),
        rng.uniform(-0.2, 0.2, cout),
        rng.normal(0, 0.1, cout),
        rng.uniform(0.5, 2, cout),
    )
    w, b = CONV_PACK.fold_batchnorm(w, None, bn)
    return w.astype(np.float32).astype(np.float64), b.astype(np.float32).astype(np.float64)


def torch_conv(x, wb, stride, pad):
    """float64 torch Conv2d, pixel-major [h, w, c] in and out."""
    w, b = wb
    y = F.conv2d(
        torch.from_numpy(x).permute(2, 0, 1)[None],
        torch.from_numpy(w),
        torch.from_numpy(b),
        stride=stride,
        padding=pad,
    )
    return y[0].permute(1, 2, 0).numpy()


def test_the_stem_runs_as_a_gemm_over_patches():
    rng = np.random.default_rng(7)
    img = rng.uniform(-1, 1, (11, 10, 3)).astype(np.float32).astype(np.float64)
    w, b = conv(rng, 3, 64, 7)
    patches = CONV_PACK.im2col(img, 7, 7, (2, 2), (3, 3))
    tokens = patches.shape[0]
    gemm = load_manifest(kernel_tree() / "linear" / "gemm_tm")
    dims = {
        "tokens": tokens,
        "in_features": 147,
        "out_features": 64,
        "has_bias": True,
        "act_out": 3,
    }
    step = Chain(FP32).run(
        gemm,
        dims,
        {
            "x": patches.astype(np.float32),
            "w": w.reshape(64, -1).astype(np.float32),
            "b": b.astype(np.float32),
        },
        check=True,
    )
    assert step.result.passed, step.result.describe()
    want = np.maximum(torch_conv(img, (w, b), 2, 3), 0)
    y = np.asarray(step.result.outputs["y"]).reshape(want.shape)
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-5)
    assert (want > 0).mean() > 0.2 and want.std() > 0.05
    assert step.result.cycles == 12 + 133 * tokens  # gemm_tm's formula: AGG tile, bias, relu


@pytest.mark.parametrize("size", [(6, 6), (5, 7)])
def test_the_64_channel_stage_stays_packed(size):
    h, w_ = size
    rng = np.random.default_rng(h * 10 + w_)
    x0 = rng.uniform(-1, 1, (h, w_, 64)).astype(np.float32).astype(np.float64)
    blocks = [(conv(rng, 64, 64, 3), conv(rng, 64, 64, 3)) for _ in range(2)]
    down, short = conv(rng, 64, 128, 3), conv(rng, 64, 128, 1)

    kernel = load_manifest(HERE / "conv2d_tm_c64")
    chain = Chain(FP32)
    geo3 = {"h_in": h, "w_in": w_, "kh": 3, "kw": 3, "ph": 1, "pw": 1}

    def run(x, wb, r=None, **p):
        dims = {"cin": 64, **p, "residual": r is not None}
        ins = {"x": x, "wb": CONV_PACK.pack_wb(*wb).astype(np.float32)}
        if r is not None:
            ins["r"] = r
        step = chain.run(kernel, dims, ins, check=True)
        assert step.result.passed, step.result.describe()
        return step

    x, want = x0.astype(np.float32), x0
    for (wa, wb_), first in zip(blocks, (True, False), strict=True):
        mid = run(x, wa, cout=64, act=1, **geo3)
        out = run(mid.resident["y"], wb_, r=x, cout=64, act=1, **geo3)
        assert first or not isinstance(x, np.ndarray)  # block 2's shortcut is block 1's y in XMEM
        x = out.resident["y"]
        want = np.maximum(
            torch_conv(np.maximum(torch_conv(want, wa, 1, 1), 0), wb_, 1, 1) + want, 0
        )
    # cout 128: y one pixel a row (the stage exit), so y_p64 = 0
    y_down = run(x, down, cout=128, act=1, y_p64=0, **dict(geo3, sh=2, sw=2))
    y_short = run(x, short, cout=128, y_p64=0, h_in=h, w_in=w_, kh=1, kw=1, sh=2, sw=2)

    np.testing.assert_allclose(np.asarray(out.result.outputs["y"]), want, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(y_down.result.outputs["y"]),
        np.maximum(torch_conv(want, down, 2, 1), 0),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(y_short.result.outputs["y"]), torch_conv(want, short, 2, 0), rtol=1e-4, atol=1e-4
    )
    assert want.std() > 0.1 and (want > 0).mean() > 0.2
