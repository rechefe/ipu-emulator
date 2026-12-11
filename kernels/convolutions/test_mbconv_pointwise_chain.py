"""An MBConv's pointwise pair on one Chain, against torch in float64: the
1x1 expand 32 -> 144 (+ SiLU) on conv2d_tm, then the 1x1 project 144 -> 32
(+ the block's skip) both ways on the expand's y in XMEM:

- conv2d_tm in place: cin 144 = one whole x tile + a 16-channel tail tile
  (the tail bodies, kw = 1), one call;
- kernels/linear/gemm_tm with the pixels as tokens (a declared use:
  FAMILY_DEPS convolutions -> linear). A stride-1 1x1 conv is a GEMM and the
  two layouts are one: x row p * ct_in + it, y row p * ct_out + ot. gemm_tm
  puts the 32 outputs in its AGG tile (lanes = input channels): 2 + 2 +
  ct_in (32 + 1) = 70 words a pixel against conv2d_tm's 144 + 2 + 6 = 152
  at 32 / 128 lane fill (EfficientNet-B3's stage-2 projects: 2.2-3x).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.registry import kernel_tree
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent


def _load(path):
    spec = importlib.util.spec_from_file_location(f"mbconv_chain_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONV_PACK = _load(HERE / "conv2d_tm" / "pack.py")


def _f32(a):
    return a.astype(np.float32).astype(np.float64)


def _conv1x1(x, w, b):
    y = F.conv2d(
        torch.from_numpy(x).permute(2, 0, 1)[None], torch.from_numpy(w), torch.from_numpy(b)
    )
    return y[0].permute(1, 2, 0).numpy()


def test_the_project_runs_as_a_gemm_and_as_a_tail_conv():
    h, w_, c, e = 4, 5, 32, 144
    px = h * w_
    rng = np.random.default_rng(11)
    x = _f32(rng.uniform(-1, 1, (h, w_, c)))
    w1, b1 = _f32(rng.uniform(-0.3, 0.3, (e, c, 1, 1))), _f32(rng.uniform(-0.2, 0.2, e))
    w2, b2 = _f32(rng.uniform(-0.15, 0.15, (c, e, 1, 1))), _f32(rng.uniform(-0.2, 0.2, c))
    pre = _conv1x1(x, w1, b1)
    mid = pre / (1 + np.exp(-pre))
    want = _conv1x1(mid, w2, b2) + x

    chain = Chain(FP32)
    conv = load_manifest(HERE / "conv2d_tm")
    one = {"h_in": h, "w_in": w_, "kh": 1, "kw": 1}
    expand = chain.run(
        conv,
        {"cin": c, "cout": e, "act": 2, **one},
        {"x": x.astype(np.float32), "wb": CONV_PACK.pack_wb(w1, b1).astype(np.float32)},
        check=True,
    )
    assert expand.result.passed, expand.result.describe()
    y1 = expand.resident["y"]
    chain.hold(y1)

    tail = chain.run(
        conv,
        {"cin": e, "cout": c, "residual": True, **one},
        {"x": y1, "wb": CONV_PACK.pack_wb(w2, b2).astype(np.float32), "r": x.astype(np.float32)},
        check=True,
    )
    assert tail.result.passed, tail.result.describe()
    np.testing.assert_allclose(np.asarray(tail.result.outputs["y"]), want, rtol=1e-4, atol=1e-4)
    # conv2d_tm's TAIL count: a pixel cin + ct_in + 6, a row 3, + 3 + 4 + mode (3 + 6)
    assert tail.result.cycles == px * (e + 2 + 6) + h * 3 + 3 + 4 + 9

    gemm = load_manifest(kernel_tree() / "linear" / "gemm_tm")
    dims = {
        "tokens": px,
        "in_features": e,
        "out_features": c,
        "has_bias": True,
        "has_residual": True,
    }
    project = chain.run(
        gemm,
        dims,
        {
            "x": y1,
            "w": w2.reshape(c, e).astype(np.float32),
            "b": b2.astype(np.float32),
            "r": x.reshape(px, c).astype(np.float32),
        },
        check=True,
    )
    assert project.result.passed, project.result.describe()
    y = np.asarray(project.result.outputs["y"]).reshape(want.shape)
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-4)
    assert want.std() > 0.1 and not np.allclose(want, x, atol=1e-2)
    # gemm_tm's formula, the AGG tile with both seeds: 9 + tokens (2 + 2 + ct_in (out + 1))
    assert project.result.cycles == 9 + px * (2 + 2 + 2 * (c + 1))
