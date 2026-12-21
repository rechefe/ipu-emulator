"""ViT patch embedding on one Chain: patchify_tm -> gemm_tm, against torch's
Conv2d(3, out, kernel 14, stride 14) in float64 on a 28 x 28 x 3 image (2 x 2
patches). The Conv2d weight [out, C, P, P] is permuted to gemm_tm's
(out, ky, kx, c) in_features order, as patchify_tm's header says.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
P, SIZE, C, OUT = 14, 28, 3, 16


def test_patchify_into_gemm_equals_conv2d_stride_patch():
    rng = np.random.default_rng(14)
    img = rng.uniform(-1, 1, (SIZE, SIZE, C)).astype(np.float32)
    weight = rng.uniform(-0.1, 0.1, (OUT, C, P, P)).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, OUT).astype(np.float32)

    chain = Chain(FP32)
    patch = chain.run(
        load_manifest(HERE / "patchify_tm"),
        {"patch": P, "height": SIZE, "width": SIZE, "channels": C},
        {"img": img.reshape(SIZE, SIZE * C)},
        check=True,
    )
    assert patch.result.passed, f"patchify_tm: {patch.result.describe()}"
    tokens = (SIZE // P) ** 2
    embed = chain.run(
        load_manifest(HERE / "gemm_tm"),
        {"tokens": tokens, "in_features": P * P * C, "out_features": OUT, "has_bias": True},
        {
            "x": patch.resident["patches"],
            "w": weight.transpose(0, 2, 3, 1).reshape(OUT, -1),
            "b": bias,
        },
        check=True,
    )
    assert embed.result.passed, f"gemm_tm: {embed.result.describe()}"

    conv = F.conv2d(
        torch.from_numpy(img).double().permute(2, 0, 1)[None],
        torch.from_numpy(weight).double(),
        torch.from_numpy(bias).double(),
        stride=P,
    )[0]
    want = conv.permute(1, 2, 0).reshape(tokens, OUT).numpy()
    got = np.asarray(embed.result.outputs["y"], np.float64).reshape(tokens, OUT)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    assert want.std() > 0.05
    print(f"patch embed cycles: patchify {patch.result.cycles}, gemm {embed.result.cycles}")
