"""Token embedding on one Chain: gather_rows -> gemm_tm, against torch in
float64: rows of an embedding table picked by host-known token ids (a repeated
id and the first and last row included), then a Linear with bias.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
VOCAB, DIM, OUT = 40, 192, 24  # DIM 192: two table rows a token, the second half-filled
IDS = [3, 39, 0, 17, 3, 22, 8]


def test_gathered_embeddings_feed_the_gemm():
    rng = np.random.default_rng(5)
    table = rng.normal(0, 1, (VOCAB, DIM)).astype(np.float32)
    weight = rng.uniform(-0.1, 0.1, (OUT, DIM)).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, OUT).astype(np.float32)
    n = len(IDS)

    chain = Chain(FP32)
    gather = chain.run(
        load_manifest(HERE / "gather_rows"),
        {"vocab": VOCAB, "dim": DIM, "count": n, **{f"i{k}": t for k, t in enumerate(IDS)}},
        {"table": table},
        check=True,
    )
    assert gather.result.passed, f"gather_rows: {gather.result.describe()}"
    np.testing.assert_array_equal(np.asarray(gather.result.outputs["y"]), table[IDS])
    proj = chain.run(
        load_manifest(HERE / "gemm_tm"),
        {"tokens": n, "in_features": DIM, "out_features": OUT, "has_bias": True},
        {"x": gather.resident["y"], "w": weight, "b": bias},
        check=True,
    )
    assert proj.result.passed, f"gemm_tm: {proj.result.describe()}"

    want = (
        torch.from_numpy(table).double()[IDS] @ torch.from_numpy(weight).double().T
        + torch.from_numpy(bias).double()
    ).numpy()
    got = np.asarray(proj.result.outputs["y"], np.float64).reshape(n, OUT)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    print(f"token embed cycles: gather {gather.result.cycles}, gemm {proj.result.cycles}")
