"""Cosmos CV8x8x8 mid-block spatial attention (one head of 512) on a Chain, new
and today's mapping (test_attn_cosmos_chain.py). Loaded by path.

* new: attn_scores_dot -> attn_softmax_tm -> attn_v_dot on token-major Q / K / V;
* today: the head split 4 x 128: attn_scores_hd, the 4 partial score
  matrices summed by 3 residual_add_rows calls, attn_softmax_tm, attn_v_hd on
  e copied a head (the copies on the host), K^T / V^T channel-major.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

HERE = Path(__file__).parent
LANES = 128
D = 512
SCALE = float(np.float32(math.log2(math.e) / math.sqrt(D)))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_cosmos", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HD = _load(HERE / "attn_scores_hd" / "gen.py", "hdgen")


def rng_qkv(n, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, scale, (n, D)).astype(np.float32) for _ in range(3)]


def spatial_torch(q, k, v):
    qt, kt, vt = (torch.from_numpy(x).double() for x in (q, k, v))
    return (torch.softmax(qt @ kt.T / math.sqrt(D), -1) @ vt).numpy()


def run_spatial(chain, q, k, v):
    lq, lk = q.shape[0], k.shape[0]
    sc = chain.run(
        load_manifest(HERE / "attn_scores_dot"), {"lq": lq, "lk": lk}, {"q": q, "k": k}, check=True
    )
    assert sc.result.passed, sc.result.describe()
    sm = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": 1, "lq": lq, "lk": lk, "exp2_scale": SCALE},
        {"s": sc.resident["s"]},
        check=True,
    )
    assert sm.result.passed, sm.result.describe()
    pv = chain.run(
        load_manifest(HERE / "attn_v_dot"),
        {"head_dim": D, "lq": lq, "lk": lk},
        {"e": sm.resident["e"], "rv": sm.resident["rv"], "v": v},
        check=True,
    )
    assert pv.result.passed, pv.result.describe()
    cycles = (sc.result.cycles, sm.result.cycles, pv.result.cycles)
    return np.asarray(pv.result.outputs["o"], np.float64), cycles


def run_spatial_old(chain, q, k, v):
    """Today: 4 heads of 128 over K^T, the 4 partial score matrices added by
    3 residual_add_rows calls (a head's score rows are contiguous), softmax,
    P V as 4 heads of 128 on e copied a head."""
    lq, lk = q.shape[0], k.shape[0]
    dims = {"heads": 4, "kv_heads": 4, "head_dim": 128, "lq": lq, "lk": lk}
    sc = chain.run(
        load_manifest(HERE / "attn_scores_hd"),
        {**dims, "masked": False},
        {"q": q, "k": HD.to_cm(k)},
        check=True,
    )
    assert sc.result.passed, sc.result.describe()
    parts = np.asarray(sc.result.outputs["s"], np.float32).reshape(4, -1, LANES)
    s = parts[0]
    for part in parts[1:]:
        add = chain.run(
            "residual_add_rows",
            {"tokens": LANES, "channels": s.shape[0]},
            {"a": s, "b": part},
            check=True,
        )
        assert add.result.passed, add.result.describe()
        s = np.asarray(add.result.outputs["y"], np.float32).reshape(-1, LANES)
    sm = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": 1, "lq": lq, "lk": lk, "exp2_scale": SCALE},
        {"s": s},
        check=True,
    )
    assert sm.result.passed, sm.result.describe()
    e = np.tile(np.asarray(sm.result.outputs["e"]), (4, 1))
    rv = np.tile(np.asarray(sm.result.outputs["rv"]), (4, 1))
    pv = chain.run(
        load_manifest(HERE / "attn_v_hd"), dims, {"e": e, "rv": rv, "v": HD.to_cm(v)}, check=True
    )
    assert pv.result.passed, pv.result.describe()
    return np.asarray(pv.result.outputs["o"], np.float64)


def check_head_split(tokens, seed):
    """The single-head chain and today's head split agree at ``tokens`` queries and keys."""
    q, k, v = rng_qkv(tokens, seed)
    chain = Chain(ElementFormat.FP32)
    new, _ = run_spatial(chain, q, k, v)
    np.testing.assert_allclose(new, run_spatial_old(chain, q, k, v), rtol=1e-4, atol=2e-5)
