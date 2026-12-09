"""Cosmos tokenizer CV8x8x8 mid-block attention, exact single head of 512:

* spatial (CausalAttnBlock, per frame, 1024 tokens): attn_scores_dot ->
  attn_softmax_tm -> attn_v_dot equals torch's float64 attention, and
  today's mapping (the head split 4 x 128: attn_scores_hd + an add pass of
  the 4 partial score matrices + attn_softmax_tm + attn_v_hd on e copied a
  head, K^T / V^T from gemm_tm cm_out);
* temporal (CausalTemporalAttnBlock, every pixel over its T = 3 latent
  frames, causal): attn_scores_frames -> softmax_groups_tm (group 4) ->
  attn_v_frames equals torch's causal attention (today: an [E] estimate,
  no kernel).

Q / K / V are gemm_tm's token-major rows (frame-major tokens t P + p). The
real shapes run past the harness case limit: old and new costs are the
kernels' pinned header formulas (each kernel's own test checks them against
the emulator); small shapes run the chains here.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
LANES = 128
D = 512


def _load(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_cosmos_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TM = _load(HERE / "attn_scores_tm" / "gen.py", "tmgen")
HD = _load(HERE / "attn_scores_hd" / "gen.py", "hdgen")
SD = _load(HERE / "attn_scores_dot" / "test_attn_scores_dot.py", "sd")
VD = _load(HERE / "attn_v_dot" / "test_attn_v_dot.py", "vd")
SF = _load(HERE / "attn_scores_frames" / "test_attn_scores_frames.py", "sf")
VF = _load(HERE / "attn_v_frames" / "test_attn_v_frames.py", "vf")
SH = _load(HERE / "attn_scores_hd" / "test_attn_scores_hd.py", "sh")
SM = _load(HERE / "attn_softmax_tm" / "test_attn_softmax_tm.py", "sm")
VH = _load(HERE / "attn_v_hd" / "test_attn_v_hd.py", "vh")
GEMM = _load(HERE.parent / "linear" / "gemm_tm" / "test_gemm_tm.py", "gemm")
SG = _load(HERE.parent / "softmax" / "softmax_groups_tm" / "test_softmax_groups_tm.py", "sg")
SCALE = float(np.float32(math.log2(math.e) / math.sqrt(D)))

#: Cosmos CV8x8x8 (17 x 256^2 clip): the mid block at 32 x 32 latents, T = 3.
TOKENS, FRAMES = 1024, 3

#: Pinned per-clip cycles (old, new).
PINNED_SPATIAL = (47_687_619, 38_206_881)
PINNED_TEMPORAL = (73_728, 66_913)


def _rng_qkv(n, seed, scale=1.0):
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
    """Today: 4 heads of 128 over K^T, the 4 partial score matrices added
    (the [E] pass, on the host here), softmax, P V as 4 heads of 128 on e
    copied a head."""
    lq, lk = q.shape[0], k.shape[0]
    dims = {"heads": 4, "kv_heads": 4, "head_dim": 128, "lq": lq, "lk": lk}
    sc = chain.run(
        load_manifest(HERE / "attn_scores_hd"),
        {**dims, "masked": False},
        {"q": q, "k": HD.to_cm(k)},
        check=True,
    )
    assert sc.result.passed, sc.result.describe()
    parts = TM.from_pairs(np.asarray(sc.result.outputs["s"], np.float64), 4, lq, lk)
    s = TM.to_pairs(parts.sum(axis=0, keepdims=True))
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


@pytest.mark.parametrize(("lq", "lk"), [(5, 200), (130, 129), (4, 64)])
def test_spatial_matches_torch(lq, lk):
    q, k, v = _rng_qkv(max(lq, lk), lq + lk)
    q, k, v = q[:lq], k[:lk], v[:lk]
    got, cycles = run_spatial(Chain(FP32), q, k, v)
    np.testing.assert_allclose(got, spatial_torch(q, k, v), rtol=1e-4, atol=2e-5)
    assert cycles[0] == SD.expected_cycles(lq, lk)
    assert cycles[2] == VD.expected_cycles(D, lq, lk)


def test_spatial_matches_todays_head_split():
    q, k, v = _rng_qkv(70, 11)
    chain = Chain(FP32)
    new, _ = run_spatial(chain, q, k, v)
    np.testing.assert_allclose(new, run_spatial_old(chain, q, k, v), rtol=1e-4, atol=2e-5)


def temporal_torch(q, k, v, frames, causal=True):
    """Every pixel attends over its own frames (token t P + p), causally."""
    qt, kt, vt = (torch.from_numpy(x).double().reshape(frames, -1, D) for x in (q, k, v))
    s = torch.einsum("tpc,spc->pts", qt, kt) / math.sqrt(D)
    if causal:
        s = s.masked_fill(torch.ones(frames, frames).triu(1).bool(), -math.inf)
    o = torch.einsum("pts,spc->tpc", torch.softmax(s, -1), vt)
    return o.reshape(-1, D).numpy()


def run_temporal(chain, q, k, v, frames, causal=1):
    pix = q.shape[0] // frames
    dims = {"frames": frames, "pixels": pix, "causal": causal}
    sc = chain.run(load_manifest(HERE / "attn_scores_frames"), dims, {"q": q, "k": k}, check=True)
    assert sc.result.passed, sc.result.describe()
    rows = frames * pix // 32
    sm = chain.run(
        load_manifest(HERE.parent / "softmax" / "softmax_groups_tm"),
        {"rows": rows, "features": LANES, "group": 4, "exp2_scale": SCALE},
        {"x": sc.resident["s"]},
        check=True,
    )
    assert sm.result.passed, sm.result.describe()
    pv = chain.run(
        load_manifest(HERE / "attn_v_frames"), dims, {"y": sm.resident["y"], "v": v}, check=True
    )
    assert pv.result.passed, pv.result.describe()
    cycles = (sc.result.cycles, sm.result.cycles, pv.result.cycles)
    return np.asarray(pv.result.outputs["o"], np.float64), cycles


@pytest.mark.parametrize(("frames", "pix", "causal"), [(3, 64, 1), (2, 32, 0), (4, 32, 1)])
def test_temporal_matches_torch(frames, pix, causal):
    q, k, v = _rng_qkv(frames * pix, frames + pix, scale=0.5)
    got, cycles = run_temporal(Chain(FP32), q, k, v, frames, causal)
    np.testing.assert_allclose(
        got, temporal_torch(q, k, v, frames, bool(causal)), rtol=1e-4, atol=2e-5
    )
    assert cycles[0] == SF.expected_cycles(frames, pix, causal)
    assert cycles[1] == SG.expected_cycles(frames * pix // 32, LANES, 4)
    assert cycles[2] == VF.expected_cycles(frames, pix, causal)


def _gemm(**kw):
    return GEMM._params(tokens=FRAMES * TOKENS, in_features=D, out_features=D, has_bias=True, **kw)


def spatial_cycles():
    """A clip's spatial attention (3 frames), old and new: K and V
    projections over the clip (cm_out K^T / V^T today, plain token-major new), scores
    (+ the [E] add pass: 3 adds a score row today), softmax, P V."""
    t = TOKENS // LANES
    soft = SM.expected_cycles(1, TOKENS, TOKENS)
    old_kv = 2 * GEMM.cm_cycles(_gemm(cm_out=True))
    old = old_kv + FRAMES * (
        SH.expected_cycles(4, 4, 128, TOKENS, TOKENS, False)
        + 3 * TOKENS * t * LANES  # [E] the partial-score sum, 3 adds an element
        + soft
        + VH.expected_cycles(4, 4, 128, TOKENS, TOKENS)
    )
    new_kv = 2 * GEMM.expected_cycles(_gemm())
    new = new_kv + FRAMES * (
        SD.expected_cycles(TOKENS, TOKENS) + soft + VD.expected_cycles(D, TOKENS, TOKENS)
    )
    return old, new


def temporal_cycles():
    """Every pixel over its 3 frames: today's [E] 6 (q, k) pairs x 12 rows a
    pixel; new: scores, group-4 softmax, P V."""
    old = 6 * TOKENS * 12
    new = (
        SF.expected_cycles(FRAMES, TOKENS)
        + SG.expected_cycles(FRAMES * TOKENS // 32, LANES, 4)
        + VF.expected_cycles(FRAMES, TOKENS)
    )
    return old, new


def test_cosmos_mid_block_old_vs_new():
    (so, sn), (to, tn) = spatial_cycles(), temporal_cycles()
    print(f"spatial: {so:,} -> {sn:,} ({so / sn:.3f}x); temporal: {to:,} [E] -> {tn:,}")
    assert (so, sn) == PINNED_SPATIAL
    assert (to, tn) == PINNED_TEMPORAL
    assert sn < so and tn < to
