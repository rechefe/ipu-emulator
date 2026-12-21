"""Cosmos tokenizer CV8x8x8 mid-block attention, exact single head of 512:

* spatial (CausalAttnBlock, per frame, 1024 tokens): attn_scores_dot ->
  attn_softmax_tm -> attn_v_dot equals torch's float64 attention, and
  today's mapping (the head split 4 x 128: attn_scores_hd + an add pass of
  the 4 partial score matrices + attn_softmax_tm + attn_v_hd on e copied a
  head, K^T / V^T from gemm_tm cm_out);
* temporal (CausalTemporalAttnBlock, every pixel over its T = 3 latent
  frames, causal): attn_scores_frames -> softmax_groups_tm (group 4) ->
  attn_v_frames equals torch's causal attention (there is no kernel for it
  today, so no old cost).

Q / K / V are gemm_tm's token-major rows (frame-major tokens t P + p). The
real shapes run past the harness case limit: old and new costs are the
kernels' pinned header formulas (each kernel's own test checks them against
the emulator), except the old path's add pass, which runs residual_add_rows
in the emulator at the real size (it has no pinned formula); small shapes
run the chains here.

The spatial gain is small: 1.009x a clip. The single-head kernels save the
add pass (3 residual_add_rows calls of 8192 rows a frame, about 4 cycles a
row) but cost about what the head split does in MACs. The old path's 3
copies of e a frame (P.V on e copied a head) are not charged, so the true
gap is a little larger.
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
from ipu_harness.params import check_params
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


COSMOS = _load(HERE / "cosmos.py", "cosmos")
SD = _load(HERE / "attn_scores_dot" / "test_attn_scores_dot.py", "sd")
VD = _load(HERE / "attn_v_dot" / "test_attn_v_dot.py", "vd")
SF = _load(HERE / "attn_scores_frames" / "test_attn_scores_frames.py", "sf")
VF = _load(HERE / "attn_v_frames" / "test_attn_v_frames.py", "vf")
SH = _load(HERE / "attn_scores_hd" / "test_attn_scores_hd.py", "sh")
SM = _load(HERE / "attn_softmax_tm" / "test_attn_softmax_tm.py", "sm")
VH = _load(HERE / "attn_v_hd" / "test_attn_v_hd.py", "vh")
GEMM = _load(HERE.parent / "linear" / "gemm_tm" / "test_gemm_tm.py", "gemm")
GEMM_TM = load_manifest(HERE.parent / "linear" / "gemm_tm")
SG = _load(HERE.parent / "softmax" / "softmax_groups_tm" / "test_softmax_groups_tm.py", "sg")
SCALE = COSMOS.SCALE

#: Cosmos CV8x8x8 (17 x 256^2 clip): the mid block at 32 x 32 latents, T = 3.
TOKENS, FRAMES = 1024, 3

#: Pinned per-clip cycles (old, new) and the temporal kernels' (no old path).
PINNED_SPATIAL = (38_545_446, 38_206_881)
PINNED_TEMPORAL = 66_913


@pytest.mark.parametrize(("lq", "lk"), [(5, 200), (130, 129), (4, 64)])
def test_spatial_matches_torch(lq, lk):
    q, k, v = COSMOS.rng_qkv(max(lq, lk), lq + lk)
    q, k, v = q[:lq], k[:lk], v[:lk]
    got, cycles = COSMOS.run_spatial(Chain(FP32), q, k, v)
    np.testing.assert_allclose(got, COSMOS.spatial_torch(q, k, v), rtol=1e-4, atol=2e-5)
    assert cycles[0] == SD.expected_cycles(lq, lk)
    assert cycles[2] == VD.expected_cycles(D, lq, lk)


def test_spatial_matches_todays_head_split():
    COSMOS.check_head_split(70, 11)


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
    q, k, v = COSMOS.rng_qkv(frames * pix, frames + pix, scale=0.5)
    got, cycles = run_temporal(Chain(FP32), q, k, v, frames, causal)
    np.testing.assert_allclose(
        got, temporal_torch(q, k, v, frames, bool(causal)), rtol=1e-4, atol=2e-5
    )
    assert cycles[0] == SF.expected_cycles(frames, pix, causal)
    assert cycles[1] == SG.expected_cycles(frames * pix // 32, LANES, 4)
    assert cycles[2] == VF.expected_cycles(frames, pix, causal)


def _gemm(**kw):
    """gemm_tm's complete parameters (its kernel.toml defaults) for the clip's K / V projection."""
    dims = {"tokens": FRAMES * TOKENS, "in_features": D, "out_features": D, "has_bias": True}
    return dict(check_params(GEMM_TM, {**dims, **kw}).params)


def score_add_cycles(rows):
    """One residual_add_rows call over ``rows`` score rows, run in the emulator."""
    ones = np.ones((rows, LANES), np.float32)
    step = Chain(FP32).run(
        "residual_add_rows", {"tokens": LANES, "channels": rows}, {"a": ones, "b": ones}
    )
    assert step.result.passed, step.result.describe()
    return step.result.cycles


def spatial_cycles():
    """A clip's spatial attention (3 frames), old and new: K and V
    projections over the clip (cm_out K^T / V^T today, plain token-major new),
    scores (+ the add pass today: 3 residual_add_rows calls of a head's
    TOKENS * T score rows a frame), softmax, P V."""
    t = TOKENS // LANES
    soft = SM.expected_cycles(1, TOKENS, TOKENS)
    old_kv = 2 * GEMM.cm_cycles(_gemm(cm_out=True))
    old = old_kv + FRAMES * (
        SH.expected_cycles(4, 4, 128, TOKENS, TOKENS, False)
        + 3 * score_add_cycles(TOKENS * t)
        + soft
        + VH.expected_cycles(4, 4, 128, TOKENS, TOKENS)
    )
    new_kv = 2 * GEMM.expected_cycles(_gemm())
    new = new_kv + FRAMES * (
        SD.expected_cycles(TOKENS, TOKENS) + soft + VD.expected_cycles(D, TOKENS, TOKENS)
    )
    return old, new


def temporal_cycles():
    """Every pixel over its 3 frames: scores, group-4 softmax, P V."""
    return (
        SF.expected_cycles(FRAMES, TOKENS)
        + SG.expected_cycles(FRAMES * TOKENS // 32, LANES, 4)
        + VF.expected_cycles(FRAMES, TOKENS)
    )


def test_cosmos_mid_block_old_vs_new():
    (so, sn), tn = spatial_cycles(), temporal_cycles()
    print(f"spatial: {so:,} -> {sn:,} ({so / sn:.3f}x); temporal: {tn:,}")
    assert (so, sn) == PINNED_SPATIAL
    assert tn == PINNED_TEMPORAL
    assert sn < so  # by 0.9 percent: see the module docstring
