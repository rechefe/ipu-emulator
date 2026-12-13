"""attn_scores_frames / attn_v_frames case data and R_MASK images (attn_v_frames
loads this module by path): token-major frame-major rows (token t P + p, 4
rows of 128 lanes a token), probabilities in softmax_groups_tm's rows."""

from __future__ import annotations

import numpy as np

LANES = 128


def _f32(x):
    return np.asarray(x, np.float32).astype(np.float64)


def allowed(frames: int, causal: bool) -> np.ndarray:
    """``[4, 4]`` bool: query frame t sees key frame s (group 4: lanes past
    the frames never)."""
    t, s = np.arange(4)[:, None], np.arange(4)[None, :]
    keep = s < frames
    return keep & (s <= t) if causal else np.broadcast_to(keep, (4, 4)).copy()


NEG = -1e30


def frame_seeds(plan) -> bytes:
    """Row t (FP32): lane 4 i + s 0 when query frame t sees key frame s, else NEG."""
    p = plan.params
    keep = allowed(p["frames"], p["causal"])
    rows = [np.where(np.tile(keep[t], LANES // 4), 0.0, NEG) for t in range(p["frames"])]
    return np.asarray(rows, "<f4").tobytes()


def qk(plan, rng):
    p = plan.params
    n = p["frames"] * p["pixels"]
    return {
        "q": _f32(rng.uniform(-1.0, 1.0, size=(n, 512))),
        "k": _f32(rng.uniform(-1.0, 1.0, size=(n, 512))),
    }


def yv(plan, rng):
    """attn_v_frames' inputs: group-4 probabilities (0 at masked keys) and v."""
    p = plan.params
    n, frames, pix = p["frames"] * p["pixels"], p["frames"], p["pixels"]
    keep = allowed(frames, p["causal"])
    y = rng.uniform(0.01, 1.0, size=(frames, pix, 4)) * keep[:frames, None, :]
    y = y / y.sum(-1, keepdims=True)
    return {"y": _f32(y.reshape(-1, LANES)), "v": _f32(rng.uniform(-1.0, 1.0, size=(n, 512)))}
