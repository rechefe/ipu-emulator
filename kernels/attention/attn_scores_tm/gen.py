"""Token-major attention data (attn_scores_tm, attn_softmax_tm, attn_v_tm).

Layouts (rows of 128 lanes):

* q  ``[lq, 128 * tq]`` token-major: row ``i * tq + j`` holds features
  ``128 j .. 128 j + 127`` of query i (heads ``2 j`` and ``2 j + 1``), zero
  past ``heads * 64``.
* k / v ``[kv_heads * 64, lk]`` channel-major (K^T, V^T: gemm_tm cm_out):
  row ``(64 g + c) * ktiles + kt`` holds channel c of KV head g for keys
  ``128 kt .. 128 kt + 127``, zero past lk.
* m  ``[lq, lk]`` query-major additive mask: 0 (attend) or NEG.
* s / p ``[heads * np * ktiles * 2, 128]`` pair-interleaved scores: row
  ``((h * np + p) * ktiles + kt) * 2 + m`` holds keys of tile kt of query
  ``i = 2 p + m`` of head h, ``np = ceil(lq / 2)``; with odd lq the phantom
  query lq has scores 0.

The mask follows lerobot's ``make_att_2d_masks`` (gqa_scores/gen.py, loaded by
path): ``prefix`` (VLM prefix, padded language + a state token), ``self``
(expert self-attention: prefix + causal actions), ``cross`` (actions over the
prefix), ``random``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HEAD_DIM = 64
LANES = 128


def _gqa_gen():
    path = Path(__file__).resolve().parent.parent / "gqa_scores" / "gen.py"
    spec = importlib.util.spec_from_file_location("gqa_scores_gen_for_tm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiles(n: int) -> int:
    return -(-n // LANES)


def allowed(kind: str, lq: int, lk: int, rng) -> np.ndarray:
    """``[lq, lk]`` bool: query i attends key s."""
    return _gqa_gen().allowed(kind, lq, lk, rng)


def mask_bias(keep: np.ndarray) -> np.ndarray:
    """``[lq, lk]`` query-major: 0 where attended, NEG elsewhere."""
    return np.where(keep, 0.0, _gqa_gen().NEG)


def q_rows(q: np.ndarray, tq: int) -> np.ndarray:
    """``[lq, heads * 64]`` -> the q input ``[lq, 128 * tq]`` (zero past the heads)."""
    out = np.zeros((q.shape[0], LANES * tq), q.dtype)
    out[:, : q.shape[1]] = q
    return out


def to_cm(x: np.ndarray) -> np.ndarray:
    """Token-major ``[lk, kv * 64]`` (K or V) -> channel-major ``[kv * 64, lk]``
    (what gemm_tm's cm_out writes)."""
    return np.ascontiguousarray(x.T)


def to_pairs(per_head: np.ndarray) -> np.ndarray:
    """``[heads, lq, lk]`` -> the pair-interleaved ``[heads * np * ktiles * 2, 128]``
    (a phantom query of zeros when lq is odd)."""
    heads, lq, lk = per_head.shape
    npairs, t = -(-lq // 2), tiles(lk)
    buf = np.zeros((heads, 2 * npairs, t * LANES), per_head.dtype)
    buf[:, :lq, :lk] = per_head
    # [h, p, m, kt, lane] -> [h, p, kt, m, lane]
    blk = buf.reshape(heads, npairs, 2, t, LANES).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(blk).reshape(-1, LANES)


def from_pairs(rows: np.ndarray, heads: int, lq: int, lk: int) -> np.ndarray:
    """Inverse of :func:`to_pairs`: ``[heads, lq, lk]``."""
    npairs, t = -(-lq // 2), tiles(lk)
    blk = np.asarray(rows).reshape(heads, npairs, t, 2, LANES).transpose(0, 1, 3, 2, 4)
    return blk.reshape(heads, 2 * npairs, t * LANES)[:, :lq, :lk]


def _f32(x):
    return np.asarray(x, np.float32).astype(np.float64)


def qkm(plan, rng):
    """attn_scores_tm's inputs: q, k (key-tiled), the mask (when masked)."""
    p, d = plan.params, plan.derived
    heads, kv, lq, lk = p["heads"], p["kv_heads"], p["lq"], p["lk"]
    q = rng.uniform(-1.0, 1.0, size=(lq, heads * HEAD_DIM))
    k = rng.uniform(-1.0, 1.0, size=(lk, kv * HEAD_DIM))
    out = {"q": _f32(q_rows(q, d["tq"])), "k": _f32(to_cm(k))}
    if p["masked"]:
        out["m"] = mask_bias(allowed(p["mask_kind"], lq, lk, rng))
    return out


def scores(plan, rng):
    """attn_softmax_tm's input: pair-interleaved scores ~ N(0, scale_gen),
    masked like a SmolVLA call (NEG on the masked keys, 0 on the phantom query)."""
    p = plan.params
    heads, lq, lk = p["heads"], p["lq"], p["lk"]
    s = rng.normal(0.0, p["spread"], size=(heads, lq, lk))
    keep = allowed(p["mask_kind"], lq, lk, rng)
    s = np.where(keep[None], s, _gqa_gen().NEG)
    return {"s": _f32(to_pairs(s))}


def pv(plan, rng):
    """attn_v_tm's inputs: softmax-like P (pair-interleaved, rows sum to 1,
    phantom query uniform) and V (key-tiled)."""
    p = plan.params
    heads, kv, lq, lk = p["heads"], p["kv_heads"], p["lq"], p["lk"]
    w = rng.exponential(1.0, size=(heads, 2 * (-(-lq // 2)), lk))
    w /= w.sum(axis=-1, keepdims=True)
    v = rng.uniform(-1.0, 1.0, size=(lk, kv * HEAD_DIM))
    rows = to_pairs(w[:, : 2 * (-(-lq // 2))])
    return {"p": _f32(rows), "v": _f32(to_cm(v))}
