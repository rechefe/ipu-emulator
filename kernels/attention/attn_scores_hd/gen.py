"""General-head_dim token-major attention data (attn_scores_hd, attn_v_hd).

Layouts (rows of 128 lanes, D = head_dim):

* q ``[batch * lq, 128 * tq]`` token-major, heads contiguous at stride D (zero
  past ``heads * D``), the batches stacked; k / v and s / e number the heads
  (KV heads) through the batches;
* k / v ``[kv_heads * D, lk]`` channel-major: row ``(D g + c) * T + kt``;
* m ``[lq, lk]`` query-major additive mask (0 / NEG);
* s / e ``[heads * np * T * 2, 128]`` pair-interleaved (attn_scores_tm/gen.py:
  ``to_pairs``), phantom query of an odd lq = 0; rv as attn_softmax_tm.

Mask kinds: those of gqa_scores/gen.py (``prefix``, ``self``, ``cross``,
``random``) plus ``causal`` (query i of the last lq of lk positions sees keys
0 .. lk - lq + i: decode at lq = 1 sees every key) and ``prefix_lm`` (pi0's
prefix-LM: the first lk - lq keys bidirectional for everyone, the suffix
causal; with lq = lk the prefix queries are the first rows).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

LANES = 128
_HERE = Path(__file__).resolve().parent


def _load(folder, name):
    spec = importlib.util.spec_from_file_location(
        f"{folder}_{name}_hd", _HERE.parent / folder / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TM = _load("attn_scores_tm", "gen")
NEG = TM._gqa_gen().NEG
to_pairs = TM.to_pairs
from_pairs = TM.from_pairs
rv_rows = TM.rv_rows


def tiles(n: int) -> int:
    return -(-n // LANES)


def allowed(kind: str, lq: int, lk: int, rng) -> np.ndarray:
    """``[lq, lk]`` bool: query i attends key s."""
    pos = np.arange(lk - lq, lk)[:, None]
    keys = np.arange(lk)[None, :]
    if kind == "causal":
        return np.broadcast_to(keys <= pos, (lq, lk)).copy()
    if kind == "prefix_lm":
        prefix = lk - lq if lk > lq else max(1, lk // 2)
        return (keys < prefix) | (keys <= pos)
    return TM.allowed(kind, lq, lk, rng)


def mask_bias(keep: np.ndarray) -> np.ndarray:
    return np.where(keep, 0.0, NEG)


def q_rows(q: np.ndarray, tq: int) -> np.ndarray:
    out = np.zeros((q.shape[0], LANES * tq), q.dtype)
    out[:, : q.shape[1]] = q
    return out


def to_cm(x: np.ndarray) -> np.ndarray:
    """Token-major ``[lk, kv * D]`` -> channel-major ``[kv * D, lk]``."""
    return np.ascontiguousarray(x.T)


def _f32(x):
    return np.asarray(x, np.float32).astype(np.float64)


def strided(x: np.ndarray, plan, rng, past) -> np.ndarray:
    """kv_tiles: ``x [rows, lk]`` in a layout of Ts = kv_tiles key tiles: the
    last computed tile's lanes past lk 0 (as the dense layout), the tiles
    the call never reads filled with ``past`` values."""
    p = plan.params
    lk, ts = p["lk"], p.get("kv_tiles", 0)
    if ts * LANES <= lk:
        return x
    out = np.zeros((x.shape[0], ts * LANES))
    out[:, :lk] = x
    out[:, tiles(lk) * LANES :] = past(rng, (x.shape[0], (ts - tiles(lk)) * LANES))
    return out


def _junk(rng, shape):
    return rng.uniform(-50.0, 50.0, size=shape)


def qkm(plan, rng):
    """attn_scores_hd's inputs: q, k (channel-major), the mask (when masked)."""
    p, d = plan.params, plan.derived
    heads, kv, hd, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    batch = p["batch"]
    q = rng.uniform(-1.0, 1.0, size=(batch * lq, heads * hd))
    k = rng.uniform(-1.0, 1.0, size=(lk, batch * kv * hd))
    out = {"q": _f32(q_rows(q, d["tq"])), "k": _f32(strided(to_cm(k), plan, rng, _junk))}
    if p["masked"]:
        out["m"] = strided(mask_bias(allowed(p["mask_kind"], lq, lk, rng)), plan, rng, _junk)
    return out


def pv(plan, rng):
    """attn_v_hd's inputs: numerators e in (0, 1] (pair-interleaved), their rv
    rows, V (channel-major)."""
    p = plan.params
    hd, lq, lk = p["head_dim"], p["lq"], p["lk"]
    heads, kv = p["batch"] * p["heads"], p["batch"] * p["kv_heads"]
    n2 = 2 * (-(-lq // 2))
    w = _f32(rng.uniform(0.01, 1.0, size=(heads, n2, lk)))
    v = rng.uniform(-1.0, 1.0, size=(lk, kv * hd))
    vt = strided(to_cm(v), plan, rng, _junk)
    return {"e": _f32(to_pairs(w)), "rv": _f32(rv_rows(w.sum(axis=-1))), "v": _f32(vt)}
