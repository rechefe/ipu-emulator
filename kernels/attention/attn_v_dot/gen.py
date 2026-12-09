"""attn_v_dot's case data: softmax numerators e in (0, 1] in attn_softmax_tm's
pair-interleaved rows (heads 1), their rv rows, V token-major."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parent.parent / "attn_scores_tm" / "gen.py"
_SPEC = importlib.util.spec_from_file_location("attn_tm_gen_vdot", _PATH)
_TM = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TM)


def _f32(x):
    return np.asarray(x, np.float32).astype(np.float64)


def pv(plan, rng):
    p = plan.params
    lq, lk = p["lq"], p["lk"]
    n2 = 2 * (-(-lq // 2))
    w = _f32(rng.uniform(0.01, 1.0, size=(1, n2, lk)))
    v = _f32(rng.uniform(-1.0, 1.0, size=(lk, p["head_dim"])))
    return {"e": _f32(_TM.to_pairs(w)), "rv": _f32(_TM.rv_rows(w.sum(axis=-1))), "v": v}
