"""attn_v_hd's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """hv = heads * ncb virtual heads of w channels (D = 256: 2 of 128).
    Pass 1: 5 + per virtual head 2 + per (virtual head, query) 4 + T (w + 1)
    + per virtual head end 4 (D = 256: 4 / 6) + per KV group 1. Pass 2: 5 (6
    with one block) + per query 7 + 3 hv + 2 per full O row + 1 for a partial
    last one + 1 per 128 queries; HALT. batch > 1: pass 1 over every batch's
    heads, pass 2's queries a batch, and 2 a batch to step to the next."""
    heads, kv_heads, head_dim = p["heads"], p["kv_heads"], p["head_dim"]
    lq, lk, batch = p["lq"], p["lk"], p["batch"]
    t = -(-lk // LANES)
    w = min(head_dim, LANES)
    ncb = head_dim // w
    hv, hd = heads * ncb, heads * head_dim
    ends = 4 * hv if ncb == 1 else 10 * heads
    p1 = 5 + batch * (2 * hv + hv * lq * (4 + t * (w + 1)) + ends + kv_heads)
    per_q = 7 + 3 * hv + 2 * (hd // LANES) + (hd % LANES != 0)
    p2 = 5 + (ncb == 1) + batch * (lq * per_q + lq // 128 + 2 * (batch > 1))
    return p1 + p2 + 1
