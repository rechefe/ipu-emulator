"""attn_v_hd_blocked's exact cycles (``[kernel] cycles``): the program's loops, counted."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """Init 4; per virtual head 2, its queries 4 + T (w + 1) each, the step to
    the next (256: the halves' own), 1 more where the O tile goes on; per O
    tile of n heads 4, its queries 2 n + 1 each and 1 a further rv row; HALT."""
    heads, head_dim, lq = p["heads"], p["head_dim"], p["lq"]
    t, w = -(-p["lk"] // LANES), min(head_dim, LANES)
    two = head_dim // w == 2
    hv, m = heads * head_dim // w, LANES // w
    tiles = [min(m, hv - first) for first in range(0, hv, m)]
    steps = (6 * heads + 2 * p["kv_heads"]) if two else (2 * heads + p["kv_heads"])
    goes_on = hv - sum(n == m for n in tiles)
    p1 = hv * (2 + lq * (4 + t * (w + 1)) + 1) + steps + goes_on
    ends = (5 * hv + heads) if two else 4 * len(tiles)
    p2 = sum(lq * (2 * n + 1) + (lq - 1) // LANES for n in tiles) + ends
    return 4 + p1 + p2 + 1
