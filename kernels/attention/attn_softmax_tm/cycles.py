"""attn_softmax_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """8 words a (query pair, key tile); per batch (<= 64 pairs of one head)
    12 (9 with one tile), one more for a full batch; 2 a head; 4 to start
    and stop."""
    heads = p["heads"]
    lq = p["lq"]
    lk = p["lk"]
    t, npq = -(-lk // LANES), -(-lq // 2)
    batches, full = heads * -(-npq // 64), heads * (npq // 64)
    return 8 * heads * npq * t + 4 + batches * (12 if t > 1 else 9) + full + 2 * heads
