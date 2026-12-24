"""attn_scores_hd's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """Per head 10 + per KV group 1 + per (head, query) 2 + T (D + masked);
    the phantom query of an odd lq 1 + T a head; 2 a 128-lane crossing of
    the head offsets; softcap: 3 + lq tq - heads (q / cap, a shorter dispatch), with a mask 2 + per head
    np (5 T + 3) + 1 (adding m / cap); 7 to start and stop. batch > 1: that a
    batch, 3 more (4 when the heads fill the last Q tile), 1 more a KV group;
    of the softcap, 1 (and 2 with a mask) are once a call."""
    heads = p["heads"]
    kv_heads = p["kv_heads"]
    head_dim = p["head_dim"]
    lq = p["lq"]
    lk = p["lk"]
    masked = p["masked"]
    softcap = bool(p["softcap_inv"])
    q_tiles = p["q_tiles"]
    batch = p["batch"]
    t, npq = -(-lk // LANES), -(-lq // 2)
    tq = max(q_tiles, -(-heads * head_dim // LANES))
    seed = int(masked and not softcap)
    cycles = 10 * heads + heads * lq * (2 + t * (head_dim + seed))
    cycles += (lq % 2) * heads * (1 + t) + kv_heads + 2 * (heads * head_dim // LANES)
    once = 7
    if softcap:
        cycles += 2 + lq * tq - heads  # q / cap; one dispatch word less a head
        once += 1
        if masked:
            cycles += heads * (npq * (5 * t + 3) + 1)
            once += 2
    if batch > 1:
        cycles += 3 + (heads * head_dim % LANES == 0) + kv_heads
    return once + batch * cycles
