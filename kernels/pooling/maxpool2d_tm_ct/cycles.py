"""maxpool2d_tm_ct's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def cycles(p: Mapping[str, Any]) -> int:
    """2 + h_out (ct (k^2 w_out + 3 + [k = 3] (1 + [w_out > 1])) + 3) + [k = 3, h_in odd, > 1]."""
    k, h, w = p.get("k", 3), p["h_in"], p["w_in"]
    ct = -(-p["channels"] // 128)
    if k == 3:
        h_out, w_out = (h - 1) // 2 + 1, (w - 1) // 2 + 1
        extra, bottom = 1 + (w_out > 1), h % 2 == 1 and h > 1
    else:
        h_out, w_out, extra, bottom = h // 2, w // 2, 0, False
    return 2 + h_out * (ct * (k * k * w_out + 3 + extra) + 3) + bottom
