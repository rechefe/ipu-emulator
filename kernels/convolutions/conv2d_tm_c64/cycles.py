"""conv2d_tm_c64's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES
from ipu_kernels.convolutions.windows import cut, windows

_HALF = LANES // 2


def cycles(p: Mapping[str, Any]) -> int:
    """Two input pixels a word, and (``cout`` up to 64) two output pixels at
    once: the start, per output row its row words, per group of output pixels
    ST, S1-S3, its segments (SEG, MACs, x-row crossings, SEND) and its clips."""
    pixels = 2 if p["cout"] <= _HALF else 1
    # pai_mapping routes by these formulas: a refused shape must not get a count (gs_ok).
    assert pixels == 2 or p["sw"] % 2 == 0, "conv2d_tm_c64 takes cout > 64 with an even sw"
    w_out = (p["w_in"] + 2 * p["pw"] - p["kw"]) // p["sw"] + 1
    union, odd = p["kw"] + (pixels - 1) * p["sw"], p["pw"] % 2  # a group's window; its first half
    reach = (odd + union - 1) // 2
    clip, whole = (p["w_in"] + 1) // 2 - 1 - reach, (p["w_in"] - odd - union) // 2
    down = windows(p["h_in"], p["kh"], p["sh"], p["ph"])
    rows = sum(p["kh"] - before - after for before, after in down)
    words = sum(3 + (after > 0) + -(-w_out // pixels) * cut(before) for before, after in down)
    for group in range(-(-w_out // pixels)):
        at = group * pixels * p["sw"] - p["pw"]
        first, last = max(at, 0), min(at + union, p["w_in"]) - 1
        pair = (at - odd) // 2
        words += rows * (last // 2 - first // 2 + 2 + _HALF * (last - first + 1))
        words += len(down) * (
            4 + max(0, 2 - pair) * (pair < 0) + (4 + pair - clip) * (pair > whole)
        )
    return words + 6 + p["act"] + 3 * bool(p["residual"])
