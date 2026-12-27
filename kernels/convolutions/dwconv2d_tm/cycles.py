"""dwconv2d_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count (dwconv2d_tm.asm CYCLES)."""
    channels, h_in, w_in, kh, kw = (p[k] for k in ("channels", "h_in", "w_in", "kh", "kw"))
    sh, sw, ph, pw, act = (p[k] for k in ("sh", "sw", "ph", "pw", "act"))
    ct = _tiles(channels)
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    pixels = rows = 0
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        nkh = khend - khmin
        rows += 3 + (hlo + kh > h_in)
        for wo in range(w_out):
            wlo = wo * sw - pw
            kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
            nkw, kwr = kwend - kwmin, kw - kwend
            pixels += 2 * nkh * nkw + 2 * nkh + 4
            pixels += (khmin > 0) * (1 + khmin) + (kwmin > 0) * (1 + kwmin) + (kwr > 0) * (1 + kwr)
            pixels += (kwmin + kwr > 0) * (nkh - 1)
    return ct * (pixels + rows) + 3 * ct + 4 + act
