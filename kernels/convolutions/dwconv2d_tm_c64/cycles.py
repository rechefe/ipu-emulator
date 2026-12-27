"""dwconv2d_tm_c64's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location(
    "dwconv2d_tm_c64_cycles_pack", Path(__file__).with_name("pack.py")
)
PACK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(PACK)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count (dwconv2d_tm_c64.asm CYCLES)."""
    h_in, kh, sh, ph, act = (p[k] for k in ("h_in", "kh", "sh", "ph", "act"))
    g = PACK.geometry(p)
    kwu, w2 = g["kwu"], g["w2"]
    h_out = (h_in + 2 * ph - kh) // sh + 1
    total = 5 + act + 2
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        nkh = khend - khmin
        total += 4 + khmin + (hlo * w2 > (h_in - kh) * w2)
        for q in g["pairs"]:
            start = 5 + 2 * q["lo"] + 2 * q["hi"] if q["e"] else 1
            total += start + nkh * (q["n"] + kwu) + 1
    return total
