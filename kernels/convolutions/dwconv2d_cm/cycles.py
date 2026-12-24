"""dwconv2d_cm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ipu_isa.geometry import LANES

_SPEC = importlib.util.spec_from_file_location(
    "dwconv2d_cm_cycles_pack", Path(__file__).with_name("pack.py")
)
PACK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(PACK)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: start + prime + dispatch, per channel 1 + nb blocks."""
    k, g = p["k"], PACK.geometry(p)
    kp = (k - 1) // 2
    hi = (127 + kp * g["pitch"] + kp) // LANES
    mode = p["act"] + 2 * (k - 3)
    return 7 + hi + mode + p["channels"] * (1 + g["nb"] * (k * k + 1))
