"""pwconv2d_cm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location(
    "pwconv2d_cm_cycles_pack", Path(__file__).with_name("pack.py")
)
PACK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(PACK)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: start + dispatch, per output channel 2 + nb rows
    (big cin: CH chunk reloads a row)."""
    res = int(p["res"])
    mode = p["act"] + 4 * res
    nb = PACK.geometry(p)["nb"]
    cin, ch = p["cin"], PACK.chunks(p["cin"])
    if ch == 1:
        return 5 + mode + p["cout"] * (2 + nb * (cin + 1 + res))
    one = cin - 255 * (ch - 1) == 1
    return 14 + mode + p["cout"] * nb * (cin + 1 + res + 2 * ch - one)
