"""resize_bilinear_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location(
    "resize_bilinear_tm_cycles_walk", Path(__file__).with_name("walk.py")
)
WALK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(WALK)


def cycles(p: Mapping[str, Any]) -> int:
    """walk.py's word-by-word replay of the program."""
    return WALK.walk(p)["cycles"]
