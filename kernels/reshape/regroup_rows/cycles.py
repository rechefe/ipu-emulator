"""regroup_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def cycles(p: Mapping[str, Any]) -> int:
    """A word a vector and one a full row, twice when joining."""
    full = -(-p["count"] // p["slots"])
    return 2 + (2 if p["join"] else 1) * (p["count"] + full)
