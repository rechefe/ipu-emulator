"""concat_groups's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def cycles(p: Mapping[str, Any]) -> int:
    """A word a row and two a group."""
    return 3 + p["groups"] * (p["rows_a"] + p["rows_b"] + 2)
