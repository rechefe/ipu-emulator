"""permute_rows' exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def cycles(p: Mapping[str, Any]) -> int:
    """A word a row and one a loop pass, and one for each row before the first."""
    words = p["n0"] * (1 + p["n1"] * (1 + p["n2"] * (1 + p["n3"] * (p["rows"] + 1))))
    return 4 + p["start"] + words
