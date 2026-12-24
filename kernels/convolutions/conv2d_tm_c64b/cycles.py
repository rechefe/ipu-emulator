"""conv2d_tm_c64b's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location(
    "conv2d_tm_c64b_cycles_tables", Path(__file__).with_name("tables.py")
)
TABLES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(TABLES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: start + dispatch + the end test + HALT, a word per
    full block row, per full block its VA, VB, H1, H2 words and MACs and the
    tail store; then the odd tails (conv2d_tm_c64b.asm, ODD SIZES)."""
    res = int(p["residual"])
    odd_w, odd_h = p["w_in"] % 2, p["h_in"] % 2
    mode = 4 + res if p["act"] == 2 else p["act"] + 2 * res  # the dispatch test that branches
    total = 6 + mode + p["h_in"] // 2
    for _, top, bottom, left, right in TABLES.blocks(p):
        total += 1 + (4 + 384 - 128 * left) + (4 + 384 - 128 * right)
        total += 3 + res if top else 5 + res + 256 - 64 * left - 63 * right
        total += 2 + res if bottom else 4 + 256 - 64 * left - 63 * right
    if odd_w or odd_h:
        total += 1  # no HALT after the end test; the tails' entry and the half row's test
        total += odd_w + (not odd_h)  # the column's second setup word; HALT with no half row
    for _, top, bottom in TABLES.half_column(p):
        total += 16 + res + 512 - top * (1 + 128) - bottom * (2 - res + 128)
    if odd_h:
        total += 1  # the half row's setup word
        for _, left, right in TABLES.half_row(p):
            total += 12 + res + 640 - 128 * left - 128 * right
        total += 1 + (8 + res + 256 if odd_w else 1)  # the corner test; the corner or HALT
    return total
