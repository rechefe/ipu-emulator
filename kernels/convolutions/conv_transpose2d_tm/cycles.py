"""conv_transpose2d_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: start + dispatch, per y row-tile cin + ct_in + 1,
    two words a run, two an input row (the last: its exit test and HALT)."""
    cin = p["cin"]
    cout = p["cout"]
    h_in = p["h_in"]
    w_in = p["w_in"]
    k = p["k"]
    act = p["act"]
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    rows = k * k * h_in * w_in * ct_out
    return 4 + act + rows * (cin + ct_in + 1) + 2 * h_in * k * k * ct_out + 2 * h_in
