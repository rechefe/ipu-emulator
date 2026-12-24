"""conv_transpose1d_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: init, per output step its bound words, per output
    row ntaps * (cin + ct_in) + 3, the final step words and HALT."""
    cin = p["cin"]
    cout = p["cout"]
    t_in = p["t_in"]
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    cycles = 4 + (ct_in > 1) + 3
    for j in range(2 * t_in):
        tlo = j // 2 - 1 + j % 2
        ntaps = min(2, t_in - tlo) - max(0, -tlo)
        cycles += 2 * (j > 0) + 2 + (tlo < 0) + (tlo + 2 > t_in)
        cycles += ct_out * (ntaps * (cin + ct_in) + 3)
    return cycles
