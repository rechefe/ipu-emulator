"""conv1d_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: init, per output step its bound words, per output
    row ntaps * (cin + ct_in) + 3, the final step word and HALT."""
    cin = p["cin"]
    cout = p["cout"]
    t_in = p["t_in"]
    k = p["k"]
    stride = p["stride"]
    pad = p["pad"]
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    t_out = (t_in + 2 * pad - k) // stride + 1
    cycles = 3 + (ct_in > 1) + 2
    for t in range(t_out):
        tlo = t * stride - pad
        ntaps = min(k, t_in - tlo) - max(0, -tlo)
        cycles += (t > 0) + 2 + (tlo < 0) + (tlo + k > t_in)
        cycles += ct_out * (ntaps * (cin + ct_in) + 3)
    return cycles
