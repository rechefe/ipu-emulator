"""gemv_act's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: dispatch and the act_in pass, per batch row the
    restart and per output tile in + ct_in + 1, the last restart word, HALT."""
    batch, inp, out = p["batch"], p["in_features"], p["out_features"]
    act_in, act_out = p["act_in"], p["act_out"]
    ct_in, ct_out = _tiles(inp), _tiles(out)
    return (
        6
        + 2 * (act_in > 0)
        + 2 * batch * ct_in
        + (act_out > 0)
        + (act_out == 2)
        + batch * (2 + ct_out * (inp + ct_in + 1))
    )
