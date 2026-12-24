"""conv1d_tm_blocked's exact cycles (``[kernel] cycles``): the program's loops, counted."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from ipu_isa.geometry import LANES

#: The x tiles a stretch: 2048 weight rows.
TILES = 16


def _tiles(n: int) -> int:
    return -(-n // LANES)


def stretches(cin: int) -> list[tuple[int, int]]:
    """A tap's stretches as ``(weight rows, x tiles)``: one, or two past 2048 channels."""
    ct = _tiles(cin)
    if ct <= TILES:
        return [(cin, ct)]
    return [(TILES * LANES, TILES), (cin - TILES * LANES, ct - TILES)]


def taps(p: Mapping[str, Any]) -> Iterator[tuple[int, int, int]]:
    """Each tap's output steps in range ``(lo, hi)`` (``hi < lo``: none), and
    the words that step it to the next (0: the last)."""
    t_in, k, stride, pad = p["t_in"], p["k"], p["stride"], p["pad"]
    lo, hi = -(-pad // stride), (t_in + 2 * pad - k) // stride
    for kk in range(k):
        yield lo, hi, 0 if kk == k - 1 else _step(p, kk, lo, hi)
        if (lo * stride + kk + 1 - pad) >= stride and lo > 0:
            lo -= 1
        if hi * stride + kk + 1 - pad > t_in - 1:
            hi -= 1


def _step(p: Mapping[str, Any], kk: int, lo: int, hi: int) -> int:
    first = lo * p["stride"] + kk + 1 - p["pad"]
    last = hi * p["stride"] + kk + 1 - p["pad"]
    down = 1 if first < p["stride"] else 2 if lo == 0 else 3
    return down + 1 + (last > p["t_in"] - 1)


def cycles(p: Mapping[str, Any]) -> int:
    """Init; per output tile the bias fill and the copy of its rows, and per
    tap its stretches, nb + cb + 1 words an output step each."""
    t_out = (p["t_in"] + 2 * p["pad"] - p["k"]) // p["stride"] + 1
    parts = stretches(p["cin"])
    step = sum(rows + ct + 1 for rows, ct in parts)
    tile = 2 + (t_out + 1) + 1 + t_out + 1
    for lo, hi, words in taps(p):
        tile += 1 + words + 1  # tap, to the next one, next_tap
        tile += 1 + (hi - lo + 1) * step + 2 * (len(parts) - 1) + 1 if hi >= lo else 1
    return 4 + _tiles(p["cout"]) * tile + 1
