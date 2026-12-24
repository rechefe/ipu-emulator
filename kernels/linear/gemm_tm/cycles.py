"""gemm_tm's exact cycles (``[kernel] cycles``), by its header's count
(gemm_tm.asm, CYCLES)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def agg_of(inp: int, out: int, agg_last: int = -1) -> int:
    """The kernel's derived agg: the last output tile by AGG when that is cheaper."""
    if agg_last >= 0:
        return agg_last
    r = out - LANES * (_tiles(out) - 1)
    return int(inp + 1 - _tiles(inp) * r > 0)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count (gemm_tm.asm, CYCLES)."""
    tokens = p.get("batch", 1) * p["tokens"]
    inp, out = p["in_features"], p["out_features"]
    ct_in, ct_out = _tiles(inp), _tiles(out)
    rows = tokens * ct_in
    pre = 3 * (rows + 1) if p["gated"] else 0
    if p["gated"] and p.get("gate_act", 0):
        pre += 4 + p["gate_act"]  # the silu copy's first word, gsel, B dispatch
    if p["cm_out"]:
        return pre + cm_cycles(p)
    agg = agg_of(inp, out, p["agg_last"])
    n_ve = ct_out - agg
    r = out - LANES * n_ve
    s = int(p["has_bias"]) + int(p["has_residual"])
    aw = 2 if s == 2 else 1
    token = 2 + n_ve * (inp + ct_in + s) + (aw + ct_in * (r + 1) if agg else 1)
    return 9 + pre + p["act_out"] + tokens * token


def cmr_of(p: Mapping[str, Any]) -> int:
    """The derived cmr: cm_out at one token by the token-major row when it is
    cheaper (or cm_row forces it), T <= 255 key tiles."""
    if p.get("batch", 1) * p["tokens"] != 1 or _tiles(p.get("cache_keys") or p["tokens"]) > 255:
        return 0
    if p.get("cm_row", -1) >= 0:
        return p["cm_row"]
    inp, out = p["in_features"], p["out_features"]
    ct_in, ct_out = _tiles(inp), _tiles(out)
    return int(out * (2 * ct_in - 1) + 2 - ct_out * (inp + ct_in + 1) > 0)


def cm_cycles(p: Mapping[str, Any]) -> int:
    """cm_out without the gated pass: start, dispatch, per key tile the window
    touches 6 + [first] + [last] + out (ct_in (nt + 1) + 1 + c0) words (c0 =
    the seed row's load: bias or cache), the end. cmr (one token by the row):
    15 + c0 + ct_out (in + ct_in + 1) + 2 out: per output tile the VE walk,
    TE and the tail, two words an output, one clamp word. batch > 1: 9 +
    sel once and the walk a batch, one word less a tile (no window's first
    tile to branch on), [first] + [last] (2) and 2 to step to the next."""
    out, ct_in = p["out_features"], _tiles(p["in_features"])
    tokens, s = p["tokens"], p.get("key_offset", 0) % LANES
    sel = 1 if p["has_bias"] else (2 if p.get("cache_write") else 0)
    c0 = int(sel > 0)
    if cmr_of(p):
        return 15 + c0 + _tiles(out) * (p["in_features"] + ct_in + 1) + 2 * out
    n_kw = _tiles(s + tokens)
    body, t = 0, 0
    for w in range(n_kw):
        nt = min(LANES - (s if w == 0 else 0), tokens - t)
        t += nt
        body += 6 + out * (ct_in * (nt + 1) + 1 + c0)
    batch = p.get("batch", 1)
    return 11 + sel + body if batch == 1 else 9 + sel + batch * (body - n_kw + 4)
