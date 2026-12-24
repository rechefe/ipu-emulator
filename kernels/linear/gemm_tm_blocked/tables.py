"""gemm_tm_blocked's XMEM tables (``[kernel] tables``), per case, by its loop
nest (gemm_tm_blocked.asm). Per token block:

  w   each stretch (one output tile by one input block, at most 2048 rows) once
      a token, then on: a pass over W a token block, jump_back a stretch
  x   per stretch, the block's rows of its input tiles: within the token block
  y   per output tile, a row a token; r the same rows
  ps  rows 0 .. tokens - 1 a stretch, read before they are written
  b   a row an output tile

W's row-by-row walk (tokens x its rows) is not replayed: its declaration
follows from the stretches.
"""

import importlib.util
from pathlib import Path

_here = Path(__file__).resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cycles = _load("gemm_tm_blocked_cycles", _here.with_name("cycles.py"))
declare = _load(
    "gemm_tm_blocked_split", _here.parents[2] / "attention" / "attn_softmax_tm" / "tables.py"
).declare


def tables(plan):
    p, d = plan.params, plan.derived
    ct_in, ct_out = d["ct_in"], d["ct_out"]
    sizes, walk = _cycles.blocks(p), _cycles.stretches(p)
    x, y, b, ps = [], [], [], []
    first = 0
    for nt in sizes:
        for ot, tile in enumerate(walk):
            b.append(ot)
            at = 0
            for i, (_, cb) in enumerate(tile):
                for t in range(nt):
                    x += range((first + t) * ct_in + at, (first + t) * ct_in + at + cb)
                    ps += [t] * ((i > 0) + (i < len(tile) - 1))
                at += cb
            y += [(first + t) * ct_out + ot for t in range(nt)]
        first += nt
    longest = max(words for tile in walk for words, _ in tile)
    out = {
        "x": declare(x),
        "w": {"repetitions": len(sizes), "jump_back": longest - 1},
        "y": declare(y),
        "ps": declare(ps or [0]),
    }
    if p["has_bias"]:
        out["b"] = declare(b)
    if p["has_residual"]:
        out["r"] = declare(y)
    return out
