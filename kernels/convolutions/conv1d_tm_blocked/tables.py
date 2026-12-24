"""conv1d_tm_blocked's XMEM tables (``[kernel] tables``), per case, by its loop
nest (conv1d_tm_blocked.asm):

  w   each stretch once an output step the tap has in range, then on: one pass,
      jump_back a stretch (a tap out of range is skipped, its first row read)
  x   per output tile and stretch, the tap's x rows, tiles of the stretch
  ps  the fill 0 .. t_out, a row read then written a step, the copy 0 .. t_out
  y   per output tile, a row an output step
  b   a row an output tile

W's row-by-row walk is not replayed: its declaration follows from the stretches.
"""

import importlib.util
from pathlib import Path

_here = Path(__file__).resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cycles = _load("conv1d_tm_blocked_cycles", _here.with_name("cycles.py"))
declare = _load(
    "conv1d_tm_blocked_split", _here.parents[2] / "attention" / "attn_softmax_tm" / "tables.py"
).declare


def tables(plan):
    p, d = plan.params, plan.derived
    ct_in, ct_out, t_out = d["ct_in"], d["ct_out"], d["t_out"]
    parts = _cycles.stretches(p["cin"])
    x, ps = [], list(range(t_out + 1))
    for kk, (lo, hi, _) in enumerate(_cycles.taps(p)):
        at = 0
        for _, ct in parts:
            for t in range(lo, hi + 1):
                first = (t * p["stride"] + kk - p["pad"]) * ct_in + at
                x += range(first, first + ct)
                ps += [t]
            at += ct
    ps += range(t_out + 1)
    return {
        "x": declare(x * ct_out),
        "w": {"repetitions": 1, "jump_back": max(rows for rows, _ in parts) - 1},
        "b": declare(list(range(ct_out))),
        "ps": declare(ps * ct_out),
        "y": declare([t * ct_out + ot for ot in range(ct_out) for t in range(t_out)]),
    }
