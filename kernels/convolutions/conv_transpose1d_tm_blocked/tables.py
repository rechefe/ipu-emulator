"""conv_transpose1d_tm_blocked's XMEM tables (``[kernel] tables``), per case, by
its loop nest (conv_transpose1d_tm_blocked.asm):

  w   each tap's cin rows once a step, then on: one pass
  x   per (parity, output tile, tap) the rows of the x steps it reads
  ps  the fill 0 .. t_in, a row read then written a step of a tap, the copy 0 .. t_in
  y   per (parity, output tile), every other step's row
  b   a row an output tile, once a parity
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "convt1d_tm_blocked_split",
    Path(__file__).resolve().parents[2] / "attention" / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def tables(plan):
    p, d = plan.params, plan.derived
    t_in, ct_in, ct_out = p["t_in"], d["ct_in"], d["ct_out"]
    x, ps, y = [], [], []
    for parity in range(2):
        for ot in range(ct_out):
            ps += range(t_in + 1)
            for kk in range(2):
                shift = kk - 1 + parity  # the tap reads x[m + shift]
                steps = [m for m in range(t_in) if 0 <= m + shift < t_in]
                x += [(m + shift) * ct_in + it for m in steps for it in range(ct_in)]
                ps += steps
            ps += range(t_in + 1)
            y += [(2 * m + parity) * ct_out + ot for m in range(t_in)]
    return {
        "x": declare(x),
        "w": {"repetitions": 1, "jump_back": p["cin"] - 1},
        "b": declare(list(range(ct_out)) * 2),
        "ps": declare(ps),
        "y": declare(y),
    }
