"""resize_bilinear_tm's scratch content and XMEM tables (``[kernel] tables``).

The scratch region s, from row 0 (walk.py's geometry):
  T'   (w_in + 3) * ct rows, zero: the vertical pass writes input column ix,
       tile t at row (ix + 1 - m0) * ct + t; the rest are the zero taps the
       horizontal pass reads past either edge (and one slack row).
  Kx   at kx0, a row per chunk of horizontal weights (walk.CHUNK outputs,
       the first chunk the short one): output j of the chunk has its left
       tap's weight in lane 1 + 2 j, its right tap's in lane 2 + 2 j; then a
       zero row (the last chunk's exit word loads one past).
  Ky   at ky0, a row per output row: the two vertical weights in lanes 0, 1.
Weights are torch's (F.interpolate, mode bilinear), from the exact fractions,
in FP32; a tap clamped at the border carries the whole weight.

Tables: x and y from walk.py's replay (the smallest consistent jump_back);
s is read and written throughout (whole_run).
"""

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "resize_bilinear_tm_walk", Path(__file__).with_name("walk.py")
)
WALK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WALK)
LANES = WALK.LANES


def horizontal_weights(wi, wo, align):
    """Per output (left tap T[u], right tap T[u + 1]) weights, u = floor(N / D)."""
    a, b, d = WALK.axis(wi, wo, align)
    out = []
    for o in range(wo):
        n = a * o + b
        u = n // d
        if u < 0:
            out.append((0.0, 1.0))  # torch clamps the source to 0: T[0]
        elif u >= wi - 1:
            out.append((1.0, 0.0))  # past the last column: T[w_in - 1]
        else:
            frac = Fraction(n, d) - u
            out.append((float(1 - frac), float(frac)))
    return out


def vertical_weights(hi, ho, align):
    """Per output row the weights of rows (uc, uc + 1), uc = clamp(u, 0, h_in - 2)."""
    a, b, d = WALK.axis(hi, ho, align)
    out = []
    for o in range(ho):
        n = a * o + b
        u = n // d
        if u < 0:
            out.append((1.0, 0.0))
        elif u >= hi - 1:
            out.append((0.0, 1.0))
        else:
            frac = Fraction(n, d) - u
            out.append((float(1 - frac), float(frac)))
    return out


def scratch(plan):
    """The s region's initial bytes."""
    p = plan.params
    g = WALK.geometry(p)
    image = np.zeros((g["srows"], LANES), dtype="<f4")
    hw = horizontal_weights(p["w_in"], p["w_out"], p["align_corners"])
    for o, (wa, wb) in enumerate(hw):
        c = 0 if o < g["n0"] else 1 + (o - g["n0"]) // WALK.CHUNK
        j = o if c == 0 else (o - g["n0"]) % WALK.CHUNK
        image[g["kx0"] + c, 1 + 2 * j : 3 + 2 * j] = (wa, wb)
    vw = vertical_weights(p["h_in"], p["h_out"], p["align_corners"])
    image[g["ky0"] : g["ky0"] + p["h_out"], :2] = vw
    return image.tobytes()


def split(rows, jump_back):
    """(repetitions, largest reach) as ipu_harness.table_trace.split counts them."""
    reps, reach = 1, 0
    previous = high = rows[0]
    for row in rows:
        if previous - row > jump_back:
            reps, high = reps + 1, row
        previous = row
        high = max(high, row)
        reach = max(reach, high - row)
    return reps, reach


def smallest(rows):
    """The smallest jump_back whose split reaches back no further than it."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            return {"repetitions": reps, "jump_back": jump_back, "walk": rows}
        jump_back = reach


def tables(plan):
    run = WALK.walk(plan.params)
    return {"x": smallest(run["x"]), "y": smallest(run["y"]), "s": {"whole_run": True}}
