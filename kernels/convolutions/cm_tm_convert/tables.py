"""cm_tm_convert's XMEM tables (``[kernel] tables``), per case: walk.py replays
the program's loads and stores, and each table gets the smallest consistent
``jump_back`` (pwconv2d_cm's rule).

  x   cm -> tm: per tile, per output pixel the tile's channel rows c nb + b
      (the first one loaded twice at a segment start); tm -> cm: per channel
      the pixel rows p ct + c // 128, p = 0 .. h w (the last one a prefetch
      past the region: ct overhead rows).
  y   one store a row, in order per tile (cm -> tm) or overall (tm -> cm).
  z   its one row, once.
"""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "cm_tm_convert_walk", Path(__file__).with_name("walk.py")
)
WALK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WALK)


def split(rows, jump_back):
    """(repetitions, largest reach) as ipu_harness.table_trace.split counts them."""
    at = np.asarray(rows, dtype=np.int64)
    again = np.concatenate([[0], np.cumsum(at[:-1] - at[1:] > jump_back)])
    # The running maximum within each repetition: each one raised clear of the last.
    raised = again * (int(at.max() - at.min()) + 1)
    high = np.maximum.accumulate(at + raised) - raised
    return int(again[-1]) + 1, int((high - at).max())


def smallest(rows, region_rows=None):
    """The smallest jump_back whose split reaches back no further than it."""
    over = 0 if region_rows is None else max(0, int(max(rows)) - region_rows + 1)
    rows = np.asarray(rows, dtype=np.int64)
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": over,
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    p = plan.params
    run = WALK.walk(p)
    g = WALK.geometry(p)
    if p["to_cm"]:
        x, y = "x_tm", "y_cm"
        x_rows = int(p["h"]) * int(p["w"]) * g["ct"]
    else:
        x, y = "x_cm", "y_tm"
        x_rows = int(p["channels"]) * g["nb"]
    return {x: smallest(run["x"], x_rows), y: smallest(run["y"]), "z": smallest([0])}
