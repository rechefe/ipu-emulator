"""cm_tm_convert_bf's XMEM tables (``[kernel] tables``), per case: walk.py
replays the program's x loads and y stores, and each gets the smallest
consistent ``jump_back`` (cm_tm_convert's rule).

  x   cm -> tm: the top swap stage's A and B rows per tile (B rows past the
      tile's channels reread A; one prefetch row past the region);
      tm -> cm: per tile the pixel rows p ct + t (a prefetch past the region).
  y   cm -> tm: one store a pixel, in order per tile; tm -> cm: the top
      stage's A' and B' rows.
  ws, tp, bm  scratch the program sweeps many times: whole_run.
  z   its one row, once.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cm_tm_convert_bf_walk", Path(__file__).with_name("walk.py")
)
WALK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WALK)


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


def smallest(rows, region_rows=None):
    """The smallest jump_back whose split reaches back no further than it."""
    over = 0 if region_rows is None else max(0, max(rows) - region_rows + 1)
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
    return {
        x: smallest(run["x"], x_rows),
        y: smallest(run["y"]),
        "z": smallest([0]),
        "ws": {"whole_run": True},
        "bm": {"whole_run": True},
        "tp" if p["to_cm"] else "tp_none": {"whole_run": True},
    }
