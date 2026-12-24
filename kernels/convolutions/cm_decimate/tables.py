"""cm_decimate's XMEM tables (``[kernel] tables``), per case: walk.py replays
the program's x loads and y stores, and each gets the smallest consistent
``jump_back`` (dwconv2d_cm's rule).

  x   pass 1: rows 0 .. 3 (the prime), then two a Z row, 4 + 2 z, 5 + 2 z:
      the last four or five past the region (overhead_rows).
  y   one store a block, in order.
  z, m  scratch pass 2 sweeps after pass 1 (z) or once a channel (m): whole_run.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cm_decimate_walk", Path(__file__).with_name("walk.py")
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
    return {
        "x": smallest(run["x"], g["c"] * g["nb"]),
        "y": smallest(run["y"]),
        "z": {"whole_run": True},
        "m": {"whole_run": True},
    }
