"""groupnorm_mish's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: work is touched only with ``film`` (a bool, which
the shape grammar cannot read), and the segment count (masks) is a walk over
the groups and tiles. The hook replays the rows the program touches, in its
order (groupnorm_mish.asm), and splits them as ``ipu_harness.tables`` does: a
repetition starts at a backward jump larger than ``jump_back``, and
``jump_back`` is the smallest value covering every repetition's reach below
its highest row.

  x      S1 and E each walk rows 0 .. channels - 1, prefetching one row past
         (film re-reads each block's first row after the block's Y).
  gamma  W2 and W3 read rows 0 .. tiles - 1 each: 2 repetitions.
  beta   W3: once.  scale, bias (film only): one row per block.
  masks  W2 and W3 each read rows 0 .. segments.  aux: live all run.
  work   film only, per block of nb rows: Z writes 0 .. nb - 1, Y reads
         0 .. nb (its last prefetch is past a full block).
"""

import importlib.util
from pathlib import Path

LANES = 128


def _masks():
    spec = importlib.util.spec_from_file_location(
        "_gnm_masks", Path(__file__).with_name("masks.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _work_rows(channels):
    rows = []
    for base in range(0, channels, LANES):
        nb = min(LANES, channels - base)
        rows += list(range(nb)) + list(range(nb + 1))
    return rows


def _split(rows, jump_back):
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


def _declare(rows, overhead_rows=0):
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            out = {"repetitions": reps, "walk": rows}
            if jump_back:
                out["jump_back"] = jump_back
            if overhead_rows:
                out["overhead_rows"] = overhead_rows
            return out
        jump_back += 1


def tables(plan):
    channels, groups = plan.params["channels"], plan.params["groups"]
    tiles = -(-channels // LANES)
    segments = len(_masks().segments(channels, groups))
    out = {
        "x": {"repetitions": 2, "overhead_rows": 1},
        "y": {},
        "gamma": _declare(list(range(tiles)) * 2),
        "beta": {},
        "aux": {"whole_run": True},
        "masks": _declare(list(range(segments + 1)) * 2),
    }
    if plan.params["film"]:  # without film the program never reads them
        out |= {
            "scale": {},
            "bias": {},
            "work": _declare(_work_rows(channels), int(channels >= LANES)),
        }
    return out
