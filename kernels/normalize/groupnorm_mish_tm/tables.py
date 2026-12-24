"""groupnorm_mish_tm's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: x is walked tile-major over a time-major layout
(row t * tiles + j), and scale / bias are read only with ``film`` (a bool,
which the shape grammar cannot read). The hook replays the rows the program
touches, in its order (groupnorm_mish_tm.asm), and splits them as
``ipu_harness.tables`` does: a repetition starts at a backward jump larger
than ``jump_back``, and ``jump_back`` is the smallest value covering every
repetition's reach below its highest row.

  x      P1: row 0, then per tile j: j + tiles * (1 .. T - 1), j, j + tiles *
         (1 .. T - 1), j + 1 (T = 1: rows 0 .. tiles - 1). E: row 0, then
         per tile j + tiles * (1 .. T - 1) and j + 1, each row prefetching
         the next (the last tile's j + 1 = x[1, 0]); T = 1: 0 .. tiles - 1.
  y      E: every row in tile-major order, after (film) row 0 (the
         pipeline's first, discarded store, rewritten later); T = 1 with
         film reads each row back after storing it.
  gamma  W2 and W3 read rows 0 .. tiles each (the last tile change loads
         one row past): 2 repetitions.
  beta   W3: rows 0 .. tiles, once.  scale, bias (film only): forward, one row per tile.
  masks  W1, W2, W3 each read rows 0 .. segments.  aux: live all run.

P64 (``w64 = W > 0``): T is the H * w2 stored rows, tiles = 1; an odd W adds
the pad correction after P1, rows w2 - 1 + k * w2 (k < H) twice, and one
``LD.MASK`` of masks row 0.
"""

import importlib.util
from pathlib import Path

LANES = 128


def _masks():
    spec = importlib.util.spec_from_file_location(
        "_gnm_tm_masks", Path(__file__).with_name("masks.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _x_rows(tiles, steps, pad=()):
    if steps == 1:
        rows = list(range(tiles))
    else:
        rows = [0]
        for j in range(tiles):
            walk = [j + tiles * t for t in range(1, steps)]
            rows += walk + [j] + walk + [j + 1]
        rows += [*pad, *pad, 0]
        for j in range(tiles):  # E: each row prefetches the next, the last x[0, j + 1]
            rows += [j + tiles * t for t in range(1, steps)] + [j + 1]
        return rows
    return rows + list(range(tiles))


def _y_rows(tiles, steps):
    return [0] + [t * tiles + j for j in range(tiles) for t in range(steps)]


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


def _declare(rows):
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            out = {"repetitions": reps, "walk": rows}
            if jump_back:
                out["jump_back"] = jump_back
            return out
        jump_back += 1


def tables(plan):
    channels, steps, groups = (plan.params[k] for k in ("channels", "T", "groups"))
    tiles = -(-channels // LANES)
    segments = len(_masks().segments(channels, groups))
    w = plan.params.get("w64", 0)
    pad = ()
    if w:  # P64: H * w2 rows, the pad rows' correction when W is odd
        w2 = (w + 1) // 2
        steps = steps // w * w2
        pad = tuple(range(w2 - 1, steps, w2)) if w % 2 else ()
    masks = list(range(segments + 1)) * 3
    out = {
        "x": _declare(_x_rows(tiles, steps, pad)),
        "y": _declare(_y_rows(tiles, steps)),
        "gamma": _declare(list(range(tiles + 1)) * 2) | {"overhead_rows": 1},
        "beta": {"overhead_rows": 1},
        "aux": {"whole_run": True},
        "masks": _declare([0] * bool(pad) + masks),
    }
    if plan.params["film"]:  # without film the program never reads them
        out |= {"scale": {}, "bias": {}}
    return out
