"""spatial_softmax_tm's XMEM tables (``[kernel] tables``), per case.

The hook replays the rows the program touches, in its order
(spatial_softmax_tm.asm), and splits them as ``ipu_harness.tables`` does: a
repetition starts at a backward jump larger than ``jump_back``, the smallest
value covering every repetition's reach below its highest row.

  x    per tile j (t = tiles): the max walk j + k t (k < N), j again, then
       the exp walk j + k t (1 <= k < N).
  pos  rows 0, 1, then row 0 at each tile's end.
  y    rows j, t + j per tile.   buf: live all run.
"""


def _split(rows, jump_back):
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
    n = plan.params["H"] * plan.params["W"]
    t = -(-plan.params["channels"] // 128)
    x, y = [], []
    for j in range(t):
        x += [j + k * t for k in range(n)] + [j] + [j + k * t for k in range(1, n)]
        y += [j, t + j]
    return {
        "x": _declare(x),
        "pos": _declare([0, 1] + [0] * t),
        "y": _declare(y),
        "buf": {"whole_run": True},
    }
