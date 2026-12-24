"""dwconv2d_cm's XMEM tables (``[kernel] tables``), per case: the hook replays
the program's reads in its order (dwconv2d_cm.asm) and declares each table
with the smallest consistent ``jump_back``.

  x     the prime (rows 0 .. hi - 1), then one row a block of the stream R =
        c nb + b: R + hi, so the last hi blocks read hi rows past the region
        (overhead_rows; only masked lanes use them).
  wb    one row a channel, then the zero row (the word that halts).
  m     the prime (row 0), then per channel rows 1 .. nb (row nb = row 0).
  y     one row a block.
"""

LANES = 128


def walks(p):
    """The x, wb, m and y rows the program touches, in its order."""
    c, h, w, pad, k = (int(p[n]) for n in ("channels", "h", "w", "pad", "k"))
    nb = -(-((h + 2 * pad) * (w + pad) + pad) // LANES)
    kp = (k - 1) // 2
    hi = (127 + kp * (w + pad) + kp) // LANES
    x = list(range(hi)) + [r + hi for r in range(c * nb)]
    m = [0] + [b + 1 for _ in range(c) for b in range(nb)]
    return x, list(range(c + 1)), m, list(range(c * nb)), c * nb, hi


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
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": 0, "walk": rows}
        jump_back = reach


def tables(plan):
    x, wb, m, y, rows, hi = walks(plan.params)
    out = {"x": smallest(x), "wb": smallest(wb), "m": smallest(m), "y": smallest(y)}
    out["x"]["overhead_rows"] = max(0, x[-1] + 1 - rows)
    return out
