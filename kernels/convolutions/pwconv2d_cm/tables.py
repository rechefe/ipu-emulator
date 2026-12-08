"""pwconv2d_cm's XMEM tables (``[kernel] tables``), per case: the hook replays
the program's reads in its order (pwconv2d_cm.asm) and declares each table
with the smallest consistent ``jump_back``.

  m     the prime (row 0), then per output channel rows 1 .. nb (each row's
        last word loads the next row's mask; row nb is row 0's copy).
  wb    per output channel its two rows, then the final pair's first row
        (the zero row, loaded by the word that halts).
  x     per output row (o, b): b, b + nb, .. b + (cin - 1) nb.
  y, r  one row per output row, o-major.
"""

LANES = 128


def walks(p):
    """The m, wb, x and y rows the program touches, in its order."""
    cin, cout, h, w, pad = (int(p[n]) for n in ("cin", "cout", "h", "w", "pad"))
    nb = -(-((h + 2 * pad) * (w + pad) + pad) // LANES)
    m, wb, x, y = [0], [], [], []
    for o in range(cout):
        wb += [2 * o, 2 * o + 1]
        for b in range(nb):
            x += [c * nb + b for c in range(cin)]
            m.append(b + 1)
            y.append(o * nb + b)
    wb.append(2 * cout)
    return m, wb, x, y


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
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": 0}
        jump_back = reach


def tables(plan):
    m, wb, x, y = walks(plan.params)
    out = {"m": smallest(m), "wb": smallest(wb), "x": smallest(x), "y": smallest(y)}
    if plan.params["res"]:
        out["r"] = smallest(y)
    return out
