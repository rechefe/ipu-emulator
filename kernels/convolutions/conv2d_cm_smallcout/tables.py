"""conv2d_cm_smallcout's XMEM tables (``[kernel] tables``), per case: the
hook replays the program's reads in its order (conv2d_cm_smallcout.asm) and
declares each table with the smallest consistent ``jump_back``.

  wb    per output row (o, b): the unit (o, 0, 0) row, then each unit's
        prefetch of the next row (the last one past the channel's rows).
  x     per output row and kernel row dh: channel 0's two window rows, then
        each unit's prefetch of the next channel's two (the last from the
        zero block).
  y, y_in  one row per output row, o-major.
"""

LANES = 128


def walks(p):
    """The x, wb and y rows the program touches, in its order."""
    cin, cout, h, w, k = (int(p[n]) for n in ("cin", "cout", "h", "w", "k"))
    pitch = w + (k - 1) // 2 + int(p["extra"])
    nb = -(-h * pitch // LANES)
    ps = nb + (k - 1) * pitch // LANES + 1
    x, wb, y = [], [], []
    for o in range(cout):
        for b in range(nb):
            wb.append(o * k * cin)
            for dh in range(k):
                xdh = b + dh * pitch // LANES
                x += [xdh, xdh + 1]
                for c in range(cin):
                    x += [xdh + (c + 1) * ps, xdh + (c + 1) * ps + 1]
                    wb.append(o * k * cin + dh * cin + c + 1)
            y.append(o * nb + b)
    return x, wb, y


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
    x, wb, y = walks(plan.params)
    out = {"x": smallest(x), "wb": smallest(wb), "y": smallest(y)}
    if plan.params["acc"]:
        out["y_in"] = smallest(y)
    return out
