"""conv2d_cm_s1's XMEM tables (``[kernel] tables``), per case: the hook replays
the program's reads in its order (conv2d_cm_s1.asm) and declares each table
with the smallest consistent ``jump_back``.

  x   per output row (o, b): (0, b + 1), (0, b), then a channel c's (c, b - 1)
      (row 0 at b = 0) and the next channel's (c + 1, b + 1), (c + 1, b): the
      last channel's reach nb + 1 rows past the region (overhead_rows; only
      masked lanes would use them).
  wb  per output row its R0, R1 rows, a chunk end's next R0 (the last one
      the next output channel's: 1 overhead row after the last), R1.
  m   row 0, then per output row b + 1 (row nb = row 0, before a wrap).
  y   a store per chunk end (the last one final).
"""

LANES = 128


def walks(p):
    """The x, wb, m and y rows the program touches, in its order."""
    cin, cout, h, w = (int(p[n]) for n in ("cin", "cout", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nch = -(-cin // 28)
    x, wb, m, y = [], [0], [0], []
    for o in range(cout):
        wp0 = 2 * nch * o
        for b in range(nb):
            x += [b + 1, b]
            for c in range(cin):
                x += [c * nb + max(b - 1, 0), (c + 1) * nb + b + 1, (c + 1) * nb + b]
            wb.append(wp0 + 1)
            for k in range(nch):
                wb.append(wp0 + 2 * k + 2)
                y.append(o * nb + b)
                if k < nch - 1:
                    wb.append(wp0 + 2 * k + 3)
            wb.append(wp0)
            m.append(b + 1)
        wb.append(wp0 + 2 * nch)
        m.append(0)
    if cout:
        wb.pop()
        m.pop()
    return x, wb, m, y, cin * nb, 2 * nch * cout, nb + 1, cout * nb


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


def smallest(rows, region):
    """The smallest jump_back whose split reaches back no further than it."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": max(0, max(rows) + 1 - region),
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    x, wb, m, y, x_rows, wb_rows, m_rows, y_rows = walks(plan.params)
    return {
        "x": smallest(x, x_rows),
        "wb": smallest(wb, wb_rows),
        "m": smallest(m, m_rows),
        "y": smallest(y, y_rows),
    }
