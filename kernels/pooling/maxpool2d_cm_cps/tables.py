"""maxpool2d_cm_cps's XMEM tables (``[kernel] tables``), per case: the hook
replays the program's reads in its order (maxpool2d_cm_cps.asm) and declares
each table with the smallest consistent ``jump_back``.

  x  per iteration (c, b), R = 8 (c nbx + b): rows R - 5, R + 4, R + 3,
     R + 5, R - 7, R + 1, R + 6, R + 7, R + 8, R - 6, R + 2, R, R + 15 (the
     first iteration's b - 1 rows are its b rows; the prologue reads 0, 0,
     7, 7); the last iteration's b + 1 rows reach 8 rows past x.
  m  row 0, then b + 1 an iteration; row 0 after each channel.
  y  phase 0's and phase 1's row b an iteration; the all-ring row nb - 1
     of both at a channel's end when nb = nbx + 1.
"""

LANES = 128
BODY = (-5, 4, 3, 5, -7, 1, 6, 7, 8, -6, 2, 0, 15)
PEEL = (3, 4, 3, 5, 1, 1, 6, 7, 8, 2, 2, 0, 15)


def walks(p):
    """The x, m and y rows the program touches, in its order."""
    c, h, w = (int(p[n]) for n in ("c", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nbx = -(-(h + 1) * (w + 1) // LANES)
    x, m, y = [0, 0, 7, 7], [0], []
    for ch in range(c):
        for b in range(nbx):
            r = 8 * (ch * nbx + b)
            x += [r + d for d in (PEEL if ch == b == 0 else BODY)]
            y += [ch * nb + b, (c + ch) * nb + b]
            m.append(b + 1)
        if nb > nbx:
            y += [ch * nb + nb - 1, (c + ch) * nb + nb - 1]
        m.append(0)
    return x, m, y, 8 * c * nbx, nb + 1, 2 * c * nb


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
    x, m, y, x_rows, m_rows, y_rows = walks(plan.params)
    return {"x": smallest(x, x_rows), "m": smallest(m, m_rows), "y": smallest(y, y_rows)}
