"""conv1x1_tm_c64's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the x rows the pair walk prefetches past the last
pair (and the junk rows its last tile loads) depend on the stride and the
row jumps. So the hook replays the program's reads in its order
(conv1x1_tm_c64.asm) and declares the smallest consistent ``jump_back``.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(p):
    """The x, wb and y rows the program touches, in its order."""
    ct, r = _tiles(p["cin"]), max(p["cout"], 3)
    sh, sw, w_in = p["sh"], p["sw"], p["w_in"]
    h_out = (p["h_in"] - 1) // sh + 1
    w_out = (w_in - 1) // sw + 1
    w2 = (w_out + 1) // 2
    npairs = h_out * w2
    pstep = 2 * sw * ct
    ja = pstep - ct - 1
    radj = sh * w_in * ct - w2 * pstep
    x, w, y = [], [ct * r + 1, 0], []
    pa, re, q = -ja, w2 - 1, -1
    while True:
        pb = pa + ja  # S1
        pa += ja + 1
        x.append(pb)
        if q == re:  # r1
            pb += radj
            pa += radj
            re += w2
            x.append(pb)
            if q >= npairs - 1:
                break
        pb += sw * ct  # S2
        q += 1
        x.append(pb)
        w.append(1)  # S3
        for t in range(ct):
            for o in range(1 if t == 0 else 0, r - 1):  # A(o), B(o)
                x.append(pa)
                w.append(t * r + o + 1)
            x.append(pa + sw * ct)  # A(r - 1)
            pa += 1
            w.append(t * r + r)  # B(r - 1)
            y.append(q)
    return x, w, y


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


def smallest(rows, overhead_rows=0):
    """The smallest jump_back whose split reaches back no further than it."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": overhead_rows,
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    p = plan.params
    x, w, y = walks(p)
    x_rows = p["h_in"] * p["w_in"] * _tiles(p["cin"])
    return {
        "x": smallest(x, max(0, max(x) - x_rows + 1)),
        "wb": smallest(w),
        "y": smallest(y),
    }
