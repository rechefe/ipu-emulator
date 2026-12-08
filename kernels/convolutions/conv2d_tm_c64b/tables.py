"""conv2d_tm_c64b's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the edge paths change which rows a block reads.
The hook replays the program's accesses in its order (conv2d_tm_c64b.asm)
and declares, per table, the smallest ``jump_back`` whose split is
consistent (as ``ipu_harness.table_trace`` splits):

  wb     the bias and row 1, then per block its segments' MAC rows (a
         clipped pixel's 64 skipped, a skipped H row's 256), the bias again
         per block with a residual.
  x      per block its 14 x rows, less the clipped pixels' and H rows'.
  r, y   rows X(r, p) and X(r + 1, p) per block.
  vs     per block: write 0, read 0, write 1, read 1.
  lanes  the R_MASK image, once.
"""

HALF = 64


def blocks(p):
    """(xr, top, bottom, left, right) per block, in the program's order."""
    h, w2 = p["h_in"], p["w_in"] // 2
    for r in range(0, h, 2):
        for q in range(w2):
            yield r * w2 + q, r == 0, r == h - 2, q == 0, q == w2 - 1


def _segment(first, n, clipped):
    """A segment's weight rows: its first (prefetched) row is already loaded;
    a clipped first pixel re-primes 64 rows on and walks the rest."""
    if clipped:
        return list(range(first + HALF, first + n + 1))
    return list(range(first + 1, first + n + 1))


def walks(p):
    """The x, wb, r, y, vs rows the program touches, in its order."""
    w2, res = p["w_in"] // 2, p["residual"]
    x, w, r, y, vs = [], [0, 1], [], [], []
    for xr, top, bottom, left, right in blocks(p):
        x += [xr] + ([] if left else [xr - 1])
        w += _segment(1, 192, left)
        x += [xr + w2] + ([] if left else [xr + w2 - 1])
        w += _segment(193, 192, left)
        x += [xr] + ([] if right else [xr + 1])
        w += _segment(385, 192, right)
        x += [xr + w2] + ([] if right else [xr + w2 + 1])
        w += _segment(577, 192, right)
        vs += [0, 0, 1, 1]
        r.append(xr)
        if top:
            w.append(1025)
        else:
            x += [xr - w2 + 1, xr - w2] + ([] if left else [xr - w2 - 1])
            w += [833] if right else list(range(770, 834))
            w += _segment(833, 192, left)
        y.append(xr)
        r.append(xr + w2)
        if bottom:
            w.append(1)
        else:
            x += [xr + 2 * w2 + 1, xr + 2 * w2] + ([] if left else [xr + 2 * w2 - 1])
            w += [1089] if right else list(range(1026, 1090))
            w += _segment(1089, 192, left)
        y.append(xr + w2)
        if res:
            w.append(0)
    return x, w, r, y, vs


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
    p = plan.params
    x, w, r, y, vs = walks(p)
    out = {"x": smallest(x), "wb": smallest(w), "y": smallest(y), "vs": smallest(vs)}
    out["lanes"] = smallest([0])
    if p["residual"]:
        out["r"] = smallest(r)
    return out
