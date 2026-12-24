"""conv2d_tm_c64b's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the edge paths change which rows a block reads.
The hook replays the program's accesses in its order (conv2d_tm_c64b.asm)
and declares, per table, the smallest ``jump_back`` whose split is
consistent (as ``ipu_harness.table_trace`` splits):

  wb     the bias and row 1, then per block its segments' MAC rows (a
         clipped pixel's 64 skipped, a skipped H row's 256), the bias again
         per block with a residual.
  x      per block its 14 x rows, less the clipped pixels' and H rows'. A
         right-edge block's H2 seg b row is loaded and not used: with an odd
         h_in, below the last full block row it is X(h_in, 0), one overhead
         row.
  r, y   rows X(r, p) and X(r + 1, p) per block.
  vs     per block: write 0, read 0, write 1, read 1 (a half column block
         and the corner: VA only).
  The odd tails (half column, half row, corner) follow the full blocks.
  lanes  the R_MASK image, once.
"""

HALF = 64


def blocks(p):
    """(xr, top, bottom, left, right) per full block, in the program's order."""
    h, w = p["h_in"], p["w_in"]
    w2 = (w + 1) // 2
    for r in range(0, h - 1, 2):
        for q in range(w // 2):
            bottom = h % 2 == 0 and r == h - 2
            right = w % 2 == 0 and q == w // 2 - 1
            yield r * w2 + q, r == 0, bottom, q == 0, right


def half_column(p):
    """(xr, top, bottom) per half block (a | pad), (d | pad): odd w_in."""
    h, w = p["h_in"], p["w_in"]
    w2 = (w + 1) // 2
    if w % 2:
        for r in range(0, h - 1, 2):
            yield r * w2 + w2 - 1, r == 0, h % 2 == 0 and r == h - 2


def half_row(p):
    """(xr, left, right) per half block (a | b) of row h_in - 1: odd h_in."""
    h, w = p["h_in"], p["w_in"]
    w2 = (w + 1) // 2
    if h % 2:
        for q in range(w // 2):
            yield (h - 1) * w2 + q, q == 0, w % 2 == 0 and q == w // 2 - 1


def _segment(first, n, clipped):
    """A segment's weight rows: its first (prefetched) row is already loaded;
    a clipped first pixel re-primes 64 rows on and walks the rest."""
    if clipped:
        return list(range(first + HALF, first + n + 1))
    return list(range(first + 1, first + n + 1))


def _full_blocks(p, x, wb, r, y, vs):
    """The full blocks' accesses."""
    w2, res = (p["w_in"] + 1) // 2, p["residual"]
    for xr, top, bottom, left, right in blocks(p):
        x += [xr] + ([] if left else [xr - 1])
        wb += _segment(1, 192, left)
        x += [xr + w2] + ([] if left else [xr + w2 - 1])
        wb += _segment(193, 192, left)
        x += [xr] + ([] if right else [xr + 1])
        wb += _segment(385, 192, right)
        x += [xr + w2] + ([] if right else [xr + w2 + 1])
        wb += _segment(577, 192, right)
        vs += [0, 0, 1, 1]
        r.append(xr)
        if top:
            wb.append(1025)
        else:
            x += [xr - w2 + 1, xr - w2] + ([] if left else [xr - w2 - 1])
            wb += [833] if right else list(range(770, 834))
            wb += _segment(833, 192, left)
        y.append(xr)
        r.append(xr + w2)
        if bottom:
            wb.append(1)
        else:
            x += [xr + 2 * w2 + 1, xr + 2 * w2] + ([] if left else [xr + 2 * w2 - 1])
            wb += [1089] if right else list(range(1026, 1090))
            wb += _segment(1089, 192, left)
        y.append(xr + w2)
        if res:
            wb.append(0)


def _tails(p, x, wb, r, y, vs):
    """The odd tails' accesses: half column, half row, corner."""
    h, w, res = p["h_in"], p["w_in"], p["residual"]
    w2 = (w + 1) // 2
    for xr, top, bottom in half_column(p):
        x += [xr, xr - 1, xr + w2, xr + w2 - 1]
        wb += list(range(2, 130)) + list(range(193, 322)) + [0, 833]
        vs += [0, 0]
        r.append(xr)
        if not top:
            x += [xr - w2, xr - w2 - 1]
            wb += list(range(834, 962))
        y.append(xr)
        r.append(xr + w2)
        if not bottom:
            wb += list(range(1089, 1218))
            x += [xr + 2 * w2, xr + 2 * w2 - 1]
        y.append(xr + w2)
        wb += [0, 1] if res else [1]
    for xr, left, right in half_row(p):
        x += [xr] + ([] if left else [xr - 1])
        wb += _segment(1, 192, left)
        x += [xr] + ([] if right else [xr + 1])
        wb += [449] + list(range(450, 578)) if right else list(range(385, 578))
        vs += [0, 0, 1, 1]
        wb.append(769)
        r.append(xr)
        x += [xr - w2 + 1, xr - w2] + ([] if left else [xr - w2 - 1])
        wb += [833] if right else list(range(770, 834))
        wb += _segment(833, 192, left)
        y.append(xr)
        wb.append(1)
    if h % 2 and w % 2:
        xr = h * w2 - 1
        x += [xr, xr - 1]
        wb += list(range(2, 130))
        vs += [0, 0]
        wb += [833] + list(range(834, 962))
        r.append(xr)
        x += [xr - w2, xr - w2 - 1]
        y.append(xr)


def walks(p):
    """The x, wb, r, y, vs rows the program touches, in its order."""
    x, wb, r, y, vs = [], [0, 1], [], [], []
    _full_blocks(p, x, wb, r, y, vs)
    _tails(p, x, wb, r, y, vs)
    return x, wb, r, y, vs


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
    x, w, r, y, vs = walks(p)
    x_rows = p["h_in"] * ((p["w_in"] + 1) // 2)
    out = {
        "x": smallest(x, max(0, max(x) + 1 - x_rows)),
        "wb": smallest(w),
        "y": smallest(y),
        "vs": smallest(vs),
    }
    out["lanes"] = smallest([0])
    if p["residual"]:
        out["r"] = smallest(r)
    return out
