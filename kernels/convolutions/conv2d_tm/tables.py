"""conv2d_tm's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the rows an output row reads depend on its clipped
window, which the shape grammar cannot say. So the hook replays the
program's reads in its order (conv2d_tm.asm) and declares what the run must
show, each table with the smallest ``jump_back`` whose split is consistent
(as ``ipu_harness.table_trace`` splits):

  wb  row 0 (the first bias), then per output row (pass ot, pixel p) the
      prime of its first weight row, one row per MAC (the last a prefetch
      one past the window) and, for a horizontally clipped pixel, the row
      after each skip; each later pass starts with its bias row.
  x   per output row and kernel row in range, the segment's x rows and one
      speculative row past them (the x-row word loads before it branches).
  r   (residual) and y: one row per output row, in pass order (ot outer).
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(p):
    """The x, wb, r and y rows the program touches, in its order."""
    cin, cout, h_in, w_in = p["cin"], p["cout"], p["h_in"], p["w_in"]
    kh, kw, sh, sw, ph, pw = p["kh"], p["kw"], p["sh"], p["sw"], p["ph"], p["pw"]
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    block = kh * kw * cin + 1
    x, w, r, y = [], [0], [], []
    for ot in range(ct_out):
        if ot:
            w.append(ot * block)
        for ho in range(h_out):
            hlo = ho * sh - ph
            khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
            for wo in range(w_out):
                wlo = wo * sw - pw
                kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
                nkw = kwend - kwmin
                row = (ho * w_out + wo) * ct_out + ot
                r.append(row)
                wp = ot * block + 1 + (khmin * kw + kwmin) * cin
                w.append(wp)
                for s in range(khend - khmin):
                    first = ((hlo + khmin + s) * w_in + wlo + kwmin) * ct_in
                    x.extend(range(first, first + nkw * ct_in + 1))
                    w.extend(range(wp + 1, wp + nkw * cin + 1))
                    wp += nkw * cin
                    if s < khend - khmin - 1 and nkw < kw:
                        wp += (kw - nkw) * cin
                        w.append(wp)
                y.append(row)
    return x, w, r, y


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
    x, w, r, y = walks(p)
    x_rows = p["h_in"] * p["w_in"] * _tiles(p["cin"])
    w_rows = _tiles(p["cout"]) * (p["kh"] * p["kw"] * p["cin"] + 1)
    out = {
        "x": smallest(x, max(0, max(x) - x_rows + 1)),
        "wb": smallest(w, max(0, max(w) - w_rows + 1)),
        "y": smallest(y),
    }
    if p["residual"]:
        out["r"] = smallest(r)
    return out
