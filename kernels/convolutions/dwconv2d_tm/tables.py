"""dwconv2d_tm's XMEM tables (``[kernel] tables``), per case: the program's
reads replayed in its order (dwconv2d_tm.asm), each table declared with the
smallest consistent ``jump_back`` (as ``ipu_harness.table_trace`` splits).

  wb  row 0 (the first bias), then per output row (pass ct, pixel p) the
      prime of its first tap's weight row, one row per tap (the last a
      prefetch one past the window) and, for a horizontally clipped pixel,
      the row after each skip; each later pass starts with its bias row.
  x   per output row and kernel row in range, the taps' x rows (CT apart) and
      one speculative row past them.
  y   one row per output row, in pass order.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(p):
    """The x, wb and y rows the program touches, in its order."""
    c, h_in, w_in = p["channels"], p["h_in"], p["w_in"]
    kh, kw, sh, sw, ph, pw = p["kh"], p["kw"], p["sh"], p["sw"], p["ph"], p["pw"]
    ct = _tiles(c)
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    block = kh * kw + 1
    x, w, y = [], [0], []
    for t in range(ct):
        if t:
            w.append(t * block)
        for ho in range(h_out):
            hlo = ho * sh - ph
            khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
            for wo in range(w_out):
                wlo = wo * sw - pw
                kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
                nkw = kwend - kwmin
                wp = t * block + 1 + khmin * kw + kwmin
                w.append(wp)
                for s in range(khend - khmin):
                    first = ((hlo + khmin + s) * w_in + wlo + kwmin) * ct + t
                    x.extend(range(first, first + (nkw + 1) * ct, ct))
                    w.extend(range(wp + 1, wp + nkw + 1))
                    wp += nkw
                    if s < khend - khmin - 1 and nkw < kw:
                        wp += kw - nkw
                        w.append(wp)
                y.append((ho * w_out + wo) * ct + t)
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
    ct = _tiles(p["channels"])
    x_rows = p["h_in"] * p["w_in"] * ct
    w_rows = ct * (p["kh"] * p["kw"] + 1)
    return {
        "x": smallest(x, max(0, max(x) - x_rows + 1)),
        "wb": smallest(w, max(0, max(w) - w_rows + 1)),
        "y": smallest(y),
    }
