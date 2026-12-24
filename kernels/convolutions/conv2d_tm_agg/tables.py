"""conv2d_tm_agg's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the rows a pixel reads depend on its clipped
window. The hook replays the program's reads in its order
(conv2d_tm_agg.asm, conv2d_tm's walk with ct r weight rows a tap) and
declares each table with the smallest consistent ``jump_back``:

  wb  row 0 (the bias), then per pixel the prime of its first weight row, one
      row per MAC (the last a prefetch past the window) and, for a
      horizontally clipped pixel, the row after each skip.
  x   per pixel and kernel row in range, the segment's x rows and one
      speculative row past them.
  r   (residual) and y: one row per stored row (y_p64: per pair, at its first
      pixel / at its store).
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(p):
    """The x, wb, r and y rows the program touches, in its order."""
    cin, cout, h_in, w_in = p["cin"], p["cout"], p["h_in"], p["w_in"]
    kh, kw, sh, sw, ph, pw = p["kh"], p["kw"], p["sh"], p["sw"], p["ph"], p["pw"]
    ct, y_p64 = _tiles(cin), p["y_p64"]
    tap = ct * cout
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    w2 = (w_out + 1) // 2
    x, w, r, y = [], [0], [], []
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        for wo in range(w_out):
            wlo = wo * sw - pw
            kwmin, kwend = max(0, -wlo), min(kw, w_in - wlo)
            nkw = kwend - kwmin
            row = ho * w2 + wo // 2 if y_p64 else ho * w_out + wo
            if not y_p64 or wo % 2 == 0:
                r.append(row)
            wp = 1 + (khmin * kw + kwmin) * tap
            w.append(wp)
            for s in range(khend - khmin):
                first = ((hlo + khmin + s) * w_in + wlo + kwmin) * ct
                x.extend(range(first, first + nkw * ct + 1))
                w.extend(range(wp + 1, wp + nkw * tap + 1))
                wp += nkw * tap
                if s < khend - khmin - 1 and nkw < kw:
                    wp += (kw - nkw) * tap
                    w.append(wp)
            if not y_p64 or wo % 2 == 1 or wo == w_out - 1:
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
    w_rows = 1 + p["kh"] * p["kw"] * _tiles(p["cin"]) * p["cout"]
    out = {
        "x": smallest(x, max(0, max(x) - x_rows + 1)),
        "wb": smallest(w, max(0, max(w) - w_rows + 1)),
        "y": smallest(y),
    }
    if p["residual"]:
        out["r"] = smallest(r)
    return out
