"""conv2d_tm_c64's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the rows a group reads depend on its clipped union
window. The hook replays the program's reads in its order
(conv2d_tm_c64.asm) and declares, per table, the smallest ``jump_back``
whose split is consistent (as ``ipu_harness.table_trace`` splits):

  wb  row 0 (the bias), then per group and kernel row in range the
      segment's prime and one row per MAC (the last a prefetch past it).
  x   per group the first x row, then per segment its later rows and one
      row w2 on from its first (the next segment's; speculative after the
      last).
  r   (residual) and y: one row per group.
"""

HALF = 64


def geometry(p):
    """The derived values the program walks by (kernel.toml [derived])."""
    g = 2 if p["cout"] <= HALF else 1
    h_out = (p["h_in"] + 2 * p["ph"] - p["kh"]) // p["sh"] + 1
    w_out = (p["w_in"] + 2 * p["pw"] - p["kw"]) // p["sw"] + 1
    return {
        "g": g,
        "h_out": h_out,
        "w_out": w_out,
        "groups": -(-w_out // g),
        "w2": (p["w_in"] + 1) // 2,
        "kwu": p["kw"] + (g - 1) * p["sw"],
    }


def group_windows(p):
    """Per group (output row ho, group gi): (ho, gi, khmin, khend, wlo, fs, fe):
    the in-range kernel rows and the union window's in-range pixel columns."""
    d = geometry(p)
    for ho in range(d["h_out"]):
        hlo = ho * p["sh"] - p["ph"]
        khmin, khend = max(0, -hlo), min(p["kh"], p["h_in"] - hlo)
        for gi in range(d["groups"]):
            wlo = gi * d["g"] * p["sw"] - p["pw"]
            fs, fe = max(wlo, 0), min(wlo + d["kwu"], p["w_in"]) - 1
            yield ho, gi, hlo, khmin, khend, wlo, fs, fe


def walks(p):
    """The x, wb, r and y rows the program touches, in its order."""
    d = geometry(p)
    w2, kwu = d["w2"], d["kwu"]
    x, w, r, y = [], [0], [], []
    row = 0
    for _, _, hlo, khmin, khend, wlo, fs, fe in group_windows(p):
        r.append(row)
        ncols = fe - fs + 1
        fr, lr = fs // 2, fe // 2
        wp = 1 + (khmin * kwu + fs - wlo) * HALF
        x.append((hlo + khmin) * w2 + fr)
        for dh in range(khmin, khend):
            base = (hlo + dh) * w2
            w.extend(range(wp, wp + HALF * ncols + 1))
            wp += kwu * HALF
            x.extend(range(base + fr + 1, base + lr + 1))
            x.append(base + w2 + fr)
        y.append(row)
        row += 1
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
    d = geometry(p)
    x, w, r, y = walks(p)
    c_in = p["cin"]
    x_rows = p["h_in"] * (d["w2"] if c_in <= HALF else p["w_in"])
    w_rows = 1 + p["kh"] * d["kwu"] * HALF
    out = {
        "x": smallest(x, max(0, max(x) - x_rows + 1)),
        "wb": smallest(w, max(0, max(w) - w_rows + 1)),
        "y": smallest(y),
    }
    if p["residual"]:
        out["r"] = smallest(r)
    return out
