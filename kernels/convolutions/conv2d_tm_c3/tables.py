"""conv2d_tm_c3's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the weight schedule's first row depends on the
union tap count. The hook replays the program's reads in its order
(conv2d_tm_c3.asm) and declares the smallest ``jump_back`` whose split is
consistent (as ``ipu_harness.table_trace`` splits):

  wb  rows 254, 255 (the prologue), then per pair o + k for the odd words
      k = 1 .. nl - 2 and rows 254, 255: one repetition a pair.
  x   row 0 (the prologue), then per pair 2P + 1 and 2P + 2 (the next
      pair's first row; the last pair's is the zero row 2N).
  y   one row a pair.
"""

RA = 256


def geometry(p):
    """The derived values the program walks by (kernel.toml [derived])."""
    h_out = (p["h_in"] + 2 * p["ph"] - p["kh"]) // p["sh"] + 1
    w_out = (p["w_in"] + 2 * p["pw"] - p["kw"]) // p["sw"] + 1
    raw = p["kh"] * p["cin"] * (p["kw"] + p["sw"])
    return h_out * ((w_out + 1) // 2), raw + 1 - raw % 2


def walks(p):
    """The x, wb and y rows the program touches, in its order."""
    pairs, nl = geometry(p)
    o = RA - 1 - nl
    per_pair = [o + k for k in range(1, nl - 1, 2)] + [RA - 2, RA - 1]
    w = [RA - 2, RA - 1] + per_pair * pairs
    x = [0]
    for pair in range(pairs):
        x += [2 * pair + 1, 2 * pair + 2]
    return x, w, list(range(pairs))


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
    x, w, y = walks(plan.params)
    return {"x": smallest(x), "wb": smallest(w), "y": smallest(y)}
