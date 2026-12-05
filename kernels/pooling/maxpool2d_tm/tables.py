"""maxpool2d_tm's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: a group reads three image rows, each over its
clamped columns, so x is walked back and forth. The hook replays the
program's x loads in its order (maxpool2d_tm.asm) and declares the smallest
``jump_back`` whose split is consistent (as ``ipu_harness.table_trace``
splits). y is written in order; lanes is one row.
"""

HALF = 64


def geometry(p):
    """The derived values the program walks by (kernel.toml [derived])."""
    g = 2 if p["channels"] <= HALF else 1
    h_out, w_out = (p["h_in"] - 1) // 2 + 1, (p["w_in"] - 1) // 2 + 1
    return g, h_out, w_out, -(-w_out // g)


def x_walk(p):
    """The x rows the program loads, in its order."""
    h, w = p["h_in"], p["w_in"]
    g, h_out, _, groups = geometry(p)
    rows = [0]  # the prologue's load of group 0's first tap
    for oh in range(h_out):
        ra, rb, rc = max(2 * oh - 1, 0) * w, 2 * oh * w, min(2 * oh + 1, h - 1) * w
        if oh:
            rows.append(ra)  # the row step's load of group 0's first tap
        for c in range(groups):
            if g == 2:
                a, b = max(4 * c - 1, 0), 4 * c
                m, d, e = (min(4 * c + k, w - 1) for k in (1, 2, 3))
                for r, nxt in ((ra, rb + a), (rb, rc + a), (rc, ra + e)):
                    rows += [r + b, r + m, r + d, r + e, nxt]
            else:
                a, b, m = max(2 * c - 1, 0), 2 * c, min(2 * c + 1, w - 1)
                for r, nxt in ((ra, rb + a), (rb, rc + a), (rc, ra + m)):
                    rows += [r + b, r + m, nxt]
    return rows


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
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": overhead_rows}
        jump_back = reach


def tables(plan):
    p = plan.params
    g, h_out, w_out, groups = geometry(p)
    return {
        "x": smallest(x_walk(p)),
        "y": smallest(list(range(h_out * (groups if g == 2 else w_out)))),
        "lanes": smallest([0]),
    }
