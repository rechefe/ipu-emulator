"""maxpool2d_tm_ct's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: each channel tile walks the output row's image rows
again, so x is walked back and forth. The hook replays the program's x loads
in its order (maxpool2d_tm_ct.asm) and declares the smallest ``jump_back``
whose split is consistent (as ``ipu_harness.table_trace`` splits). y is
written a tile at a time: pixel ow's tile t is row (oh w_out + ow) ct + t.
"""


def geometry(p):
    """(k, ct, h_out, w_out), as kernel.toml [derived]."""
    k, h, w = int(p.get("k", 3)), p["h_in"], p["w_in"]
    ct = -(-p["channels"] // 128)
    if k == 3:
        return k, ct, (h - 1) // 2 + 1, (w - 1) // 2 + 1
    return k, ct, h // 2, w // 2


def x_walk(p):
    """The x rows the program loads, in its order (prefetches included)."""
    k, ct, h_out, w_out = geometry(p)
    h, w = p["h_in"], p["w_in"]
    pitch = w * ct
    rows = []
    for oh in range(h_out):
        if k == 3:
            rs = [max(2 * oh - 1, 0), 2 * oh, min(2 * oh + 1, h - 1)]
        else:
            rs = [2 * oh, 2 * oh + 1]
        for t in range(ct):
            rows.append(rs[0] * pitch + t)  # the tile's first tap
            for ow in range(w_out):
                if k == 3:
                    cols = [max(2 * ow - 1, 0), 2 * ow, min(2 * ow + 1, w - 1)]
                else:
                    cols = [2 * ow, 2 * ow + 1]
                taps = [r * pitch + col * ct + t for r in rs for col in cols]
                nxt = rs[0] * pitch + (min(2 * ow + 1, w - 1) if k == 3 else 2 * ow + 2) * ct + t
                rows += taps[1:] + [nxt]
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


def smallest(rows):
    """The smallest jump_back whose split reaches back no further than it."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": 0, "walk": rows}
        jump_back = reach


def tables(plan):
    p = plan.params
    _, ct, h_out, w_out = geometry(p)
    y = [
        (oh * w_out + ow) * ct + t for oh in range(h_out) for t in range(ct) for ow in range(w_out)
    ]
    return {"x": smallest(x_walk(p)), "y": smallest(y), "lanes": smallest([0])}
