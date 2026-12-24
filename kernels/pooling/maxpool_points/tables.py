"""maxpool_points' XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: per frame the program walks every channel's tiles
of that frame (S, M.., L, maxpool_points.asm), then starts again at the next
frame's column, and with ftiles <= 2 it re-reads tile 0; the hook replays
those rows and declares the smallest split ``ipu_harness.table_trace``
accepts. y is written in order, one row per (frame, channel block).
"""

LANES = 128


def x_rows(channels, frames, points):
    ftiles = -(-points // LANES)
    tiles = frames * ftiles
    s_inc = min(1, max(0, ftiles - 2))
    m_inc = min(1, ftiles - 1)
    mcount = max(1, ftiles - 2)
    jump = tiles - ftiles + 1
    rows = []
    for f in range(frames):
        p = f * ftiles
        rows.append(p)
        for _ in range(channels):
            p += s_inc
            rows.append(p)
            for _ in range(mcount):
                p += m_inc
                rows.append(p)
            p += jump
            rows.append(p)
    return rows, channels * tiles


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


def smallest(rows, overhead_rows):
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
    rows, own = x_rows(p["channels"], p["frames"], p["points"])
    return {"x": smallest(rows, max(0, max(rows) - own + 1)), "y": {}}
