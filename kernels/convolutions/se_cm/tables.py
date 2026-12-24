"""se_cm's XMEM tables (``[kernel] tables``), per case: the hook replays the
program's accesses in its order (se_cm.asm) and declares each table with the
smallest consistent ``jump_back``.

  pool  x: the row stream 0 .. C nb (the last a prefetch: one overhead row);
        inv: row 0; p: one row a tile.
  fold  z, e, ws, wb, wbs as the fold path touches them; C > 255 adds the
        sigmoid rows, per chunk the window rows and the multiplier pair, and
        the chunk's weight rows (stride 2 CH; the last prefetch runs up to
        2 CH - 2 rows past wb).
"""

LANES = 128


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


def smallest(rows, size):
    """The smallest jump_back whose split reaches back no further than it."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            over = max(0, max(rows) + 1 - size)
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": over,
                "walk": rows,
            }
        jump_back = reach


def fold_walks(c, cout):
    """z, e, ws, wb, wbs rows of the fold path, in order."""
    ch, ct = -(-c // 255), -(-c // LANES)
    z, e, ws = [0], [0], [0, 0, 0, 0]
    pairs = 2 * ch * cout + 1
    if c <= LANES:
        e.append(2)
    else:
        z.append(1)
    if c <= 255:
        if c > LANES:
            e.append(1)
            ws += [1, 1, 1, 1]
        rows = list(range(pairs))
        return {"z": z, "e": e, "ws": ws, "wb": rows, "wbs": rows}
    z += list(range(ct + 1))
    ws += list(range(2, ct + 2))
    e.append(3)
    wb, wbs = [], []
    ma, mb = 2 * ch + 2, 2 * ch + 3
    for k in range(ch):
        ws += [2 * k + 1, 2 * k + 2, 2 * k + 3]
        e.append(4)
        ws += [ma, ma, mb, mb]
        wb.append(2 * k)
        for o in range(cout):
            wb += [2 * ch * o + 2 * k + 1, 2 * ch * (o + 1) + 2 * k]
            wbs += [2 * ch * o + 2 * k, 2 * ch * o + 2 * k + 1]
    return {"z": z, "e": e, "ws": ws, "wb": wb, "wbs": wbs}


def tables(plan):
    p = plan.params
    c = int(p["channels"])
    if p["fold"]:
        ch = -(-c // 255)
        sizes = {
            "z": -(-c // LANES),
            "e": 5,
            "ws": 2 * ch + 4,
            "wb": 2 * ch * int(p["cout"]) + 1,
            "wbs": 2 * ch * int(p["cout"]) + 1,
        }
        return {n: smallest(r, sizes[n]) for n, r in fold_walks(c, int(p["cout"])).items()}
    one = {"repetitions": 1, "jump_back": 0, "overhead_rows": 0}
    return {"x": dict(one, overhead_rows=1), "inv": dict(one), "p": dict(one)}
