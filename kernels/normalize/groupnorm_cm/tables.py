"""groupnorm_cm's XMEM tables (``[kernel] tables``), per case: the hook replays
the program's accesses in its order (groupnorm_cm.asm) and declares each
table with the smallest consistent ``jump_back``.

  x      the stats stream (rows 0 .. C nb, the last a prefetch past the
         region), then the apply pass (rows 0 .. C nb - 1).
  k      1 / N and eps (rows nb + 1, nb + 2), then the apply masks: row 0,
         then per channel rows 1 .. nb.
  ws     the final rows 0, 1, 2; per tile 3, 4, the a / bb pair; then the
         apply pass's a / bb pairs.
  gamma, beta  one row a tile; y one row a row.
"""

LANES = 128


def walks(p):
    """The rows each table sees, in order."""
    c, g, h, w, pad = (int(p[n]) for n in ("channels", "groups", "h", "w", "pad"))
    nb = -(-((h + 2 * pad) * (w + pad) + pad) // LANES)
    tiles = -(-c // LANES)
    rows = c * nb
    x = list(range(rows + 1)) + list(range(rows))
    k = [nb + 1, nb + 2, 0] + [b + 1 for _ in range(c) for b in range(nb)]
    ws = [0, 0, 1, 1, 1, 2, 2]
    for t in range(tiles):
        a = 7 + 2 * t
        ws += [3, 4, 3, a, a, 4, a + 1]
    for t in range(tiles):
        ws += [7 + 2 * t, 8 + 2 * t]
    return {
        "x": x,
        "k": k,
        "ws": ws,
        "gamma": list(range(tiles)),
        "beta": list(range(tiles)),
        "y": list(range(rows)),
    }, rows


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
    walk, rows = walks(plan.params)
    out = {name: smallest(r) for name, r in walk.items()}
    out["x"]["overhead_rows"] = 1
    return out
