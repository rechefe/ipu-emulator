"""channel_scale_rows' XMEM tables (``[kernel] tables``): x is walked
tile-outer (rows t * T + j, t inner), the last tile prefetching row T; G reads
s rows 0 .. T (one past) and writes g; the hook replays the rows in program
order and splits them as ``ipu_harness.tables`` does."""


def _split(rows, jump_back):
    reps, reach = 1, 0
    previous = high = rows[0]
    for row in rows:
        if previous - row > jump_back:
            reps, high = reps + 1, row
        previous = row
        high = max(high, row)
        reach = max(reach, high - row)
    return reps, reach


def declare(rows, region_rows):
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            past = max(0, max(rows) + 1 - region_rows)
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": past,
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    rows, tiles = plan.params["rows"], -(-plan.params["features"] // 128)
    order = [t * tiles + j for j in range(tiles) for t in range(rows)]
    return {
        "x": declare([0, *order[1:], tiles], rows * tiles),
        "s": declare(list(range(tiles + 1)), tiles),
        "g": declare(list(range(tiles)) * 2, tiles),
        "out": declare(order, rows * tiles),
    }
