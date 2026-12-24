"""global_avgpool_tm's XMEM tables (``[kernel] tables``): x is walked
tile-outer (rows p * T + j, p inner), each tile's last word loading x[0, j +
1], the last tile's row T (past x when pixels = 1; one tile: its last row again); the hook replays the rows
in program order and splits them as ``ipu_harness.tables`` does."""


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
    pixels, tiles = plan.params["pixels"], -(-plan.params["channels"] // 128)
    walk = [0]
    for j in range(tiles):
        walk += [j + p * tiles for p in range(1, pixels)]
        walk.append(pixels - 1 if tiles == 1 and pixels > 1 else j + 1)
    return {
        "x": declare(walk, pixels * tiles),
        "y": declare(list(range(tiles)), tiles),
        "inv": declare([0], 1),
    }
