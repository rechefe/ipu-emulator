"""rmsnorm_heads_tm's XMEM tables (``[kernel] tables``): per group of n rows
x is walked twice (pass 1, pass 2, each prefetching one row past the
group), y once, work row 0 (inv') and row 1 (H) alternate; the hook replays
the rows in program order and splits them as ``ipu_harness.tables`` does."""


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
    p = plan.params
    rows = p["tokens"] * p["heads"] // 2
    first = rows - 64 * (-(-rows // 64) - 1)
    x, work, gb = [], [0], 0
    for n in [first] + [64] * ((rows - first) // 64):
        walk = list(range(gb, gb + n + 1))
        x += walk + walk
        work += [0] * (n + 1) + [1] * (2 * n)
        gb += n
    return {
        "x": declare(x, rows),
        "y": declare(list(range(rows)), rows),
        "w": declare([0], 1),
        "work": declare(work, 2),
        "consts": declare([1, 0], 2),
        "mask": declare([0], 1),
    }
