"""affine_act_rows' XMEM tables (``[kernel] tables``): x is walked tile-outer
(rows t T + j of a group, t inner), a group after another, and read one row
past where a group's walk ends; the hook replays the program's rows and splits
them as ``ipu_harness.tables`` does."""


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
    p, d = plan.params, plan.derived
    tiles, tokens = d["tiles"], p["tokens"]
    x, out, c = [0], [], []
    for b in range(p["batch"]):
        base = b * tokens * tiles
        c.append(b * tiles)
        for j in range(tiles):
            walk = [base + t * tiles + j for t in range(tokens)]
            out += walk
            x += [*walk[1:], walk[-1] + d["back"]]
            c.append(b * tiles + j + 1)
        x.append(base + tokens * tiles)
    rows = p["batch"] * tokens * tiles
    found = {
        "x": declare(x, rows),
        "s": declare(list(range(d["kend"])), d["kend"]),
        "out": declare(out, rows),
    }
    return found | ({"c": declare(c, d["kend"])} if p["shift"] else {})
