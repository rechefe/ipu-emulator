"""gated_residual_rows' XMEM tables (``[kernel] tables``): y and r are walked a
block of tokens at a time, in it tile-outer (rows t * T + j, t inner), a
block's last tile prefetching its first token's row T (one tile: the last row
again); the hook replays the rows in program order and splits them
as ``ipu_harness.tables`` does."""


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
    tokens, tiles = plan.params["tokens"], -(-plan.params["features"] // 128)
    bt, order, walk = plan.derived["bt"], [], []
    for first in range(0, tokens, bt):
        n = min(bt, tokens - first)
        block = [(first + t) * tiles + j for j in range(tiles) for t in range(n)]
        order += block
        walk += [*block, first * tiles + tiles if tiles > 1 else block[-1]]
    return {
        "y": declare(walk, tokens * tiles),
        "r": declare(walk, tokens * tiles),
        "gate": declare(list(range(tiles)) * -(-tokens // bt), tiles),
        "out": declare(order, tokens * tiles),
    }
