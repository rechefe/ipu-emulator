"""rope_tm's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: head_dim 256 walks the tokens once per head (x, y,
cos and sin re-walked from the top), which the shift path does not, and the
shape grammar has no branch. The hook replays the rows the program touches,
in its order (rope_tm.asm), and splits them as ``ipu_harness.tables`` does.

  shift path   x: rows first .. first + rows - 1 of each token in order;
               cos: row 0, then t + 1 at each token's last row (the last
               token prefetches row tokens, one past cos); sin: row 0, then
               t + 1 for t < tokens - 1; y: rows in order; mask: row 0.
  head_dim 256 per head p (rows 2p, 2p + 1 of every token, tokens inner):
               x of token t + 1 in each step, the next head's token 0 in
               the last (after the last head: rows first + rows and + 1,
               past x only when tokens = 1 and they leave the row group);
               cos / sin rows 1 .. tokens - 1, then 0; y rows in step order.
"""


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
    tokens, d = p["tokens"], p["head_dim"]
    rows, xs, first = -(-p["features"] // 128), -(-p["width"] // 128), p["start"] // 128
    x, y, cos, sin = [], [], [0], [0]
    if d < 256:
        for t in range(tokens):
            base = t * xs + first
            x += [base + r for r in range(rows)]
            y += [t * rows + r for r in range(rows)]
            cos.append(t + 1)
            if t < tokens - 1:
                sin.append(t + 1)
    else:
        x += [first, first + 1]
        for h in range(rows // 2):
            for t in range(tokens - 1):
                r = (t + 1) * xs + first + 2 * h
                x += [r, r + 1]
                cos.append(t + 1)
                sin.append(t + 1)
            x += [first + 2 * h + 2, first + 2 * h + 3]
            cos.append(0)
            sin.append(0)
            for t in range(tokens):
                y += [t * rows + 2 * h, t * rows + 2 * h + 1]
    out = {
        "x": declare(x, tokens * xs),
        "y": declare(y, tokens * rows),
        "cos": declare(cos, tokens),
        "sin": declare(sin, tokens),
    }
    if d < 256:
        out["mask"] = declare([0], 1)
    return out
