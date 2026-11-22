"""gqa_scores' XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the walks of qs, m and s interleave the heads of a
KV group (j innermost), which the shape grammar cannot count, and depend on
``masked`` (a bool). So the hook replays the rows the program touches, in its
order (gqa_scores.asm), and splits them as ``ipu_harness.tables`` does: a
repetition starts at a backward jump larger than ``jump_back``, and
``jump_back`` is the smallest value covering every repetition's reach.

Pass 1 reads q 0 .. R (one prefetch past it) and writes qs 0 .. R - 1, R =
heads * head_dim * tiles. Pass 2, per (g, s, tile, j) with h = g * group + j:
reads qs rows (h * head_dim + c) * tiles + tile, c = 0 .. head_dim - 1, and
writes s row (h * lk + s) * tiles + tile. Masked: m row 0 before each g and
after the last, and row s * tiles + tile + 1 after each (s, tile). Plain: the
Q row 0 of the next head, the next tile, the next s and the next g are
prefetched (the last of each one past what is used).
"""

from itertools import product


def _split(rows, jump_back):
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


def declare(rows, overhead_rows=0):
    """The declaration of a table walked in ``rows`` order.

    The reach only grows with ``jump_back`` (fewer restarts), so the smallest
    ``jump_back`` covering it is the fixed point of ``jump_back = reach``."""
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": overhead_rows}
        jump_back = reach


def _shape(p):
    tiles = -(-p["lq"] // 128)
    return p["heads"] // p["kv_heads"], p["head_dim"], p["lk"], tiles


def _q_row(h, c, t, d, tiles):
    return (h * d + c) * tiles + t


def _walks(p):
    """(qs reads, m rows, s writes) of pass 2, in program order."""
    group, d, lk, tiles = _shape(p)
    masked = bool(p["masked"])
    qs, m, s = [], [0], []
    if not masked:
        qs.append(0)
    for g in range(p["kv_heads"]):
        h0 = g * group
        for key, t in product(range(lk), range(tiles)):
            for j in range(group):
                h = h0 + j
                first = 0 if masked else 1
                qs += [_q_row(h, c, t, d, tiles) for c in range(first, d)]
                if not masked:
                    qs.append(_q_row(h + 1, 0, t, d, tiles))
                s.append((h * lk + key) * tiles + t)
            if masked:
                m.append(key * tiles + t + 1)
            else:
                qs.append(_q_row(h0, 0, t + 1, d, tiles))
            if t == tiles - 1 and not masked:
                qs.append(_q_row(h0, 0, 0, d, tiles))
        if masked:
            m.append(0)
        else:
            qs.append(_q_row(h0 + group, 0, 0, d, tiles))
    return qs, m, s


def tables(plan):
    p = plan.params
    rows = p["heads"] * p["head_dim"] * -(-p["lq"] // 128)
    qs, m, s = _walks(p)
    reads = [r for r in qs if r >= rows]
    out = {
        "q": {"overhead_rows": 1},
        "k": {"overhead_rows": 1},
        "s": declare(s),
        "qs": declare(list(range(rows)) + qs, 1 + max(reads, default=rows - 1) - rows),
    }
    if p["masked"]:
        out["m"] = declare(m, 1)
    return out
