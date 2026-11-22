"""gqa_attn_v's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: whether one walk of p or v starts below where the
last ended (a new repetition) or exactly there (the same one) depends on
tiles and the head and group boundaries, which the shape grammar cannot say.
So the hook replays the rows the program touches, in its order
(gqa_attn_v.asm), and splits them as ``ipu_harness.tables`` does.

Per kv head g, head h = g * group + j, query tile t, channel c:
  p  rows (h * lk + s) * tiles + t for s = 0 .. lk (the last MAC prefetches
     key lk, past p after the last head);
  v  the row (g * head_dim + c) * ktiles loaded before the channel (by the
     prologue, the tile / head step, or the previous channel's store word),
     then its tiles 1 .. ktiles - 1; after the last channel of the last head
     the store word loads one row past v;
  o  row (h * head_dim + c) * tiles + t.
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
    """The declaration of a table walked in ``rows`` order (the reach only
    grows with ``jump_back``, so the smallest one covering it is the fixed
    point of ``jump_back = reach``)."""
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": overhead_rows}
        jump_back = reach


def tables(plan):
    p = plan.params
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    group, tiles, ktiles = heads // kv, -(-lq // 128), -(-lk // 128)
    p_rows, v_rows, o_rows = [], [], []
    for g, j, t in product(range(kv), range(group), range(tiles)):
        h = g * group + j
        v_rows.append(g * d * ktiles)
        for c in range(d):
            p_rows += [(h * lk + s) * tiles + t for s in range(lk + 1)]
            base = (g * d + c) * ktiles
            v_rows += [base + kt for kt in range(1, ktiles)] + [base + ktiles]
            o_rows.append((h * d + c) * tiles + t)
    p_past = max(p_rows) + 1 - heads * lk * tiles
    return {
        "p": declare(p_rows, max(0, p_past)),
        "v": declare(v_rows, 1),
        "o": declare(o_rows),
    }
