"""gqa_attn_v's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: whether one walk of p or v starts below where the
last ended (a new repetition) or exactly there (the same one) depends on
tiles and the unit and group boundaries, and the in-place unpack walks o
down, which the shape grammar cannot say. So the hook replays the rows the
program touches, in its order (gqa_attn_v.asm), and splits them as
``ipu_harness.tables`` does.

Per kv head g, unit u = g * units + k, query tile t, channel c:
  p  rows (u * lk + s) * tiles + t for s = 0 .. lk (the last MAC prefetches
     key lk, past p after the last unit);
  v  the row (g * head_dim + c) * ktiles loaded before the channel (by the
     prologue, the tile / unit step, or the previous channel's store word),
     then its tiles 1 .. ktiles - 1; after the last channel of the last unit
     the store word loads one row past v;
  o  row (u * head_dim + c) * tiles + t written.
Packed, the unpack then reads o row blocks * head_dim - 1 (slot 128), and per
head h = heads - 1 .. 0 (in unit u): reads u * head_dim + head_dim - 1, then
per channel c = head_dim - 1 .. 1 reads u * head_dim + c - 1 and writes
h * head_dim + c (the read first: LOAD runs before the store), then writes
h * head_dim.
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
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": overhead_rows,
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    p = plan.params
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    group = heads // kv
    hpr = max(1, min(group, 128 // lq)) if p["pack_heads"] else 1
    units = -(-group // hpr)
    tiles, ktiles = -(-hpr * lq // 128), -(-lk // 128)
    p_rows, v_rows, o_rows = [], [], []
    for g, k, t in product(range(kv), range(units), range(tiles)):
        u = g * units + k
        v_rows.append(g * d * ktiles)
        for c in range(d):
            p_rows += [(u * lk + s) * tiles + t for s in range(lk + 1)]
            base = (g * d + c) * ktiles
            v_rows += [base + kt for kt in range(1, ktiles)] + [base + ktiles]
            o_rows.append((u * d + c) * tiles + t)
    if hpr > 1:
        o_rows.append(kv * units * d - 1)
        for h in reversed(range(heads)):
            g, j = divmod(h, group)
            top = (g * units + j // hpr) * d + d - 1
            o_rows.append(top)
            for c in reversed(range(1, d)):
                o_rows += [top - d + c, h * d + c]
            o_rows.append(h * d)
    p_past = max(p_rows) + 1 - kv * units * lk * tiles
    return {
        "p": declare(p_rows, max(0, p_past)),
        "v": declare(v_rows, 1),
        "o": declare(o_rows),
    }
