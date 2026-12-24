"""gqa_scores' XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the walks of q, qs, m and s interleave the units of
a KV group (u innermost) and the heads of a unit, which the shape grammar
cannot count, and depend on ``masked`` (a bool). So the hook replays the rows
the program touches, in its order (gqa_scores.asm), and splits them as
``ipu_harness.tables`` does: a repetition starts at a backward jump larger
than ``jump_back``, and ``jump_back`` is the smallest value covering every
repetition's reach.

Pass 1, hpr = 1: reads q 0 .. R (one prefetch past it) and writes qs 0 .. R - 1,
R = heads * head_dim * tiles. hpr > 1: q row 0 (the shift source), then per
unit (first q row u0, hk heads): u0, and per channel c the rows of its heads
m = 1 .. hk - 1 then the next channel's u0 + c + 1; each channel writes one qs
row. The packed mask (masked): m row 0, then per key s the row s hpr - 1
times and s + 1, writing qs rows mbase + s.

Pass 2, per (g, s, tile, u): reads qs rows (u * head_dim + c) * tiles + tile,
c = 0 .. head_dim - 1, and writes s row (u * lk + s) * tiles + tile. Masked:
the mask row mbase before each g and after the last, and mbase + s * tiles +
tile + 1 after each (s, tile) (from m, or from qs when packed). Plain: the Q
row 0 of the next unit, the next tile, the next s and the next g are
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
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": overhead_rows,
                "walk": rows,
            }
        jump_back = reach


def shape(p):
    """The [derived] packing values: group, hpr, units, hlast, tiles."""
    group = p["heads"] // p["kv_heads"]
    hpr = max(1, min(group, 128 // p["lq"])) if p["pack_heads"] else 1
    units = -(-group // hpr)
    return group, hpr, units, group - (units - 1) * hpr, -(-hpr * p["lq"] // 128)


def _pass1_packed(p, hpr, units, hlast):
    """(q reads, m reads, qs writes) of the packed pass 1."""
    d, lk = p["head_dim"], p["lk"]
    q, m, qs = [0], [], []
    u0 = 0
    for _g, k in product(range(p["kv_heads"]), range(units)):
        hk = hlast if k == units - 1 else hpr
        q.append(u0)
        for c in range(d):
            q += [u0 + mm * d + c for mm in range(1, hk)] + [u0 + c + 1]
            qs.append(len(qs))
        u0 += hk * d
    if p["masked"]:
        mbase = len(qs)
        m.append(0)
        for s in range(lk):
            m += [s] * (hpr - 1) + [s + 1]
            qs.append(mbase + s)
    return q, m, qs


def _pass2(p, units, tiles, mbase):
    """(qs or m reads in order as (table, row), s writes) of pass 2."""
    d, lk = p["head_dim"], p["lk"]
    masked = bool(p["masked"])
    mt = "qs" if mbase else "m"
    reads, s = [], []

    def q_row(u, c, t):
        return ("qs", (u * d + c) * tiles + t)

    if masked:
        reads.append((mt, mbase))
    else:
        reads.append(q_row(0, 0, 0))
    for g in range(p["kv_heads"]):
        u0 = g * units
        for key, t in product(range(lk), range(tiles)):
            for j in range(units):
                first = 0 if masked else 1
                reads += [q_row(u0 + j, c, t) for c in range(first, d)]
                if not masked:
                    reads.append(q_row(u0 + j + 1, 0, t))
                s.append(((u0 + j) * lk + key) * tiles + t)
            if masked:
                reads.append((mt, mbase + key * tiles + t + 1))
            else:
                reads.append(q_row(u0, 0, t + 1))
            if t == tiles - 1 and not masked:
                reads.append(q_row(u0, 0, 0))
        if masked:
            reads.append((mt, mbase))
        else:
            reads.append(q_row(u0 + units, 0, 0))
    return reads, s


def tables(plan):
    p = plan.params
    group, hpr, units, hlast, tiles = shape(p)
    blocks = p["kv_heads"] * units
    q_rows = p["heads"] * p["head_dim"] * -(-p["lq"] // 128)
    qs_rows = blocks * p["head_dim"] * tiles + (p["lk"] if hpr > 1 else 0)
    if hpr > 1:
        q, m, qs = _pass1_packed(p, hpr, units, hlast)
        mbase = blocks * p["head_dim"] if p["masked"] else 0
    else:
        q, m, qs = list(range(q_rows + 1)), [], list(range(q_rows))
        mbase = 0
    reads, s = _pass2(p, units, tiles, mbase)
    qs += [row for table, row in reads if table == "qs"]
    m += [row for table, row in reads if table == "m"]
    out = {
        "q": declare(q, max(0, max(q) + 1 - q_rows)),
        "k": {"overhead_rows": 1},
        "s": declare(s),
        "qs": declare(qs, max(0, max(qs) + 1 - qs_rows)),
    }
    if p["masked"]:
        out["m"] = declare(m, max(0, max(m) + 1 - p["lk"] * tiles))
    return out
