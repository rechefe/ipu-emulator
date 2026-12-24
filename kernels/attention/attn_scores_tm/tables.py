"""attn_scores_tm's XMEM tables (``[kernel] tables``), per case.

A hook: the K^T walk restarts per token and steps between the KV groups of
a head pair, which the shape grammar cannot say. The hook replays the rows
the program touches in its order (attn_scores_tm.asm) and splits them as
``ipu_harness.tables`` does (gqa_attn_v/tables.py's rule):

* q: per head pair j, per token i, row i * tq + j;
* k: per head pair the first row kb0 (g0's tile 0, channel 0); per token
  and row channels 1 .. 63 of its tile and then the next row's channel 0;
* m (masked): per head pair row 0, then one row per (token, tile), the last
  one (row lq * Ts) past the mask; K^T / mask rows Ts (kv_tiles) apart;
* s: every output row, then the phantom rows of an odd lq.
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


def declare(rows, overhead_rows=0):
    """The declaration of a table walked in ``rows`` order."""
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


def walk(p):  # noqa: C901 -- replays the program's loop nest
    """The (q, k, m, s) row sequences of one call."""
    heads, kv, lq, lk = p["heads"], p["kv_heads"], p["lq"], p["lk"]
    group, t, npairs = heads // kv, -(-lk // 128), -(-lq // 2)
    ts = max(p.get("kv_tiles", 0), t)  # the K^T / mask layout's key tiles
    tq = max(p["q_tiles"], -(-heads // 2))
    q_rows, k_rows, m_rows, s_rows = [], [], [], []
    for j in range(-(-heads // 2)):
        hs = [h for h in (2 * j, 2 * j + 1) if h < heads]
        bases = [(h // group) * 64 * ts for h in hs]  # row (64 g + c) * ts + kt
        k_rows.append(bases[0])
        m_rows.append(0)
        mrow = 0
        for i in range(lq):
            q_rows.append(i * tq + j)
            pp, m = divmod(i, 2)
            for kt in range(t):
                for n, (h, kb) in enumerate(zip(hs, bases, strict=True)):
                    k_rows += [kb + c * ts + kt for c in range(1, 64)]
                    if n + 1 < len(hs):
                        k_rows.append(bases[n + 1] + kt)
                    elif kt + 1 < t:
                        k_rows.append(bases[0] + kt + 1)
                    else:
                        k_rows.append(bases[0])
                    if n + 1 == len(hs):
                        mrow += 1 if kt + 1 < t else 1 + ts - t
                        m_rows.append(mrow)
                    s_rows.append(((h * npairs + pp) * t + kt) * 2 + m)
        if lq % 2:
            for kt in range(t):
                for h in hs:
                    s_rows.append(((h * npairs + npairs - 1) * t + kt) * 2 + 1)
    return q_rows, k_rows, m_rows, s_rows


def tables(plan):
    q_rows, k_rows, m_rows, s_rows = walk(plan.params)
    out = {"q": declare(q_rows), "k": declare(k_rows), "s": declare(s_rows)}
    if plan.params["masked"]:
        out["m"] = declare(m_rows, 1)
    else:
        out["no_mask"] = {"repetitions": 1, "jump_back": 0, "overhead_rows": 0}
    return out
