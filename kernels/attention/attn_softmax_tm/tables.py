"""attn_softmax_tm's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_softmax_tm.asm), split as
``ipu_harness.tables`` does. Per batch of up to 64 query pairs (R = 2 pairs
T rows from b0): max reads s b0 .. b0 + R (the last prefetch one row past the
batch), writes maxv; exp reads maxv and s b0 .. b0 + R, writes p b0 .. b0 +
R - 1; sum reads p b0 .. b0 + R, writes rv; norm reads rv, then p b0 and per
row the next row before writing the row.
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
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": overhead_rows}
        jump_back = reach


def tables(plan):
    p = plan.params
    t, npairs = -(-p["lk"] // 128), -(-p["lq"] // 2)
    rem, b0 = p["heads"] * npairs, 0
    s_rows, p_rows, mv, rv = [], [], [], []
    while rem > 0:
        nbp = min(64, rem)
        r = 2 * nbp * t
        walk = list(range(b0, b0 + r + 1))
        s_rows += walk
        mv.append(0)
        mv.append(0)
        s_rows += walk
        p_rows += list(range(b0, b0 + r))
        p_rows += walk
        rv += [0, 0]
        p_rows.append(b0)
        for row in range(b0, b0 + r):
            p_rows += [row + 1, row]
        b0 += 128 * t
        rem -= nbp
    return {
        "s": declare(s_rows, 1),
        "p": declare(p_rows, 1),
        "maxv": declare(mv),
        "rv": declare(rv),
    }
