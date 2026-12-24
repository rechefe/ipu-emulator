"""attn_softmax_tm's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_softmax_tm.asm), split as
``ipu_harness.tables`` does. Per batch of up to 64 query pairs of one head
(R = 2 pairs T rows from b0): max reads s b0 .. b0 + R (the last prefetch one
row past the batch), writes the batch's maxv row; exp reads maxv and s b0 .. b0 + R, writes e
b0 .. b0 + R - 1; sum reads e b0 .. b0 + R, writes the batch's rv row.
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
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": overhead_rows,
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    p = plan.params
    t, npq = -(-p["lk"] // 128), -(-p["lq"] // 2)
    b0 = 0
    s_rows, e_rows, mv, rv = [], [], [], []
    for _ in range(p["heads"]):
        rem = npq
        while rem > 0:
            nbp = min(64, rem)
            r = 2 * nbp * t
            walk = list(range(b0, b0 + r + 1))
            s_rows += walk
            mv += [len(rv), len(rv)]
            s_rows += walk
            e_rows += list(range(b0, b0 + r))
            e_rows += walk
            rv.append(len(rv))
            b0 += r
            rem -= nbp
    return {
        "s": declare(s_rows, 1),
        "e": declare(e_rows, 1),
        "maxv": declare(mv),
        "rv": declare(rv),
    }
