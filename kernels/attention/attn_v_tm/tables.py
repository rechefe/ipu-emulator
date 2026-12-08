"""attn_v_tm's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_v_tm.asm), split as ``ipu_harness.tables``
does.

Pass 1: e rows 0, 1, then two a (pair, tile) step in order (the last step
prefetches 2 rows past e); v per KV group: row vb, per pair and tile the
channels 1 .. 63 of the tile and the next tile's channel 0, after a pair vb
again, after a group (not the last) the next group's vb; st one write a
tile. Pass 2: st rows 0 and np, per head pair and query pair the next pair's
two rows (the last one row past st with an even lq), at a head-pair change
the next pair's rows (not after the last), the lone head's rows; per block
of 64 query pairs the rv rows of its heads; o rows in order.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split", Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py"
)
_split_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split_mod)
declare = _split_mod.declare


def walk(p):  # noqa: C901 -- replays the program's loop nest
    heads, kv, lq, lk = p["heads"], p["kv_heads"], p["lq"], p["lk"]
    group, t, npq = heads // kv, -(-lk // 128), -(-lq // 2)
    to = -(-heads // 2)
    ts = max(p.get("kv_tiles", 0), t)  # V^T's layout tiles
    p_rows, v_rows, st_rows, o_rows = [0, 1], [0], [], []
    pa = 1
    for g in range(kv):
        vb = g * 64 * ts
        if g:
            v_rows.append(vb)
        for pair in range(group * npq):
            for kt in range(t):
                v_rows += [vb + c * ts + kt for c in range(1, 64)]
                v_rows.append(vb + kt + 1)
                p_rows += [pa + 1, pa + 2]
                pa += 2
                st_rows.append(g * group * npq + pair)
            v_rows.append(vb)
    npr, npf, lodd = heads // 2, lq // 2, lq % 2
    nbh = -(-npq // 64)
    rv_rows = []
    st_rows += [0, npq]
    sa, sb = 0, npq

    def blocks(j, heads_in):
        nonlocal sa, sb
        for b in range(nbh):
            rv_rows.append((2 * j) * nbh + b)
            if heads_in == 2:
                rv_rows.append((2 * j + 1) * nbh + b)
            for q in range(64 * b, min(64 * (b + 1), npf)):
                o_rows.append(2 * q * to + j)
                sa += 1
                st_rows.append(sa)
                if heads_in == 2:
                    sb += 1
                    st_rows.append(sb)
                o_rows.append((2 * q + 1) * to + j)
        if lodd:
            o_rows.append(2 * npf * to + j)
            sa, sb = sa + 1, sb + 1

    for j in range(npr):
        blocks(j, 2)
        sa, sb = sb, sb + npq
        if j + 1 < npr:
            st_rows += [sa, sb]
    if heads % 2:
        st_rows.append(sa)
        blocks(npr, 1)
    return p_rows, v_rows, st_rows, o_rows, rv_rows


def tables(plan):
    p_rows, v_rows, st_rows, o_rows, rv_rows = walk(plan.params)
    p = plan.params
    st_size = p["heads"] * -(-p["lq"] // 2)
    return {
        "e": declare(p_rows, 2),
        "rv": declare(rv_rows),
        "v": declare(v_rows),
        "st": declare(st_rows, max(0, max(st_rows) + 1 - st_size)),
        "o": declare(o_rows),
        "lanes": declare([0]),
    }
