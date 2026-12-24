"""attn_v_hd_blocked's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_v_hd_blocked.asm).

Pass 1 as attn_v_hd's (its tables.py), a staging row 1 + s lq + i a query of
head s of the O tile. After an O tile's heads: the zero row, then per query
each head's rv row and staging row and the tile's O row; V^T's next first row
again.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_vhdb",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def tables(plan):
    p, d = plan.params, plan.derived
    lq, t, w, hv, m = p["lq"], d["t"], d["w"], d["hv"], d["m"]
    ncb, group, nbh, to = p["head_dim"] // w, d["group"], d["nbh"], -(-hv // m)
    e_rows, v_rows, st_rows, rv_rows, o_rows = [], [0], [0], [], []

    def first(v):  # virtual head v's first V^T row; past the last head, as the program steps
        return ((v // ncb // group) * ncb + v % ncb) * w * t

    for v in range(hv):
        vb, s = first(v), v % m
        unit = []
        for kt in range(t):
            unit += range(vb + t + kt, vb + w * t, t)
            unit.append(vb + kt + 1 if kt + 1 < t else vb)
        v_rows += unit * lq
        for i in range(lq):
            pp = ((v // ncb) * d["np"] + i // 2) * t * 2 + i % 2
            e_rows += range(pp, pp + 2 * t, 2)
        st_rows += range(1 + s * lq, 1 + (s + 1) * lq)
        v_rows.append(first(v + 1))
        if s == m - 1 or v == hv - 1:
            j, heads = v // m, range(v - s, v + 1)
            st_rows.append(0)
            for i in range(lq):
                if i % 128 == 0 and i:  # the row before, read until the lane wraps
                    rv_rows.append(heads[0] // ncb * nbh + i // 128 - 1)
                rv_rows += [h // ncb * nbh + i // 128 for h in heads]
                st_rows += [1 + k * lq + i for k in range(s + 1)]
                o_rows.append(i * to + j)
            v_rows.append(first(v + 1))
    return {
        "e": declare(e_rows),
        "v": declare(v_rows, max(0, max(v_rows) + 1 - p["kv_heads"] * p["head_dim"] * t)),
        "st": declare(st_rows),
        "rv": declare(rv_rows),
        "o": declare(o_rows),
    }
