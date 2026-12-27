"""attn_v_hd's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_v_hd.asm), split as ``ipu_harness.tables``
does (attn_softmax_tm/tables.py's ``declare``).

Pass 1, per virtual head v (head h = v // ncb, V^T base vb = (h // group) D
T + (v % ncb) 128 T) and query i: per tile the e row and the V^T rows vb + c
T + kt (c = 1 .. w - 1), then the next tile's first row (vb after the last);
the staging row v lq + i; per head the next head's first V^T row. Pass 2: the
zero row hv lq written and read twice; per query, per head the rv row (h nbh
+ i // 128) and the staging row; one more rv row at the end of a query (past
rv for the last heads); o rows in order. Batches: pass 1 over every batch's
heads, pass 2 a batch at a time on its own staging and rv rows.
"""

import importlib.util
import itertools
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_vhd",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):  # noqa: C901 -- replays the program's loop nest
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    group, t, npq = heads // kv, -(-lk // 128), -(-lq // 2)
    w = min(d, 128)
    ncb = d // w
    batch, hvb, nbh = p["batch"], heads * ncb, -(-npq // 64)  # hvb: a batch's virtual heads
    hv = batch * hvb
    ts = max(p.get("kv_tiles", 0), t)  # V^T's layout tiles
    to = -(-heads * d // 128)

    def vb(v):
        h = v // ncb
        return (h // group) * d * ts + (v % ncb) * 128 * ts

    e_rows, v_rows, st_rows, rv_rows = [], [vb(0)], [], []
    for v in range(hv):
        h = v // ncb
        for i in range(lq):
            pp = ((h * npq + i // 2) * t) * 2 + i % 2
            for kt in range(t):
                e_rows.append(pp + 2 * kt)
                v_rows += [vb(v) + c * ts + kt for c in range(1, w)]
                v_rows.append(vb(v) + kt + 1 if kt + 1 < t else vb(v))
            st_rows.append(v * lq + i)
        if v + 1 < hv:
            v_rows.append(vb(v + 1))
        else:
            nxt = vb(v) + (-128 * ts if ncb == 2 else 0)
            if (h % group) == group - 1:
                nxt += d * ts
            v_rows.append(nxt)
    st_rows += [hv * lq, hv * lq, hv * lq]
    o_rows = list(range(batch * lq * to))
    for b, i in itertools.product(range(batch), range(lq)):
        for v in range(b * hvb, (b + 1) * hvb):
            rv_rows.append((v // ncb) * nbh + i // 128)
            st_rows.append(v * lq + i)
        rv_rows.append((b + 1) * heads * nbh + i // 128)
    return e_rows, v_rows, st_rows, rv_rows, o_rows


def tables(plan):
    p = plan.params
    e_rows, v_rows, st_rows, rv_rows, o_rows = walk(p)
    heads, kv = p["batch"] * p["heads"], p["batch"] * p["kv_heads"]
    d, lk = p["head_dim"], p["lk"]
    npq = -(-p["lq"] // 2)
    t = -(-lk // 128)
    v_size, rv_size = kv * d * max(p.get("kv_tiles", 0), t), heads * -(-npq // 64)
    return {
        "e": declare(e_rows),
        "v": declare(v_rows, max(0, max(v_rows) + 1 - v_size)),
        "st": declare(st_rows),
        "rv": declare(rv_rows, max(0, max(rv_rows) + 1 - rv_size)),
        "o": declare(o_rows),
    }
