"""attn_v_win's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_v_win.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

Pass 1, per head h and batch b of up to 128 queries: the rv row h nbh + b,
e rows f .. f + rows (f = h 2 np + 128 b, the last a prefetch), p rows f ..
f + rows - 1 written. Pass 2, per tile t (mask row t after row 0): V row t,
per query q = w nq + i the p row(s) ha 2 np + q (and hb's), V rows (w n +
j) ct + t (j = 1 .. n - 1), the next query's first V row, O row q ct + t.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_vwin",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def tile_heads(heads, d, t):
    """Tile t's first head and whether a second one starts in it."""
    ha = 128 * t // d
    return ha, d * (ha + 1) < min(128 * (t + 1), heads * d)


def walk(p):
    heads, d, n, nw = p["heads"], p["head_dim"], p["win"], p["windows"]
    nq = n // p.get("q_stride", 1) ** 2
    lq = nq * nw
    np2, ct, nbq = 2 * (-(-lq // 2)), -(-heads * d // 128), -(-lq // 128)
    e_rows, rv_rows, p_rows, v_rows, o_rows, hm_rows = [], [], [], [], [], [0]
    for h in range(heads):
        for b in range(nbq):
            f, rows = h * np2 + 128 * b, min(128, lq - 128 * b)
            rv_rows.append(h * nbq + b)
            e_rows += list(range(f, f + rows + 1))
            p_rows += list(range(f, f + rows))
    for t in range(ct):
        ha, two = tile_heads(heads, d, t)
        hm_rows.append(t)
        v_rows.append(t)
        for q in range(lq):
            w, i = divmod(q, nq)
            p_rows += [ha * np2 + q] + ([(ha + 1) * np2 + q] if two else [])
            v_rows += [(w * n + j) * ct + t for j in range(1, n)]
            nxt = (w + 1) * n if i == nq - 1 else w * n
            v_rows.append(nxt * ct + t)
            o_rows.append(q * ct + t)
    return e_rows, rv_rows, p_rows, v_rows, o_rows, hm_rows


def tables(plan):
    p = plan.params
    e_rows, rv_rows, p_rows, v_rows, o_rows, hm_rows = walk(p)
    lq = p["win"] // p.get("q_stride", 1) ** 2 * p["windows"]
    np2, ct = 2 * (-(-lq // 2)), -(-p["heads"] * p["head_dim"] // 128)
    return {
        "e": declare(e_rows, max(0, max(e_rows) + 1 - p["heads"] * np2)),
        "rv": declare(rv_rows),
        "p": declare(p_rows),
        "v": declare(v_rows, max(0, max(v_rows) + 1 - p["win"] * p["windows"] * ct)),
        "o": declare(o_rows),
        "hm": declare(hm_rows),
    }
