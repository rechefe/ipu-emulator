"""attn_scores_win's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_scores_win.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

Per head h (tile t0, straddling or not): the mask row h; K row t0 (and t0 +
1); per query q = w nq + i the Q row(s) q ct + t0 (+ 1), the K rows (w n +
j) ct + t0 (+ 1) for j = 1 .. n - 1, then the next query's first K row(s)
(past k after the last window); the score row h 2 np + q, the phantom row.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_win",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):
    heads, d, n, nw = p["heads"], p["head_dim"], p["win"], p["windows"]
    nq = n // p.get("q_stride", 1) ** 2
    lq = nq * nw
    npq, ct = -(-lq // 2), -(-heads * d // 128)
    q_rows, k_rows, s_rows, hm_rows = [], [], [], []
    for h in range(heads):
        t0, off = d * h // 128, d * h % 128
        two = off + d > 128
        parts = (0, 1) if two else (0,)
        hm_rows.append(h)
        k_rows += [t0 + x for x in parts]
        for q in range(lq):
            w, i = divmod(q, nq)
            q_rows += [q * ct + t0 + x for x in parts]
            for j in range(1, n):
                k_rows += [(w * n + j) * ct + t0 + x for x in parts]
            nxt = (w + 1) * n if i == nq - 1 else w * n
            k_rows += [nxt * ct + t0 + x for x in parts]
            s_rows.append(h * 2 * npq + q)
        if lq % 2:
            s_rows.append(h * 2 * npq + lq)
    return q_rows, k_rows, s_rows, hm_rows


def tables(plan):
    p = plan.params
    q_rows, k_rows, s_rows, hm_rows = walk(p)
    size = p["win"] * p["windows"] * -(-p["heads"] * p["head_dim"] // 128)
    return {
        "q": declare(q_rows),
        "k": declare(k_rows, max(0, max(k_rows) + 1 - size)),
        "s": declare(s_rows),
        "hm": declare(hm_rows),
    }
