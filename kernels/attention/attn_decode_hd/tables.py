"""attn_decode_hd's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_decode_hd.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

Per head h (K^T / V^T base kb = (h // group) D Ts, Q tile j0 = D h // 128):
K^T row kb, Q rows j0 and j0 + 1 (the last may be past q); per key tile the
K^T rows kb + c Ts + kt (c = 1 .. D - 1) and the next tile's first (kb after
the last); sc: the score rows, the max / exp / sum walks over them (row T +
h holds the max, then 1 / sum); V^T: per block of w channels (base vb = kb +
128 Ts b) per tile rows vb + c Ts + kt and the next first row, the block's
staging row. Re-pack: the zero row written and read twice, per virtual head
an rv row T + h and its staging row, one rv row past the heads; o in order.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_decode",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def _softmax_rows(t, h):
    """sc rows of the max, exp and sum passes of head h over t tiles."""
    r = t + h
    if t == 1:
        return [0, r, r, 0, 0, r]
    rows = [0, *range(1, t), 0, r, r, 1, 0]
    for k in range(1, t - 1):
        rows += [k + 1, k]
    rows += [0, t - 1, *range(1, t), r]
    return rows


def walk(p):
    heads, kv, d, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lk"]
    group, t = heads // kv, -(-lk // 128)
    ts = max(p.get("kv_tiles", 0), t)
    w = min(d, 128)
    ncb = d // w
    rows = {"q": [], "k": [], "v": [], "sc": [], "st": [], "o": []}
    for h in range(heads):
        kb, j0 = (h // group) * d * ts, h * d // 128
        rows["k"].append(kb)
        rows["q"] += [j0, j0 + 1]
        for kt in range(t):
            rows["k"] += [kb + c * ts + kt for c in range(1, d)]
            rows["k"].append(kb + kt + 1 if kt + 1 < t else kb)
        rows["sc"] += list(range(t)) + _softmax_rows(t, h)
        rows["v"].append(kb)
        for b in range(ncb):
            vb = kb + b * w * ts
            rows["sc"] += list(range(t))
            for kt in range(t):
                rows["v"] += [vb + c * ts + kt for c in range(1, w)]
                rows["v"].append(vb + kt + 1 if kt + 1 < t else vb)
            rows["st"].append(h * ncb + b)
            if b + 1 < ncb:
                rows["v"].append(vb + w * ts)
    hv = heads * ncb
    rows["st"] += [hv, hv, hv]
    for vh in range(hv):
        rows["sc"].append(t + vh // ncb)
        rows["st"].append(vh)
    rows["sc"].append(t + heads)
    rows["o"] = list(range(-(-heads * d // 128)))
    return rows


def tables(plan):
    p = plan.params
    rows = walk(p)
    heads, d, lk = p["heads"], p["head_dim"], p["lk"]
    t = -(-lk // 128)
    tq = max(p["q_tiles"], -(-heads * d // 128))
    size = {"q": tq, "sc": t + heads}
    return {
        name: declare(r, max(0, max(r) + 1 - size[name]) if name in size else 0)
        for name, r in rows.items()
    }
