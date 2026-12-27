"""attn_scores_hd's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_scores_hd.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

Softcap pre-pass: q rows 0 .. lq tq (the last one past q), qs written.
Per head h (j0 = D h // 128): K^T row kb, the mask table's row 0; per token
the Q rows i tq + j0 and + 1 (from qs with a softcap), per key tile the K^T
rows kb + c T + kt (c = 1 .. D - 1) and the next row's first; masked (no
softcap) one mask row per (token, tile) from row 1 (the last one past m);
the score rows, then the phantom rows. Softcap with a mask: s row 0, then per
score row the next one and the row (written); mask rows (2 p + m) T + kt.
Batches: the Q rows of batch b from b lq tq, its softcap pre-pass before its
heads; the heads and KV heads numbered through the batches.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_hd",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):  # noqa: C901, PLR0912 -- replays the program's loop nest
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    group, t, npq = heads // kv, -(-lk // 128), -(-lq // 2)
    ts = max(p.get("kv_tiles", 0), t)  # the K^T / mask layout's key tiles
    tq = max(p["q_tiles"], -(-heads * d // 128))
    soft, masked = bool(p["softcap_inv"]), p["masked"]
    rows = {"q": [], "qs": [], "k": [], "m": [], "s": []}
    qtab = "qs" if soft else "q"
    batch = p["batch"]
    for h in range(batch * heads):
        q0 = (h // heads) * lq * tq
        if soft and h % heads == 0:
            rows["q"] += list(range(q0, q0 + lq * tq + 1))
            rows["qs"] += list(range(q0, q0 + lq * tq))
        kb = (h // group) * d * ts
        j0 = q0 + (h % heads) * d // 128
        rows["k"].append(kb)
        rows["m"].append(0)
        for i in range(lq):
            rows[qtab] += [i * tq + j0, i * tq + j0 + 1]
            pp, m = divmod(i, 2)
            for kt in range(t):
                if masked and not soft:
                    mrow = i * ts + kt + 1 if kt + 1 < t else (i + 1) * ts
                    rows["m"].append(mrow)
                rows["k"] += [kb + c * ts + kt for c in range(1, d)]
                rows["k"].append(kb + kt + 1 if kt + 1 < t else kb)
                rows["s"].append(((h * npq + pp) * t + kt) * 2 + m)
        if lq % 2:
            rows["s"] += [((h * npq + npq - 1) * t + kt) * 2 + 1 for kt in range(t)]
    if soft and masked:
        n = 2 * batch * heads * npq * t
        rows["s"].append(0)
        for r in range(n):
            rows["s"] += [r + 1, r]
        for _h in range(batch * heads):
            for pp in range(npq):
                for kt in range(t):
                    rows["m"] += [2 * pp * ts + kt, (2 * pp + 1) * ts + kt]
    return rows


def tables(plan):
    p = plan.params
    rows = walk(p)
    lq, lk = p["lq"], p["lk"]
    t = -(-lk // 128)
    tq = max(p["q_tiles"], -(-p["heads"] * p["head_dim"] // 128))
    out = {}
    q_rows = p["batch"] * lq * tq
    for name in ("q", "qs", "k", "s"):
        if rows[name]:
            size = {"q": q_rows, "qs": q_rows}.get(name)
            over = max(0, max(rows[name]) + 1 - size) if size else 0
            if name == "s":
                over = 1 if (p["softcap_inv"] and p["masked"]) else 0
            out[name] = declare(rows[name], over)
    mname = "m" if p["masked"] else "no_mask"
    msize = lq * max(p.get("kv_tiles", 0), t) if p["masked"] else 1
    out[mname] = declare(rows["m"], max(0, max(rows["m"]) + 1 - msize))
    return out
