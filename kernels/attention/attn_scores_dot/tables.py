"""attn_scores_dot's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_scores_dot.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

K row 0; per query its 4 Q rows, per key s the K rows 4 s + 1 .. 4 s + 4
(the last one the next key's first: past k after the last key), the score
row of each tile, K row 0 again; then the phantom rows of an odd lq.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_dot",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):
    lq, lk = p["lq"], p["lk"]
    t = -(-lk // 128)
    q_rows, k_rows, s_rows = [], [0], []
    for i in range(lq):
        q_rows += [4 * i + j for j in range(4)]
        base = (i // 2) * 2 * t + i % 2
        for kt in range(t):
            for s in range(128 * kt, min(lk, 128 * kt + 128)):
                k_rows += [4 * s + 1, 4 * s + 2, 4 * s + 3, 4 * s + 4]
            s_rows.append(base + 2 * kt)
        k_rows.append(0)
    if lq % 2:
        s_rows += [(lq // 2) * 2 * t + 1 + 2 * kt for kt in range(t)]
    return q_rows, k_rows, s_rows


def tables(plan):
    q_rows, k_rows, s_rows = walk(plan.params)
    return {"q": declare(q_rows), "k": declare(k_rows, 1), "s": declare(s_rows)}
