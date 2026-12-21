"""attn_v_frames' XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_v_frames.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

y row 0, then one more a row of 32 queries (one past y at the end); per
query frame t V row 0, per (query, O tile j, seen key s) the next V row
(key s + 1's, or the next tile's / pixel's key 0); o rows in order.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_vframes",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):
    n, pix = p["frames"], p["pixels"]
    y_rows = list(range(n * pix // 32 + 1))
    v_rows = []
    for t in range(n):
        v_rows.append(0)
        keys = t + 1 if p["causal"] else n
        for px in range(pix):
            for j in range(4):
                for s in range(keys):
                    nxt = (s + 1) * pix * 4 + px * 4 + j if s + 1 < keys else px * 4 + j + 1
                    v_rows.append(nxt)
    return y_rows, v_rows, list(range(n * pix * 4))


def tables(plan):
    y_rows, v_rows, o_rows = walk(plan.params)
    return {"y": declare(y_rows, 1), "v": declare(v_rows), "o": declare(o_rows)}
