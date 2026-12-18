"""attn_scores_frames' XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_scores_frames.asm), split as
``ipu_harness.tables`` does (attn_softmax_tm/tables.py's ``declare``).

Per query frame t: K row 0; per row of 32 queries the seed row t; per query (t, p): its 4 Q
rows, per allowed key s (keys 0 .. k - 1) the K rows (s P + p) 4 + 1 .. + 3
and the next key's tile 0 (after the last key: pixel p + 1's row 0), the
score row t P / 32 + p // 32.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_frames",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):
    n, pix = p["frames"], p["pixels"]
    q_rows, k_rows, s_rows, m_rows = [], [], [], []
    for t in range(n):
        k_rows.append(0)
        keys = t + 1 if p["causal"] else n
        for px in range(pix):
            if px % 32 == 0:
                m_rows.append(t)
            q_rows += [(t * pix + px) * 4 + j for j in range(4)]
            for s in range(keys):
                r = (s * pix + px) * 4
                k_rows += [r + 1, r + 2, r + 3]
                k_rows.append(r + 4 * pix if s + 1 < keys else 4 * (px + 1))
            s_rows.append(t * pix // 32 + px // 32)
    return q_rows, k_rows, s_rows, m_rows


def tables(plan):
    q_rows, k_rows, s_rows, m_rows = walk(plan.params)
    return {"q": declare(q_rows), "k": declare(k_rows), "s": declare(s_rows), "ng": declare(m_rows)}
