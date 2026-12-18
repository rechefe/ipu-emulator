"""attn_merge_tm's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_merge_tm.asm), split by attn_softmax_tm's
``declare`` (loaded by path). Per group (stats row r, 128 queries): mc / rc
rows r + c sr per chunk, the w rows of the weight passes; per round and O
row of a query (jj): oc rows a_i = row_i + c0 lq R and b_i (chunk c0 + 1, or
a_i again for an odd C's last chunk), the first round prefetching a past
the group, later rounds reading o back one query ahead (past the group too:
up to R rows past o's end).
"""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py"
_SPEC = importlib.util.spec_from_file_location("attn_softmax_tm_tables", _PATH)
_SOFTMAX = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SOFTMAX)
declare = _SOFTMAX.declare


def _cdiv(a, b):
    return -(-a // b)


def walk(p):
    """Each table's row sequence (o's beyond lq R are overhead)."""
    c, heads, lq = p["chunks"], p["heads"], p["lq"]
    rh = -(-p["head_dim"] // 128)
    r = heads * rh
    nbh = _cdiv(_cdiv(lq, 2), 64)
    sr, orows = heads * nbh, lq * r
    seq = {"oc": [], "mc": [0], "rc": [], "o": [], "w": [c + 3]}
    for s in range(sr):
        h, g = divmod(s, nbh)
        nq = min(128, lq - 128 * g)
        gq = h * rh + 128 * g * r
        seq["mc"] += [s + k * sr for k in range(c)]
        seq["w"] += [0] * c + [0]
        for k in range(c):
            seq["mc"].append(s + k * sr)
            seq["rc"].append(s + k * sr)
            seq["w"] += [3 + k, 3 + k, 1, 1, 3 + k]
        seq["w"] += [3 + k for k in range(c)] + [2, 2]
        for k in range(c):
            seq["w"] += [3 + k, 3 + k]
        for c0 in range(0, c, 2):
            seq["w"] += [3 + c0, 4 + c0]
            boff = orows if c0 + 1 < c else 0
            for jj in range(rh):
                rows = [gq + jj + i * r for i in range(nq + 1)]
                a = [x + c0 * orows for x in rows]
                if c0 == 0:
                    seq["oc"].append(a[0])
                    for i in range(nq):
                        seq["oc"] += [a[i] + boff, a[i + 1]]
                    seq["o"] += rows[:nq]
                else:
                    seq["oc"].append(a[0])
                    seq["o"].append(rows[0])
                    for i in range(nq):
                        seq["oc"] += [a[i], a[i] + boff]
                        seq["o"] += [rows[i + 1], rows[i]]
    return seq


def tables(plan):
    p = plan.params
    seq = walk(p)
    rows = {"oc": p["chunks"] * p["lq"], "o": p["lq"]}
    r = p["heads"] * -(-p["head_dim"] // 128)
    out = {}
    for name, s in seq.items():
        over = max(0, max(s) + 1 - rows[name] * r) if name in rows else 0
        out[name] = declare(s, over)
    return out
