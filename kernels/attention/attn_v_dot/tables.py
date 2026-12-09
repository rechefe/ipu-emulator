"""attn_v_dot's XMEM tables (``[kernel] tables``), per case: the rows the
program touches in its order (attn_v_dot.asm), split as ``ipu_harness.tables``
does (attn_softmax_tm/tables.py's ``declare``).

Pass 1, per query i and O tile j: V row j, e row (i, 0), per key s V row
(s + 1) ct + j (past v after the last key), per tile the next e row (past e
after the last query's last), the staging row i ct + j (once or twice).
Pass 2: rv row 0, staging rows 0 .. lq ct (one past), per 128 queries the
next rv row (one past), o rows in order.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "attn_tm_tables_split_vdot",
    Path(__file__).resolve().parent.parent / "attn_softmax_tm" / "tables.py",
)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
declare = _split.declare


def walk(p):
    lq, lk, ct = p["lq"], p["lk"], p["head_dim"] // 128
    t, nbr = -(-lk // 128), -(-lq // 128)
    e_rows, v_rows, st_rows = [], [], []
    for i in range(lq):
        eb = (i // 2) * 2 * t + i % 2
        for j in range(ct):
            v_rows.append(j)
            e_rows.append(eb)
            v_rows += [(s + 1) * ct + j for s in range(lk)]
            e_rows += [eb + 2 * (kt + 1) for kt in range(t)]
            st_rows.append(i * ct + j)
    st_rows += list(range(lq * ct + 1))
    rv_rows = list(range(nbr + 1))
    return e_rows, v_rows, st_rows, rv_rows, list(range(lq * ct))


def tables(plan):
    e_rows, v_rows, st_rows, rv_rows, o_rows = walk(plan.params)
    ct = plan.params["head_dim"] // 128
    return {
        "e": declare(e_rows, 2),
        "v": declare(v_rows, ct),
        "st": declare(st_rows, 1),
        "rv": declare(rv_rows, 1),
        "o": declare(o_rows),
    }
