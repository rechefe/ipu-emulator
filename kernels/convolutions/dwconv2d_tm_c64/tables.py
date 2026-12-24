"""dwconv2d_tm_c64's XMEM tables (``[kernel] tables``), per case: the program's
reads replayed in its order (dwconv2d_tm_c64.asm), each table declared with
the smallest consistent ``jump_back`` (as ``ipu_harness.table_trace`` splits).

  wb  row 0 (the bias), then per pair: an E pair's block row, one row per
      window (the last a prefetch one past the pair's kernel rows), the ST
      reload of the block row.
  x   per pair and kernel row in range its n x rows, then one speculative
      row (the next kernel row's first).
  y   one row per pair, in order.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "dwconv2d_tm_c64_pack", Path(__file__).with_name("pack.py")
)
_pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pack)


def walks(p):
    """The x, wb and y rows the program touches, in its order."""
    h_in, kh, sh, ph = p["h_in"], p["kh"], p["sh"], p["ph"]
    g = _pack.geometry(p)
    w2, kwu, blk = g["w2"], g["kwu"], kh * g["kwu"]
    h_out = (h_in + 2 * ph - kh) // sh + 1
    x, w, y = [], [0], []
    for ho in range(h_out):
        hlo = ho * sh - ph
        khmin, khend = max(0, -hlo), min(kh, h_in - hlo)
        wpi = 1 + khmin * kwu - blk
        for jj, q in enumerate(g["pairs"]):
            if q["e"]:
                wpi += blk
                w.append(wpi)
            first = (hlo + khmin) * w2 + q["pr"] + q["lo"]
            for s in range(khend - khmin):
                x.extend(range(first + s * w2, first + s * w2 + q["n"]))
            x.append(first + (khend - khmin) * w2)
            w.extend(range(wpi + 1, wpi + 1 + (khend - khmin) * kwu))
            w.append(wpi)
            y.append(ho * g["groups"] + jj)
    return x, w, y


def split(rows, jump_back):
    """(repetitions, largest reach) as ipu_harness.table_trace.split counts them."""
    reps, reach = 1, 0
    previous = high = rows[0]
    for row in rows:
        if previous - row > jump_back:
            reps, high = reps + 1, row
        previous = row
        high = max(high, row)
        reach = max(reach, high - row)
    return reps, reach


def smallest(rows, overhead_rows=0):
    """The smallest jump_back whose split reaches back no further than it."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": overhead_rows,
                "walk": rows,
            }
        jump_back = reach


def tables(plan):
    p = plan.params
    x, w, y = walks(p)
    x_rows = p["h_in"] * ((p["w_in"] + 1) // 2)
    return {
        "x": smallest(x, max(0, max(x) - x_rows + 1)),
        "wb": smallest(w),
        "y": smallest(y),
    }
