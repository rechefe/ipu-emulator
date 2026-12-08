"""se_cm's XMEM tables (``[kernel] tables``), per case (se_cm.asm). Every
walk only moves forward, so each table is one repetition, no jump back.

  pool  x: the row stream 0 .. C nb (the last a prefetch: one overhead row);
        inv: row 0; p: one row a tile.
  fold  z: row 0 (and 1 when C > 128); e: row 0 then 1 or 2; ws: rows 0
        (and 1); wb, wbs: 0 .. 2 cout.
"""


def tables(plan):
    def once(overhead=0):
        return {"repetitions": 1, "jump_back": 0, "overhead_rows": overhead}

    if plan.params["fold"]:
        return {name: once() for name in ("z", "e", "ws", "wb", "wbs")}
    return {"x": once(1), "inv": once(), "p": once()}
