"""gather_rows's XMEM tables (``[kernel] tables``), per case.

The hook replays the program's rows in its order (gather_rows.asm) and
declares the smallest split ``ipu_harness.table_trace`` accepts (the rule of
kernels/linear/gemm_tm/tables.py):

  gather       table: rows idx_i ct .. + ct - 1 in index order; y: 0 .. count ct - 1.
  scatter      x: 0 .. count ct - 1; out: rows idx_i ct .. + ct - 1.
  scatter-add  x: 0 .. count ct, the last a prefetch nothing reads (one row
               past the region); out: each row read, then written.
"""

LANES = 128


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


def smallest(rows, size):
    """The smallest declaration of one region of ``size`` rows read as ``rows``."""
    jump_back = 0
    while True:
        reps, reach = split(rows, jump_back)
        if reach <= jump_back:
            break
        jump_back = reach
    decl = {"walk": rows}
    if reps > 1:
        decl["repetitions"] = reps
    if jump_back:
        decl["jump_back"] = jump_back
    if max(rows) >= size:
        decl["overhead_rows"] = max(rows) - size + 1
    return decl


def walks(p):
    """The rows of each region the program touches, in its order, and the sizes."""
    ct = -(-p["dim"] // LANES)
    n = p["count"]
    idx = [p[f"i{k}"] for k in range(n)]
    indexed = [v * ct + j for v in idx for j in range(ct)]
    seq = list(range(n * ct))
    if not p["scatter"]:
        return {"table": indexed, "y": seq}, {"table": p["vocab"] * ct, "y": n * ct}
    sizes = {"x": n * ct, "out": p["vocab"] * ct}
    if not p["accumulate"]:
        return {"x": seq, "out": indexed}, sizes
    return {"x": [*seq, n * ct], "out": [r for r in indexed for _ in (0, 1)]}, sizes


def tables(plan):
    rows, sizes = walks(plan.params)
    return {k: smallest(rows[k], sizes[k]) for k in rows}
