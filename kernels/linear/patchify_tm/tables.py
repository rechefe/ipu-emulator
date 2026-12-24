"""patchify_tm's XMEM tables (``[kernel] tables``), per case.

The hook replays the program's rows in its order (patchify_tm.asm) and
declares the smallest split ``ipu_harness.table_trace`` accepts (the same
rule as kernels/linear/gemm_tm/tables.py):

  img      per token k0, k0 + 1 (the first segment), then per kernel row
           ky the next segment's two rows k0 + (ky + 1) rw (+ 1): the last
           pair is a prefetch nothing reads (past the image at the bottom).
  masks    rows 0 .. P - 1 a token.
  patches  per segment its row (A), and the next row after a crossing (B);
           an exact end writes the next token's first row early (the last
           token's: one row past the region).
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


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
    """The img, masks and patches rows the program touches, in its order."""
    pa, seg = p["patch"], p["patch"] * p["channels"]
    rw, ct = _tiles(p["width"] * p["channels"]), _tiles(pa * seg)
    gh, gw = p["height"] // pa, p["width"] // pa
    img, masks, out = [], [], []
    for t in range(gh * gw):
        py, px = divmod(t, gw)
        k0 = py * pa * rw + px * seg // LANES
        img += [k0, k0 + 1]
        masks += list(range(pa))
        yp, s = t * ct, 0
        for ky in range(pa):
            img += [k0 + (ky + 1) * rw, k0 + (ky + 1) * rw + 1]
            out.append(yp)
            if s + seg >= LANES:
                yp += 1
                out.append(yp)
                s += seg - LANES
            else:
                s += seg
    sizes = {"img": p["height"] * rw, "masks": pa, "patches": gh * gw * ct}
    return {"img": img, "masks": masks, "patches": out}, sizes


def tables(plan):
    rows, sizes = walks(plan.params)
    return {k: smallest(rows[k], sizes[k]) for k in rows}
