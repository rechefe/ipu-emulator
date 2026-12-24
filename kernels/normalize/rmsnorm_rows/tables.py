"""rmsnorm_rows' XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: both passes walk a group tile-outer (rows
gb + t * T + j, t inner), so the number of restarts and the reach back
depend on the group sizes, which the shape grammar cannot say. The hook
replays the rows the program touches, in its order (rmsnorm_rows.asm), and
splits them as ``ipu_harness.tables`` does.

Per group (first row gb, n tokens; the first group takes the n0 left over):
  x   the header loads (0, 0); P1 loads (1..n-1, j) then (0, j + 1), its
      last word (0, 0) again; P2 loads (1..n-1, j) then (0, j + 1) per tile
      (the last tile's (0, T) is row gb + T, past x only when tokens = 1);
  y   P2 writes (t, j), t inner;
  w   (weight) row 0 in G, then rows 1 .. T, one per tile (row T, past w,
      is the last tile's prefetch);
  work  row 0: inv' written, read, r written, read; row 1: H, written and
      read each token (weight only).
"""


def _split(rows, jump_back):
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


def declare(rows, overhead_rows=0):
    """The smallest declaration covering a walk in ``rows`` order."""
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            return {
                "repetitions": reps,
                "jump_back": jump_back,
                "overhead_rows": overhead_rows,
                "walk": rows,
            }
        jump_back = reach


def _groups(tokens):
    first = tokens - 128 * (-(-tokens // 128) - 1)
    sizes = [first] + [128] * ((tokens - first) // 128)
    start = 0
    for n in sizes:
        yield start, n
        start += n


def _sweep(gb, n, tiles):
    rows = []
    for j in range(tiles):
        rows += [gb + t * tiles + j for t in range(1, n)]
        rows.append(gb + j + 1)
    return rows


def tables(plan):
    p = plan.params
    tokens, tiles, weight = p["tokens"], -(-p["features"] // 128), p["weight"]
    modulate = p.get("modulate", False)
    weight = weight or modulate
    x, y, w, work, consts = [], [], [], [], [0, 1]
    for start, n in _groups(tokens):
        gb = start * tiles
        p1 = _sweep(gb, n, tiles)
        x += [gb, *p1[:-1], gb, *_sweep(gb, n, tiles)]
        y += [gb + t * tiles + j for j in range(tiles) for t in range(n)]
        work += [0] * 4 + ([1] * (2 * n * tiles) if weight else [])
        if modulate:
            w += [0, tiles]  # G: 1 + scale_0, shift_0
            for j in range(tiles):
                w += [tiles + j + 1, j + 1]  # B_{n-1}: shift_{j+1}, C_{n-1}: 1 + scale_{j+1}
            consts.append(0)  # the header puts eps * F back
        elif weight:
            w += list(range(tiles + 1))
    past = max(x) + 1 - tokens * tiles
    out = {
        "x": declare(x, max(0, past)),
        "y": declare(y),
        "work": declare(work),
        "consts": declare(consts),
    }
    if modulate:
        out["ws"] = declare(w, max(0, max(w) + 1 - 2 * tiles))
    elif weight:
        out["w"] = declare(w, 1)
    return out
