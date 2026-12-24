"""pointnet_layer's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: x's and y's walks interleave the tiles with the
channels in ways whose reach the shape grammar cannot say, so the hook
replays the program's row order (pointnet_layer.asm) and declares the
smallest split ``ipu_harness.table_trace`` accepts for it:

  x   per output channel: row (0, 0); then per tile t the MAC walk t + tiles,
      .., t + cin * tiles (the last a prefetch past x), and the next tile's
      first row t + 1 (the bias word; past the last tile it reads row tiles).
  y   pass 1 writes the rows in order; per tile pass 2 reads its column
      (c[0] .. one row past it), pass 3 reads it again from c[0] and writes
      y[o] over c[o] one channel behind.
  wb  rows 0 .. 2 cout, the last a load past the end before the exit test.
  gb  per tile, rows 0 .. ceil(cout / 64) - 1.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def x_rows(cin, cout, tiles):
    rows = []
    for _ in range(cout):
        rows.append(0)
        for t in range(tiles):
            rows.extend(t + i * tiles for i in range(1, cin + 1))
            rows.append(t + 1)
    return rows


def y_rows(cout, tiles):
    rows = list(range(cout * tiles))
    for t in range(tiles):
        rows.extend(t + k * tiles for k in range(cout + 1))  # pass 2, its prefetch past
        rows.append(t)  # pass 3: c[0]
        rows.append(t + tiles)  # A_0 prefetches c[1]
        for j in range(cout - 1):
            rows.append(t + (j + 2) * tiles)  # A_{j+1} prefetches c[j+2]
            rows.append(t + j * tiles)  # C_j writes y[j]
        rows.append(t + (cout - 1) * tiles)  # the tail writes y[cout - 1]
    return rows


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


def smallest(rows, overhead_rows):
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
    cin, cout = p["cin"], p["cout"]
    tiles = _tiles(p["points"])
    blocks = -(-cout // 64)
    return {
        "x": smallest(x_rows(cin, cout, tiles), tiles),
        "wb": {"overhead_rows": 1},
        "gb": smallest(list(range(blocks)) * tiles, 0),
        "y": smallest(y_rows(cout, tiles), tiles),
        "tmp": {},
        "inv_c": {},
        "eps_c": {},
    }
