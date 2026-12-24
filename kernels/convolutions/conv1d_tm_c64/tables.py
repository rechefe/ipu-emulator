"""conv1d_tm_c64's XMEM tables (``[kernel] tables``), per case.

A hook, as conv1d_tm's: the rows a pair reads depend on its clipped union
tap range (kmin, kend). The hook replays the program's reads in its order
(conv1d_tm_c64.asm):

  w   per pair: its first weight row ws = kmin * cin (the prime), then one
      row per MULT, the last a prefetch one past: ws .. ws + ntaps * cin.
  x   per pair: its x rows, then one speculative row past them. An odd
      t_out's last pair stops at its lower step's window (xend).
  pb  per pair: stored, then reloaded (row 0).
  y   written once, in order. b: row 0, once. lanes: the R_MASK image, once.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(cin, t_in, k, stride, pad):
    """The w and x rows the program reads, in order, and the pair count."""
    ct_in, ku = _tiles(cin), k + stride
    t_out = (t_in + 2 * pad - k) // stride + 1
    w, x = [], []
    npairs = (t_out + 1) // 2
    xend = min(t_in, (t_out - 1) * stride - pad + k) if t_out % 2 else t_in
    for p in range(npairs):
        tlo = 2 * p * stride - pad
        kmin, kend = max(0, -tlo), min(ku, xend - tlo)
        first = (tlo + kmin) * ct_in
        ws = kmin * cin
        w.extend(range(ws, ws + (kend - kmin) * cin + 1))
        x.extend(range(first, first + (kend - kmin) * ct_in + 1))
    return w, x, npairs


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


def window(rows, overhead_rows):
    """One repetition reaching back as far as the run does."""
    _, reach = split(rows, max(rows))
    return {"repetitions": 1, "jump_back": reach, "overhead_rows": overhead_rows}


def tables(plan):
    p = plan.params
    cin, t_in, k, stride = p["cin"], p["t_in"], p["k"], p["stride"]
    w, x, _ = walks(cin, t_in, k, stride, p["pad"])
    w_rows = (k + stride) * cin
    x_rows = t_in * _tiles(cin)
    return {
        "x": window(x, max(0, max(x) - x_rows + 1)),
        "w": smallest(w, max(0, max(w) - w_rows + 1)),
        "b": smallest([0]),
        "pb": smallest([0]),
        "lanes": smallest([0]),
        "y": {},
    }
