"""conv1d_tm's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the rows an output row reads depend on its step's
clipped tap range (kmin, kend), which the shape grammar cannot say. So the
hook replays the program's reads in its order (conv1d_tm.asm) and declares
what the run must show:

  w  per output row (t, ot): its first weight row ws = ot * k * cin + kmin *
     cin (the prime), then one row per MULT, the last a prefetch one past:
     ws .. ws + ntaps * cin. A step walks the output tiles forward; the next
     step starts the walk again (a repetition, jump_back 0 -- the smallest
     declaration the checker accepts, found as ipu_harness.table_trace splits).
  x  per output row: the step's x rows, then one speculative row past them
     (the row-end word loads before it branches). Every output tile of a step
     re-reads the same window: one repetition reaching back over it.
  y  written once, in order. b: rows 0 .. ct_out (the last row end of a step
     loads one past), re-read every step: whole_run.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(cin, cout, t_in, k, stride, pad):
    """The w and x rows the program reads, in order."""
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    t_out = (t_in + 2 * pad - k) // stride + 1
    w, x = [], []
    for t in range(t_out):
        tlo = t * stride - pad
        kmin, kend = max(0, -tlo), min(k, t_in - tlo)
        first = (tlo + kmin) * ct_in
        nx = (kend - kmin) * ct_in
        for ot in range(ct_out):
            ws = ot * k * cin + kmin * cin
            w.extend(range(ws, ws + (kend - kmin) * cin + 1))
            x.extend(range(first, first + nx + 1))
    return w, x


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


def window(rows, overhead_rows):
    """One repetition reaching back as far as the run does."""
    _, reach = split(rows, max(rows))
    return {"repetitions": 1, "jump_back": reach, "overhead_rows": overhead_rows}


def tables(plan):
    p = plan.params
    cin, cout, t_in, k = p["cin"], p["cout"], p["t_in"], p["k"]
    w, x = walks(cin, cout, t_in, k, p["stride"], p["pad"])
    w_rows = _tiles(cout) * k * cin
    x_rows = t_in * _tiles(cin)
    return {
        "x": window(x, max(0, max(x) - x_rows + 1)),
        "w": smallest(w, max(0, max(w) - w_rows + 1)),
        "b": {"whole_run": True, "overhead_rows": 1},
        "y": {},
    }
