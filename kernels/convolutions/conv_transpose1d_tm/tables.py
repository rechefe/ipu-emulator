"""conv_transpose1d_tm's XMEM tables (``[kernel] tables``), per case.

As conv1d_tm's hook (the same program shape): replay the w and x reads in
the program's order. Output step j (parity p = j % 2, tlo = j // 2 - 1 + p)
reads, per output tile ot, weight rows ws .. ws + ntaps * cin (ws = p *
ct_out * 2 * cin + ot * 2 * cin + kmin * cin; the last a prefetch) and its
x rows plus one speculative row. w: the smallest jump_back the split accepts
(each parity change and each new even step restarts the walk). x: one
repetition reaching back over the window. b: whole_run, one row of overhead
(the last row end of a step loads one past). y: written once, in order.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(cin, cout, t_in):
    """The w and x rows the program reads, in order."""
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    par = ct_out * 2 * cin
    w, x = [], []
    for j in range(2 * t_in):
        p = j % 2
        tlo = j // 2 - 1 + p
        kmin, kend = max(0, -tlo), min(2, t_in - tlo)
        first = (tlo + kmin) * ct_in
        nx = (kend - kmin) * ct_in
        for ot in range(ct_out):
            ws = p * par + ot * 2 * cin + kmin * cin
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


def tables(plan):
    p = plan.params
    cin, cout, t_in = p["cin"], p["cout"], p["t_in"]
    w, x = walks(cin, cout, t_in)
    w_over = max(0, max(w) - 4 * _tiles(cout) * cin + 1)
    x_over = max(0, max(x) - t_in * _tiles(cin) + 1)
    jump_back = 0
    while True:
        reps, reach = split(w, jump_back)
        if reach <= jump_back:
            break
        jump_back = reach
    _, x_reach = split(x, max(x))
    return {
        "x": {"repetitions": 1, "jump_back": x_reach, "overhead_rows": x_over},
        "w": {"repetitions": reps, "jump_back": jump_back, "overhead_rows": w_over, "walk": w},
        "b": {"whole_run": True, "overhead_rows": 1},
        "y": {},
    }
