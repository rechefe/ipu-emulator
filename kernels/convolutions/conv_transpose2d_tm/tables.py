"""conv_transpose2d_tm's XMEM tables (``[kernel] tables``), per case.

Replay the program's reads. Per input row y, per run r (dy, dx, ot), per
input pixel x: weight rows r cin + 1 .. r cin + cin (the last a prefetch of
the next run's first) then r cin again (the store word's rewind); x rows
(y w_in + x) ct_in .. + ct_in - 1. w: the smallest jump_back the split
accepts (a new input row restarts the walk). x: one repetition reaching back
over an input row. b: whole_run, one row of overhead (the last run end of an
input row loads one past); w one row (the prefetch past the last run).
y: one repetition reaching back over an output pixel row: a run's pixels step
k ct_out rows, and the next run (dx + 1, or the next dy's first) restarts
beside the first.
"""

LANES = 128


def _tiles(n):
    return -(-n // LANES)


def walks(cin, cout, h_in, w_in, k):
    """The w, x and y rows the program reads and writes, in order."""
    ct_in, ct_out = _tiles(cin), _tiles(cout)
    runs = k * k * ct_out
    w, x, y = [], [], []
    for yi in range(h_in):
        w.append(0)
        for r in range(runs):
            ws = r * cin
            for px in range(w_in):
                w.extend(range(ws + 1, ws + cin + 1))
                w.append(ws)
                xb = (yi * w_in + px) * ct_in
                x.extend(range(xb, xb + ct_in))
                dy, dx, ot = r // (k * ct_out), r // ct_out % k, r % ct_out
                y.append(((k * yi + dy) * k * w_in + k * px + dx) * ct_out + ot)
            w.append(ws + cin)
    return w, x, y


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
    cin, cout, h_in, w_in, k = (p[n] for n in ("cin", "cout", "h_in", "w_in", "k"))
    w, x, y = walks(cin, cout, h_in, w_in, k)
    w_over = max(0, max(w) - k * k * _tiles(cout) * cin + 1)
    jump_back = 0
    while True:
        reps, reach = split(w, jump_back)
        if reach <= jump_back:
            break
        jump_back = reach
    _, x_reach = split(x, max(x))
    _, y_reach = split(y, max(y))
    return {
        "x": {"repetitions": 1, "jump_back": x_reach},
        "w": {"repetitions": reps, "jump_back": jump_back, "overhead_rows": w_over, "walk": w},
        "b": {"whole_run": True, "overhead_rows": 1},
        "y": {"repetitions": 1, "jump_back": y_reach},
    }
