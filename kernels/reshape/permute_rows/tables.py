"""permute_rows' XMEM tables (``[kernel] tables``), per case.

``y`` is written once, in order. ``x`` is walked as the loops step: one
traversal of it keeps every row back to the walk's farthest reach, more
traversals keep fewer. The declaration keeps the fewest rows that
:data:`TRAVERSALS` traversals allow: an unfold of 2 x 2 patches walks the
map four times, always forward; its fold gathers each pixel row from four
places, once. The rows before the first block (``start``) are walked first.
"""

#: Times x may be streamed, at most, to keep fewer of its rows in the banks.
TRAVERSALS = 4


def _walk(p):
    """The first row of every block of x, in the order read."""
    starts = [int(p["start"])]
    for i in range(4):
        n, s = int(p[f"n{i}"]), int(p[f"s{i}"])
        starts = [at + k * s for at in starts for k in range(n)]
    return starts


def _split(starts, rows, jump_back):
    """(repetitions, largest reach) as ipu_harness.table_trace.split counts them."""
    repetitions, reach = 1, 0
    previous = high = starts[0] + rows - 1
    for at in starts[1:]:
        if previous - at > jump_back:
            repetitions, high = repetitions + 1, at
        reach = max(reach, high - at)
        previous = at + rows - 1
        high = max(high, previous)
    return repetitions, reach


def tables(plan):
    starts, rows = _walk(plan.params), int(plan.params["rows"])
    ends = [at + rows - 1 for at in starts]
    jumps = sorted({0} | {a - b for a, b in zip(ends, starts[1:], strict=False) if a > b})
    for jump_back in jumps:  # the last one: no jump starts a traversal
        repetitions, reach = _split(starts, rows, jump_back)
        if repetitions <= TRAVERSALS:
            break
    while reach > jump_back:  # a reach past it is declared too, and joins traversals
        jump_back = reach
        repetitions, reach = _split(starts, rows, jump_back)
    return {
        "x": {"repetitions": repetitions, "jump_back": jump_back},
        "y": {"repetitions": 1, "jump_back": 0},
    }
