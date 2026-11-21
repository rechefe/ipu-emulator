"""groupnorm_mish's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: nbuf's walks depend on ``film`` (a bool, which the
shape grammar cannot read), and a 1- to 3-row last block changes what counts
as a restart. So the hook replays the rows the program touches, in its order,
and splits them as ``ipu_harness.tables`` does: a repetition starts at a
backward jump larger than ``jump_back``, and ``jump_back`` is the smallest
value covering every repetition's reach below its highest row.

The program's order (see groupnorm_mish.asm), per 128-channel block of ``nb``
rows from ``base``:
  nbuf   S3 writes rows 0 .. channels - 1. Then per block: Z1 reads base ..
         base + nb (its prime and a prefetch per row; film) or Z1 with the z
         store (no film) reads base, then per row base + i + 1 and writes
         base + i; Z2 (film only) does the same; Y reads base .. base + nb.
  work   per block: Z1 writes 0 .. nb - 1; T reads 0, then per row reads i + 1
         and writes i; Y reads 0 .. nb.
x is walked twice (stats, normalize), each walk prefetching one row past it;
the per-block rows (gamma, beta; scale and bias only with film, so only then
declared) are read in place; aux is live all run.
"""

LANES = 128


def _blocks(channels):
    return [(base, min(LANES, channels - base)) for base in range(0, channels, LANES)]


def _walk(base, nb):
    """A prime read, then per row: read the next row, write this one."""
    rows = [base]
    for i in range(nb):
        rows += [base + i + 1, base + i]
    return rows


def _nbuf_rows(channels, film):
    rows = list(range(channels))
    for base, nb in _blocks(channels):
        if film:
            rows += list(range(base, base + nb + 1))  # Z1
        rows += _walk(base, nb)  # Z2, or Z1 storing z
        rows += list(range(base, base + nb + 1))  # Y
    return rows


def _work_rows(channels):
    rows = []
    for _, nb in _blocks(channels):
        rows += list(range(nb))  # Z1
        rows += _walk(0, nb)  # T
        rows += list(range(nb + 1))  # Y
    return rows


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


def _declare(rows, overhead_rows):
    jump_back = 0
    while True:
        reps, reach = _split(rows, jump_back)
        if reach <= jump_back:
            return {"repetitions": reps, "jump_back": jump_back, "overhead_rows": overhead_rows}
        jump_back += 1


def tables(plan):
    channels = plan.params["channels"]
    film = bool(plan.params["film"])
    out = {
        "x": {"repetitions": 2, "overhead_rows": 1},
        "y": {},
        "gamma": {},
        "beta": {},
        "aux": {"whole_run": True},
        "nbuf": _declare(_nbuf_rows(channels, film), 1),
        "work": _declare(_work_rows(channels), int(channels >= LANES)),
    }
    if film:  # without film the program never reads them
        out |= {"scale": {}, "bias": {}}
    return out
