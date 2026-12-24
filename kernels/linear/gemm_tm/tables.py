"""gemm_tm's XMEM tables (``[kernel] tables``), per case.

A hook, not ``[tables]``: the walks depend on the VE / AGG split, the seeds
and the layout, so the hook replays the program's row order (gemm_tm.asm)
per region and declares the smallest split ``ipu_harness.table_trace``
accepts for it (as kernels/linear/pointnet_layer/tables.py does):

  w    per token rows 0 .. n_ve in + ct_in r (the last a prefetch past it),
       then R1's row 0 again (tokens + 1 walks); cm: per token tile, 0 ..
  x    per output tile the token's ct_in rows (TS / TE row 0, the reloads),
       the AGG tile's last reload one row past them; gated: ax, after the
       gated pass's writes (row k, then the silu row R twice, per k)
  b    per token rows 0 .. n_ve (R2 row 0, TE the next tile's)
  r    the next tile's row at every TE / TS1 / AS1, R2 the token's first
  y    written in order, the AGG row once per input tile
  gu   rows 0 .. 2 R + 1 (the last two a prefetch past it)
  cm   per window key tile: kmask row kt; per output the weight rows, the
       window's a rows (stride ct_in), yc's row written per input tile, and
       the next output's seed row (bias row, or yc's own row with
       cache_write; the last one past the region)
  cmr  cache_write: yc's next seed row, then this output's store kt_all rows back
  batch  token-major: more tokens; cm: the walk again on the batch's a and yc rows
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


def smallest(rows, size, step_back=0):
    """The smallest declaration of one region of ``size`` rows read as ``rows``
    (its repetitions counted with a ``jump_back`` of at least ``step_back``)."""
    if not rows:
        return {}
    jump_back = step_back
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


def _gated(rows_a, acc):
    """The gated pass: gu reads, ax writes and the silu row."""
    srow = rows_a
    acc["gu"] += [0, 1]
    acc["x"] += [srow, srow]
    for k in range(rows_a):
        acc["gu"] += [2 * (k + 1), 2 * (k + 1) + 1]
        acc["x"] += [k, srow, srow]


def _ve_tile(ot, xb, ct_in, seeds, ptrs, acc):
    """One VE tile: TS1 / TS, the reloads, TE (store, the next seed)."""
    hb, hr = seeds
    if hb and hr:
        acc["r"].append(ptrs["rp"])  # TS1
    if hb or hr:
        acc["x"].append(xb)  # TS
    acc["x"] += [xb + j for j in range(1, ct_in)]
    ptrs["yp"] += 1
    ptrs["rp"] += 1
    acc["y"].append(ptrs["yp"])
    if hb:
        acc["b"].append(ot + 1)
    elif hr:
        acc["r"].append(ptrs["rp"])
    else:
        acc["x"].append(xb)


def _agg_tile(xb, ct_in, seeds, agg, ptrs, acc):
    """AS (runs without an AGG tile too), then the AGG tile's reload words."""
    hb, hr = seeds
    if hb and hr:
        acc["r"].append(ptrs["rp"])
    elif hb or hr:
        acc["x"].append(xb)
    if not agg:
        return
    if hb and hr:
        acc["x"].append(xb)  # AS2
    ptrs["yp"] += 1
    for j in range(1, ct_in + 1):
        acc["x"].append(xb + j)
        acc["y"].append(ptrs["yp"])


def _tm(p, d, acc):
    inp, ct_in, agg = p["in_features"], d["ct_in"], d["agg"]
    n_ve = d["ct_out"] - agg
    r = p["out_features"] - LANES * n_ve
    seeds = hb, hr = p["has_bias"], p["has_residual"]
    walk = n_ve * inp + agg * ct_in * r  # rows 0 .. walk (the last a prefetch)
    ptrs = {"yp": -1, "rp": 0}
    for t in range(p["batch"] * p["tokens"]):
        xb = t * ct_in
        acc["w"] += list(range(walk + 1))  # R1 row 0, then one row a MAC word
        if not (hb or hr):
            acc["x"].append(xb)  # R2
        if hb:
            acc["b"].append(0)
        elif hr:
            acc["r"].append(ptrs["yp"] + 1)
        ptrs["rp"] = ptrs["yp"] + 1
        for ot in range(n_ve):
            _ve_tile(ot, xb, ct_in, seeds, ptrs, acc)
        _agg_tile(xb, ct_in, seeds, agg, ptrs, acc)
    acc["w"].append(0)  # the last R1


def window_tiles(p, d):
    """Per key tile the window touches: (kt, first a row, tokens, first lane)."""
    tokens, k0, ct_in = p["tokens"], p["key_offset"], d["ct_in"]
    s, kt0 = k0 % LANES, k0 // LANES
    tiles, t = [], 0
    for w in range(d["n_kw"]):
        lane = s if w == 0 else 0
        nt = min(LANES - lane, tokens - t)
        tiles.append((kt0 + w, t * ct_in, nt, lane))
        t += nt
    return tiles


def _cm(p, d, acc):
    """Every batch's walk: the first's, on its own a and yc rows."""
    for b in range(p["batch"]):
        walk = {k: [] for k in acc}
        _cm_batch(p, d, walk)
        first = {"x": b * p["tokens"] * d["ct_in"], "y": b * p["out_features"] * d["kt_all"]}
        for k, rows in walk.items():
            acc[k] += [first.get(k, 0) + row for row in rows]


def _cm_batch(p, d, acc):
    out, ct_in, kts = p["out_features"], d["ct_in"], d["kt_all"]
    seed = "b" if p["has_bias"] else ("w" if p["cache_write"] else "n")
    for kt, tb, nt, _lane in window_tiles(p, d):
        acc["kmask"].append(kt)  # H1
        if seed == "n":
            acc["x"].append(tb)  # H3
        elif seed == "b":
            acc["b"].append(0)
        else:
            acc["y"].append(kt)
        acc["x"].append(tb)  # C1
        for o in range(out):
            for it in range(ct_in):
                acc["w"].append(o * ct_in + it)
                acc["x"] += [tb + j * ct_in + it for j in range(1, nt)]
                acc["x"].append(tb + it + 1)  # ML
                acc["y"].append(o * kts + kt)
            if seed == "b":
                acc["b"].append(o + 1)  # C0
            elif seed == "w":
                acc["y"].append((o + 1) * kts + kt)
            acc["x"].append(tb)  # C1'


def _cmr(p, d, acc):
    """cm_out by the token-major row (one token): per output tile the VE walk,
    the staging row T stored and read per output, the seed rows ahead."""
    out, inp, ct_in, kts = p["out_features"], p["in_features"], d["ct_in"], d["kt_all"]
    kt = p["key_offset"] // LANES
    seed = "b" if p["has_bias"] else ("w" if p["cache_write"] else "n")
    acc["kmask"].append(kt)
    acc["w"].append(0)
    acc["x"].append(0)
    for ot in range(d["ct_out"]):
        acc["w"] += list(range(ot * inp + 1, (ot + 1) * inp + 1))
        acc["x"] += list(range(1, ct_in))
        os = range(ot * LANES, min(out, (ot + 1) * LANES))
        acc["kmask"].append(kts)  # TE: the staged tile
        if seed == "b":
            acc["b"].append(os[0])
        elif seed == "w":
            acc["y"].append(os[0] * kts + kt)
        for o in os:
            acc["kmask"].append(kts)
            if seed == "b":
                acc["b"].append(o + 1)
            elif seed == "w":
                acc["y"].append((o + 1) * kts + kt)
            acc["y"].append(o * kts + kt)
        acc["x"].append(0)


def _pitched(p, d, acc):
    """y / r rows t * y_pitch + ot: the token-major walk, rows remapped."""
    ct, pitch = d["ct_out"], d["y_pitch"]
    _tm(p, d, acc)
    for k in ("y", "r"):
        acc[k] = [(v // ct) * pitch + v % ct for v in acc[k]]


def tables(plan):
    p, d = plan.params, plan.derived
    acc = {"x": [], "w": [], "b": [], "r": [], "y": [], "gu": [], "kmask": []}
    tokens = p["batch"] * p["tokens"]
    rows_a = tokens * d["ct_in"]
    if p["gated"]:
        _gated(rows_a, acc)
    if p["cm_out"]:
        (_cmr if d["cmr"] else _cm)(p, d, acc)
    else:
        (_pitched if p["pitched"] else _tm)(p, d, acc)
    sizes = {
        "x": rows_a,
        "w": None,
        "b": d["ct_out"],
        "r": (tokens - 1) * d["y_pitch"] + d["ct_out"],
        "y": (tokens - 1) * d["y_pitch"] + d["ct_out"],
        "gu": 2 * rows_a,
        "kmask": d["kmask_rows"],
    }
    if p["cm_out"]:
        sizes["y"] = p["batch"] * p["out_features"] * d["kt_all"]
        sizes["b"] = p["out_features"]
    w_rows = (
        p["out_features"] * d["ct_in"]
        if p["cm_out"] and not d["cmr"]
        else d["ct_out"] * p["in_features"]
        if p["cm_out"]
        else (d["ct_out"] - d["agg"]) * p["in_features"]
        + d["agg"] * d["ct_in"] * (p["out_features"] - LANES * (d["ct_out"] - d["agg"]))
    )
    sizes["w"] = w_rows
    if p["gated"]:
        sizes["x"] = rows_a + 1  # ax holds the silu row
    names = {
        "x": "ax" if p["gated"] else "x",
        "y": "yc" if p["cm_out"] else ("ys" if p["pitched"] else "y"),
        "w": "w",
        "b": "b" if p["has_bias"] else "no_b",
        "r": ("rs" if p["pitched"] else "r") if p["has_residual"] else "no_r",
        "kmask": "kmask",
        "gu": "gu" if p["gated"] else "no_gu",
    }
    if p["cm_out"]:
        del acc["r"]
    else:
        del acc["kmask"]
    # The one-token append loads the next output's cache row before it stores
    # this one's, T rows back: one walk of the cache, not one an output.
    append_row = d["kt_all"] if p["cm_out"] and p["cache_write"] and d["cmr"] else 0
    return {names[k]: smallest(acc[k], sizes[k], append_row if k == "y" else 0) for k in acc}
