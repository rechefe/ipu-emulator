"""softmax_groups_tm's [tables]: per batch of `cap` tiles the max (or
first level) and the exp pass walk x (the exp pass jumps back to the
batch's first tile), the exp pass writes e into y, the sum pass and the norm
pass walk y again (the norm reads tile j + 1 before it writes tile j: a
reach back of 1). Every pass prefetches one row past its batch
(overhead_rows). lv (the butterfly levels), stat (the AGG rows) and masks
are small working buffers rewritten and reread throughout the run."""


def tables(plan):
    p, d = plan.params, plan.derived
    batches = -(-d["tiles"] // d["cap"])
    x, y = ("xt", "yt") if p["tile_packed"] else ("x", "y")
    once = min(d["tiles"], d["cap"])  # back over a batch and its prefetched row
    out = {
        x: {"repetitions": 1 + batches, "once_jump_back": once, "overhead_rows": 1},
        y: {
            "repetitions": 1 + 2 * batches,
            "jump_back": 1,
            "once_jump_back": once,
            "overhead_rows": 1,
        },
        "masks": {"whole_run": True},
        "ones": {},
    }
    if p["group"] <= 16:
        out["lv"] = {"whole_run": True, "overhead_rows": 1}
    else:
        out["stat"] = {"whole_run": True}
    return out
