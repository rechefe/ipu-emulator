"""regroup_rows' XMEM tables (``[kernel] tables``): x and y once, in order; the
windows once a full row, from slot 0's (the last row may use fewer), the row of
zeros before them first; a join
loads the row after x's last (and does not use it)."""


def tables(plan):
    p, d = plan.params, plan.derived
    once = {"repetitions": 1, "jump_back": 0}
    if not p["join"]:
        return {"x_full": once, "y_rows": once}
    return {
        "x_rows": once | {"overhead_rows": 1},
        "y_full": once,
        "window": {"repetitions": d["full"], "jump_back": 0},
    }
