"""splice_lanes' XMEM tables (``[kernel] tables``): each walked once, in order."""


def tables(plan):
    once = {"repetitions": 1, "jump_back": 0}
    return {"a": once, "y": once} | ({"b": once, "masks": once} if plan.params["join"] else {})
