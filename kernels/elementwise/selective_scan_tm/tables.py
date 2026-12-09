"""selective_scan_tm's [tables]: phase 1 walks x / dt / work once; every
(token, tile) block then walks a2 and the state rows of its tile (stride
ct): a2 once (the last prefetch ct rows past it), the written state twice
(the h pass, which reads row n + 1 before it stores row n in place, and the
y pass). Token 0 from h = 0 walks the state once a tile when it stores h(0)."""


def tables(plan):
    p = plan.params
    ct = -(-p["channels"] // 128)
    tokens, carry_in = p["tokens"], p["carry_in"]
    rows = tokens * ct
    blocks = rows if carry_in else rows - ct
    store0 = not carry_in and (p["carry_out"] or tokens > 1)

    def walks(n):
        return {"repetitions": n} if n > 1 else {}

    out = {
        "x": walks(2 if rows > 1 else 1),
        "dt": {"overhead_rows": 1},
        "bc": {},
        "d": walks(tokens if ct > 1 else 1),
        "y": {},
        "work": {"jump_back": 2 * rows + (1 if blocks else 0)},
    }
    if blocks:
        out["a2"] = {**walks(blocks), "overhead_rows": ct}
    if carry_in:
        out["h"] = walks(ct)
    state = ct * store0 + 2 * blocks
    if state:
        jump = {"jump_back": ct} if tokens > 1 else {}  # tokens 1 .. read the state they write
        out["h_out" if p["carry_out"] else "hs"] = {**walks(state), **jump}
    return out
