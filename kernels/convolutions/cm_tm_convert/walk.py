"""cm_tm_convert's program replayed word by word (cm_tm_convert.asm): the
cycle count, the x rows it loads and the y rows it stores, in order. The
test pins ``walk(p)["cycles"]`` against the emulator; tables.py reads the
row lists. Loaded by path.
"""

from __future__ import annotations

from typing import Any

LANES = 128


def geometry(p: Any) -> dict[str, int]:
    """Every count the program reads from a CR."""
    c, h, w, pad, s = (int(p[n]) for n in ("channels", "h", "w", "pad", "stride"))
    pitch = w + pad
    ho, wo = (h - 1) // s + 1, (w - 1) // s + 1
    q0 = pad * pitch + pad
    return {
        "c": c,
        "h": h,
        "w": w,
        "pad": pad,
        "s": s,
        "pitch": pitch,
        "ho": ho,
        "wo": wo,
        "ct": -(-c // LANES),
        "nb": -(-((h + 2 * pad) * pitch + pad) // LANES),
        "q0": q0,
        "qend": q0 + s * pitch * (ho - 1) + s * (wo - 1),
    }


class _Run:
    """The count and the row lists, as the replay builds them."""

    def __init__(self, cycles: int) -> None:
        self.cycles, self.x, self.y = cycles, [], []

    def result(self) -> dict[str, Any]:
        return {"cycles": self.cycles + 1, "x": self.x, "y": self.y}  # + HALT


def _tm_segments(run: _Run, g: dict[str, int], n: int, tb: int, row: tuple[int, ...]) -> tuple:
    """One output row's segments (cm -> tm); row = (qe, qr, qb, b, y).
    Returns the new (qb, b, y)."""
    s, nb, ct = g["s"], g["nb"], g["ct"]
    qe, qr, qb, b, y = row
    lane = qr - qb
    run.cycles += 1
    while lane >= LANES:  # norm
        run.cycles += 2
        qb, b, lane = qb + LANES, b + 1, lane - LANES
    while True:  # a segment: seg_d, [clamp], seg_b
        d = min(qe - qb, LANES - 1)
        run.cycles += 2 + (qe - qb >= LANES)
        run.x.append(tb + b)
        lane -= s
        while True:  # E2, CL x (n - 2), E1
            lane += s
            run.x.extend(tb + b + k * nb for k in range(1, n))
            run.x.append(tb + b)
            y += ct
            run.y.append(y)
            run.cycles += n
            if lane >= d + 1 - s:
                break
        run.cycles += 1  # BNE l d blk
        if lane == qe - qb:
            return qb, b, y
        run.cycles += 2  # blk, seg
        qb, b, lane = qb + LANES, b + 1, lane + s - LANES


def _to_tm(g: dict[str, int]) -> dict[str, Any]:
    run, c, cs = _Run(2), g["c"], 0
    while cs < c:
        n, tb = min(LANES, c - cs), cs * g["nb"]
        run.cycles += 3 + (cs + LANES >= c)  # tile, seed, [SET bnd], tile_b
        qr, qb, b, y = g["q0"], 0, 0, cs // LANES - g["ct"]
        while True:  # an output row
            qe = qr + g["s"] * (g["wo"] - 1)
            qb, b, y = _tm_segments(run, g, n, tb, (qe, qr, qb, b, y))
            run.cycles += 1  # BEQ qe last
            if qe == g["qend"]:
                break
            run.cycles += 2  # next row
            qr += g["s"] * g["pitch"]
        run.cycles += 2  # tile_end
        cs += LANES
    return run.result()


def _cm_channel(run: _Run, g: dict[str, int], toff: int, yc: int) -> int:
    """One channel (tm -> cm): returns the last y row stored."""
    sp, q, bem, rem = toff, g["q0"] - 1, LANES - 1, g["q0"] + g["w"] - 1
    run.cycles += 2
    run.x.append(sp)

    def store() -> None:
        nonlocal yc, bem
        run.cycles += 2
        yc, bem = yc + 1, bem + LANES
        run.y.append(yc)

    at_gap = True
    while True:
        if at_gap:
            run.cycles += 1
            if q >= bem:
                store()
                continue
        at_gap = False
        end = min(rem, bem)
        run.cycles += (1 if rem < bem else 2) + end - q + 1  # cseg, px, BNE q bem
        run.x.extend(sp + g["ct"] * k for k in range(1, end - q + 1))
        sp += g["ct"] * (end - q)
        q = end
        if q == bem:
            store()
            if q != rem:
                continue
        run.cycles += 1  # BEQ rem last
        if rem == g["qend"]:
            break
        run.cycles += 1
        q, rem, at_gap = q + g["pad"], rem + g["pitch"], True
    while True:  # fin
        run.cycles += 1
        if bem >= LANES * g["nb"]:
            return yc
        store()


def _to_cm(g: dict[str, int]) -> dict[str, Any]:
    run, yc = _Run(4), -1
    for ch in range(g["c"]):
        yc = _cm_channel(run, g, ch // LANES, yc)
        run.cycles += 2  # nextc
        if ch + 1 < g["c"]:
            run.cycles += 1 + ((ch + 1) % LANES == 0)
    return run.result()


def walk(p: Any) -> dict[str, Any]:
    """{"cycles", "x", "y"} of one run."""
    g = geometry(p)
    return _to_cm(g) if p["to_cm"] else _to_tm(g)
