"""cm_tm_convert_bf's program replayed word by word (cm_tm_convert_bf.asm):
the cycle count, the x rows it loads and the y rows it stores, in order. The
test pins ``walk(p)["cycles"]`` against the emulator; tables.py reads the row
lists. Loaded by path.
"""

from __future__ import annotations

from typing import Any

LANES = 128


def pow2_tile(n: int) -> int:
    """The swap block of an n-channel tile: the smallest power of 2 >= n, at least 8."""
    c2 = 8
    while c2 < n:
        c2 *= 2
    return c2


def geometry(p: Any) -> dict[str, int]:
    """Every count the program reads from a CR."""
    c, h, w, pad = (int(p[n]) for n in ("channels", "h", "w", "pad"))
    pitch = w + pad
    ct = -(-c // LANES)
    nl = c - LANES * (ct - 1)
    return {
        "c": c,
        "h": h,
        "w": w,
        "pad": pad,
        "pitch": pitch,
        "ct": ct,
        "nl": nl,
        "c2l": pow2_tile(nl),
        "nb": -(-((h + 2 * pad) * pitch + pad) // LANES),
        "q0": pad * pitch + pad,
    }


def tiles(g: dict[str, int]) -> list[tuple[int, int, int]]:
    """(n, c2, tb) of every 128-channel tile."""
    out = []
    for t in range(g["ct"]):
        last = t == g["ct"] - 1
        n, c2 = (g["nl"], g["c2l"]) if last else (LANES, LANES)
        out.append((n, c2, t * LANES * g["nb"]))
    return out


class _Run:
    def __init__(self) -> None:
        self.cycles, self.x, self.y = 2, [], []  # the two setup words

    def result(self) -> dict[str, Any]:
        return {"cycles": self.cycles + 1, "x": self.x, "y": self.y}  # + HALT


def _generic(run: _Run, g: dict[str, int], c2: int) -> None:
    """gs_init, the k - 1 swap stages (ws -> ws), the mode branch."""
    nb = g["nb"]
    run.cycles += 2
    m = 1
    while 2 * m < c2:
        runs = c2 // (2 * m)
        run.cycles += 2 + runs * (3 + 4 * m * nb) + 1 + 2
        m *= 2
    run.cycles += 1  # BNE mode


def _x_top(run: _Run, g: dict[str, int], n: int, c2: int, tb: int, last: bool) -> None:
    nb, big_m = g["nb"], c2 // 2 * g["nb"]
    real = (n - c2 // 2) * nb
    run.cycles += 4 + last
    a = tb
    run.x += [a, tb + big_m]
    boff = big_m
    end = tb + real
    while True:
        while True:  # xw0 .. xw3
            run.cycles += 4
            a += 1
            run.x += [a, a + boff]
            if a >= end:
                break
        run.cycles += 1  # BGE a Mend
        if a >= tb + big_m:
            return
        run.cycles += 1  # T
        boff, end = 0, tb + big_m
        run.x.append(a)


def _emit(run: _Run, g: dict[str, int], c2: int, t: int, last: bool) -> None:  # noqa: C901 - mirrors the asm control flow
    ct = g["ct"]
    run.cycles += 4 + last
    r, re, gc, ir = g["q0"], g["q0"] + g["w"] - 1, 0, g["h"]
    yp = t - ct
    while True:  # en0
        run.cycles += 1
        if r < c2:
            break
        run.cycles += 2
        r, re, gc = r - c2, re - c2, gc + c2
        if gc == LANES:
            run.cycles += 1
            gc = 0

    def group() -> None:  # g1, g2, [g3]
        nonlocal r, re, gc
        run.cycles += 2
        r, re, gc = r - c2, re - c2, gc + c2
        if gc == LANES:
            run.cycles += 1
            gc = 0

    while True:  # eok
        run.cycles += 1
        by_row = re < c2
        lim = re if by_row else c2 - 1
        if not by_row:
            run.cycles += 1
        count = lim - r + 1
        run.cycles += count
        for _ in range(count):
            yp += ct
            run.y.append(yp)
        r += count
        if not by_row:
            group()
            continue
        run.cycles += 1  # R2
        if ir == 1:
            return
        re = r + g["pad"] + g["w"] - 1
        r += g["pad"]
        ir -= 1
        run.cycles += 1  # R3
        if r >= c2:
            group()


def _to_tm(g: dict[str, int]) -> dict[str, Any]:
    run = _Run()
    for t, (n, c2, tb) in enumerate(tiles(g)):
        last = t == g["ct"] - 1
        k = c2.bit_length() - 1
        run.cycles += 3 * k + 3 + last  # tile head, the doubling loop, tile_e
        _x_top(run, g, n, c2, tb, last)
        _generic(run, g, c2)
        _emit(run, g, c2, t, last)
        run.cycles += 2  # tdone
    return run.result()


def _pad_copy(run: _Run, g: dict[str, int], t: int, last: bool) -> None:
    h, w, pad, ct = g["h"], g["w"], g["pad"], g["ct"]
    plane = LANES * g["nb"]
    run.cycles += 2 + last + 9
    xp = t
    run.x.append(xp)
    q = g["q0"]  # zh: q0 zero rows (pad > 0)
    run.cycles += q
    run.cycles += 1  # prow
    for i in range(h):
        run.cycles += w
        for _ in range(w):
            xp += ct
            run.x.append(xp)
        q += w
        run.cycles += 1  # X1
        if i == h - 1:
            break
        run.cycles += 1  # X2
        run.cycles += 1 if pad == 0 else pad + 1
        q += pad
    run.cycles += 1  # ptail
    run.cycles += plane - q


def _gather(run: _Run, g: dict[str, int], c2: int) -> None:
    nb = g["nb"]
    if c2 == LANES:
        run.cycles += 4 + (LANES + 1) * nb + 1
    else:
        run.cycles += 3 + c2 * (nb * (LANES // c2) + 3) + 1


def _y_top(run: _Run, g: dict[str, int], n: int, c2: int, tb: int, last: bool) -> None:
    nb, big_m = g["nb"], c2 // 2 * g["nb"]
    real = (n - c2 // 2) * nb
    run.cycles += 4 + last + 4 * real + 1
    for a in range(tb, tb + real):
        run.y += [a, a + big_m]
    half = big_m - real
    if half:
        run.cycles += 1 + 2 * half
        run.y += list(range(tb + real, tb + big_m))


def _to_cm(g: dict[str, int]) -> dict[str, Any]:
    run = _Run()
    for t, (n, c2, tb) in enumerate(tiles(g)):
        last = t == g["ct"] - 1
        k = c2.bit_length() - 1
        run.cycles += 3 * k + 3 + last
        _pad_copy(run, g, t, last)
        _gather(run, g, c2)
        _generic(run, g, c2)
        _y_top(run, g, n, c2, tb, last)
        run.cycles += 2  # tdone
    return run.result()


def walk(p: Any) -> dict[str, Any]:
    """{"cycles", "x", "y"} of one run."""
    g = geometry(p)
    return _to_cm(g) if p["to_cm"] else _to_tm(g)
