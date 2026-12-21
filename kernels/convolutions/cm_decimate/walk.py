"""cm_decimate's program replayed word by word (cm_decimate.asm): the cycle
count and the x rows it loads and the y rows it stores, in order. The test pins
``walk(p)["cycles"]`` against the emulator; tables.py reads the row lists.
Loaded by path.
"""

from __future__ import annotations

from typing import Any

LANES = 128


def geometry(p: Any) -> dict[str, int]:
    """Every count the program reads from a CR (kernel.toml [derived])."""
    c, h, w, pad = (int(p[n]) for n in ("channels", "h", "w", "pad"))
    po = int(p["pad_out"])
    pitch = w + pad
    ho, wo = (h + 1) // 2, (w + 1) // 2
    pito = wo + po
    nb = -(-((h + 2 * pad) * pitch + pad) // LANES)
    nbo = -(-((ho + 2 * po) * pito + po) // LANES)
    par = (pad * pitch + pad) % 2
    return {
        "c": c,
        "pitch": pitch,
        "nb": nb,
        "ho": ho,
        "wo": wo,
        "pito": pito,
        "nbo": nbo,
        "par": par,
        "c0": (pad * pitch + pad - par) // 2,
        "nz": -(-c * nb // 2),
        "s0": po * pito + po,
        "cs": nbo * LANES - ho * pito,
        "cz": nb * LANES // 2 - ho * pitch,
    }


def walk(p: Any) -> dict[str, Any]:
    """Cycles (words executed, HALT included) and the x / y rows in order."""
    g = geometry(p)
    nz, ho, wo, c = g["nz"], g["ho"], g["wo"], g["c"]
    cyc = 3 + 4  # setup, prime
    x = [0, 1, 2, 3]
    for z in range(nz):  # pass 1: two words a Z block
        x += [2 * z + 4, 2 * z + 5]
        cyc += 2
    cyc += 4 + (1 if g["par"] else 0)  # init (+ the odd body's jump)
    y: list[int] = []
    s, zo, yb = g["s0"], g["c0"], -1

    def carry() -> int:  # CEk / CEc, until zo < 128
        nonlocal zo
        n = 1
        while zo >= LANES:
            zo -= LANES
            n += 2
        return n

    cyc += carry() + 1  # CE3 from init
    for _ in range(c):
        for _io in range(ho):
            cyc += 1  # W1
            if zo >= LANES:
                zo -= LANES
                cyc += 1  # CY
            cyc += 1  # W2
            while s >= LANES:  # FL, FZ
                yb += 1
                y.append(yb)
                s -= LANES
                cyc += 2
            cyc += 1  # W3
            zo += g["pitch"] % LANES
            if s > LANES - wo:  # SP, SB
                yb += 1
                y.append(yb)
                s += g["pito"] - LANES
                cyc += 2
                last_spill = True
            else:
                s += g["pito"]
                cyc += 1  # W4
                last_spill = False
        cyc += (1 if last_spill else 0) + 1  # SJ, CE1
        s += g["cs"]
        zo += g["cz"]
        cyc += carry() + 1  # CEk.., CE3
    cyc += 1  # FIN
    s -= g["s0"]
    while s >= LANES:  # FN1, FN2
        yb += 1
        y.append(yb)
        s -= LANES
        cyc += 2
    return {"cycles": cyc + 1, "x": x, "y": y}  # + HALT
