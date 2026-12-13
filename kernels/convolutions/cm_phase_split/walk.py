"""cm_phase_split's program replayed word by word (cm_phase_split.asm): the
cycle count. The test pins ``walk(p)`` against the emulator. Loaded by path.
"""

from __future__ import annotations

from typing import Any

LANES = 128


def geometry(p: Any) -> dict[str, int]:
    """The counts the program reads from its CRs (kernel.toml [derived])."""
    c, h, w = (int(p[n]) for n in ("channels", "h", "w"))
    pitch = w + 1
    nb = -(-((h + 2) * pitch + 1) // LANES)
    ho, wo = h // 2, w // 2
    q = wo + 1
    return {
        "c": c,
        "nb": nb,
        "q": q,
        "nbq": -(-((ho + 2) * q + 1) // LANES),
        "nz": -(-c * nb // 2),
        "segments": 2 + (q < LANES),
    }


def walk(p: Any) -> int:
    """Cycles (words executed, HALT included)."""
    g = geometry(p)
    q, s, nbq = g["q"], g["segments"], g["nbq"]
    cyc = 5 + 4 * g["nz"]  # pass 1: setup, 4 words a Z row pair
    cyc += 2  # the y row
    q2 = (q - 1) % LANES
    for phase in range(4):
        cyc += (1, 2, 2, 2)[phase] + 1  # the phase's start, the channel count
        dq = -(-q // LANES)
        lane = (128 * dq - q, 128 * dq - q, 127, 0)[phase]
        for _c in range(g["c"]):
            cyc += 2  # CH
            ln, rem = lane, 0
            for b in range(nbq):
                cyc += 5 + (s - 1)  # the block
                if b == nbq - 1:
                    break
                rem += LANES
                cyc += 1  # E0
                while rem >= q:
                    rem -= q
                    ln += q2
                    cyc += 2  # E1, E2
                    if ln >= LANES:
                        ln -= LANES
                        cyc += 1  # E3
                    cyc += 1  # E0
            cyc += 2 + 1  # CE, CK
            lane = lane + 64 * (g["nb"] % 2)
            if lane >= LANES:
                lane -= LANES
                cyc += 1
    return cyc + 1  # HALT
