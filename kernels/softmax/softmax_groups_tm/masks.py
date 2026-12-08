"""softmax_groups_tm's R_MASK rows (``[scratch.masks] bytes``), loaded by path.

Row 0, slots of 128 bits (bit i = lane i, little-endian), 16 B each:
  G >= 17 (AGG path, n = 128 // G groups): slot g = lanes g G .. g G + G - 1
          (g < n), slot 7 every lane.
  G = 8, 16 (XOR path): slots 0 / 1, 2 / 3, 4 / 5 = lanes whose bit s = 1,
          2, 4 is clear / set, slot 6 every lane.
  other G (SEG path): slots 0 / 1, 2 / 3, 4 / 5 = lanes i whose i + s /
          i - s is in i's group (s = 1, 2, 4); a lane past n G is a group of
          its own; slot 6 every lane.
Row 1 (XOR / SEG): slots 0 / 1 for s = 8, slot 6 every lane.
The rest of each row is 0.
"""

from __future__ import annotations

LANES = 128
ALL = (1 << LANES) - 1


def _slot(lanes) -> bytes:
    v = 0
    for i in lanes:
        v |= 1 << i
    return v.to_bytes(16, "little")


def _bit(s: int, value: int) -> bytes:
    return _slot(i for i in range(LANES) if bool(i & s) == bool(value))


def _same(g: int, s: int) -> bytes:
    """Lanes i whose i + s is in i's group (s < 0: i - s)."""
    n = LANES // g

    def grp(i: int) -> int:
        return i // g if i < n * g else LANES + i  # a lane past n G: alone

    return _slot(i for i in range(LANES) if 0 <= i + s < LANES and grp(i + s) == grp(i))


def mask_rows(plan) -> bytes:
    g = plan.params["group"]
    row_bytes = 512  # FP32 rows (the kernel is FP32 only)
    slots = [bytes(16)] * 8
    if g < 17 and g not in (8, 16):
        for k, s in enumerate((1, 2, 4)):
            slots[2 * k], slots[2 * k + 1] = _same(g, s), _same(g, -s)
        slots[6] = ALL.to_bytes(16, "little")
        second = [bytes(16)] * 8
        second[0], second[1], second[6] = _same(g, 8), _same(g, -8), ALL.to_bytes(16, "little")
        rows = [slots, second]
    elif g >= 17:
        for k in range(LANES // g):
            slots[k] = _slot(range(k * g, (k + 1) * g))
        slots[7] = ALL.to_bytes(16, "little")
        rows = [slots, [bytes(16)] * 8]
    else:
        for k, s in enumerate((1, 2, 4)):
            slots[2 * k], slots[2 * k + 1] = _bit(s, 0), _bit(s, 1)
        slots[6] = ALL.to_bytes(16, "little")
        second = [bytes(16)] * 8
        second[0], second[1], second[6] = _bit(8, 0), _bit(8, 1), ALL.to_bytes(16, "little")
        rows = [slots, second]
    out = b""
    for r in rows:
        body = b"".join(r)
        out += body + bytes(row_bytes - len(body))
    return out
