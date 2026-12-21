"""patchify_tm's mask table (``[scratch.masks] bytes``)."""

from typing import Any

LANES = 128
ROW_BYTES = 512  # one FP32 XMEM row


def _slot(lo: int, hi: int) -> bytes:
    """One 128-bit R_MASK slot keeping lanes lo .. hi - 1 (bit i = lane i)."""
    bits = sum(1 << lane for lane in range(lo, hi))
    return bits.to_bytes(LANES // 8, "little")


def masks(plan: Any) -> bytes:
    """One row a kernel row ky: slot 0 the lanes [s, min(s + S, 128)) its
    segment covers in its patches row (s = ky S % 128), slot 1 the lanes
    [0, s + S - 128) it spills into the next row, slot 2 none (the token's
    R_ACC = 0), the rest none."""
    seg, out = plan.derived["seg"], b""
    for ky in range(plan.params["patch"]):
        s = ky * seg % LANES
        row = _slot(s, min(s + seg, LANES)) + _slot(0, max(0, s + seg - LANES))
        out += row.ljust(ROW_BYTES, bytes(1))
    return out
