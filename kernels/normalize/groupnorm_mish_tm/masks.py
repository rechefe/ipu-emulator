"""groupnorm_mish_tm's segment mask table (``[scratch.masks] bytes``).

A segment is the intersection of one group (channels ``[g * cpg, (g + 1) *
cpg)``) with one 128-channel tile, in channel order: tile by tile, and the
groups of a tile in order. The program walks the segments with its own
counters (groupnorm_mish_tm.asm, W1..W3) and keeps segment ``s``'s lane mask
in R_MASK slot 1 by ``LD.MASK s`` from this table. Every row's slot 0 is all
ones, so the MULTs that use mask slot 0 never see a partial mask.

Row ``s`` (one XMEM row, only the first 128 bytes are mask): slot 0 = 16
bytes of 0xff, slot 1 = the segment's lanes (bit i = lane i), slots 2..7 = 0.
The rows after the last segment have an empty slot 1 (the walks' last
``LD.MASK`` reads the row after the last segment).

P64 (``w64 > 0``, two pixels a row): segment ``g`` is lanes ``[g * cpg, (g +
1) * cpg)`` and the same channels of the second pixel, ``64 +`` those; every
row's slot 2 is lanes 64..127 (the pad-pixel correction's mask).
"""

LANES = 128
SLOT_BYTES = 16


def segments(channels, groups):
    """``(tile, group, lo, hi)`` of each segment, lanes ``lo .. hi - 1`` of the tile."""
    cpg = channels // groups
    out = []
    for tile in range(-(-channels // LANES)):
        first, end = tile * LANES, min((tile + 1) * LANES, channels)
        for g in range(first // cpg, (end - 1) // cpg + 1):
            lo, hi = max(g * cpg, first), min((g + 1) * cpg, end)
            out.append((tile, g, lo - first, hi - first))
    return out


HALF = 64
UPPER = sum(1 << lane for lane in range(HALF, LANES))


def _row(lo, hi, row_bytes, p64=False):
    bits = sum(1 << lane for lane in range(lo, hi))
    if p64:
        bits |= bits << HALF
    head = b"\xff" * SLOT_BYTES + bits.to_bytes(SLOT_BYTES, "little")
    if p64:
        head += UPPER.to_bytes(SLOT_BYTES, "little")
    return head.ljust(row_bytes, b"\x00")


def segment_masks(plan):
    """The table's bytes: ``groups + tiles`` rows (at least one more than the segments)."""
    channels, groups = plan.params["channels"], plan.params["groups"]
    rows = groups + -(-channels // LANES)
    row_bytes = plan.format.row_bytes
    segs = segments(channels, groups)
    assert len(segs) < rows
    p64 = plan.params.get("w64", 0) > 0
    body = [_row(lo, hi, row_bytes, p64) for _, _, lo, hi in segs]
    body += [_row(0, 0, row_bytes, p64)] * (rows - len(segs))
    return b"".join(body)
