"""maxpool2d_tm's R_MASK image (``[scratch.lanes] bytes``), loaded by path."""

#: Slot 0 every lane, slot 1 lanes 0..63 (the low pixel), slot 2 lanes
#: 64..127 (the high pixel), the rest every lane (16 bytes a slot, bit i = lane i).
MASK_SLOTS = (b"\xff" * 16, b"\xff" * 8 + b"\x00" * 8, b"\x00" * 8 + b"\xff" * 8) + (
    b"\xff" * 16,
) * 5


def lane_masks(plan):
    """The eight R_MASK slots, then zeros to the 512-byte row."""
    return b"".join(MASK_SLOTS).ljust(512, b"\x00")
