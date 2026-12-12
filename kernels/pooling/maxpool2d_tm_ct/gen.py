"""maxpool2d_tm_ct's R_MASK image (``[scratch.lanes] bytes``), loaded by path."""


def lane_masks(plan):
    """Eight R_MASK slots of every lane (16 bytes a slot), then zeros to the 512-byte row."""
    return (b"\xff" * 128).ljust(512, b"\x00")
