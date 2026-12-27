"""splice_lanes' constant row."""

import numpy as np


def masks(plan):
    """The R_MASK image, one row: slot 0 every lane, slot 1 the lanes before
    ``take % 128`` (a's), slot 2 the others (b's), the rest every lane."""
    of_a = np.arange(128) < plan.params["take"] % 128
    every = np.ones(128, dtype=bool)
    slots = [every, of_a, ~of_a] + [every] * 5
    image = np.packbits(np.concatenate(slots), bitorder="little").tobytes()
    return image.ljust(512, bytes(1))
