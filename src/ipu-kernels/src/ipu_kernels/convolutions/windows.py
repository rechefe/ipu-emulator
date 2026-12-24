"""The words of the pixel-major convolutions' walk over an image, shared by the
``cycles.py`` of those kernels.

Their cycles are sums over the output pixels of what the window still covers
of the image there: no short sum of products of sizes comes within a tenth of
them. The windows of the rows and of the columns are apart, so each sum is one
over the rows times one over the columns.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["cut", "pixel_words", "windows"]


def windows(size: int, k: int, stride: int, pad: int) -> list[tuple[int, int]]:
    """Per output row (or column), the taps cut off before and after the image."""
    starts = [i * stride - pad for i in range((size + 2 * pad - k) // stride + 1)]
    return [(max(0, -at), max(0, at + k - size)) for at in starts]


def cut(taps: int) -> int:
    """The words that step over ``taps`` cut-off ones."""
    return 1 + taps if taps else 0


def pixel_words(p: Mapping[str, Any], tap: int, row: int) -> int:
    """The words of every output pixel and image row: ``tap`` a tap inside the
    image, ``row`` a kernel row inside it."""
    down = windows(p["h_in"], p["kh"], p["sh"], p["ph"])
    across = windows(p["w_in"], p["kw"], p["sw"], p["pw"])
    rows = [p["kh"] - before - after for before, after in down]
    taps = sum(rows) * sum(p["kw"] - before - after for before, after in across)
    clipped = sum(before + after > 0 for before, after in across)
    words = taps * tap + len(across) * (row * sum(rows) + 5 * len(rows))
    words += len(across) * sum(cut(before) for before, _ in down)
    words += len(down) * sum(cut(before) + cut(after) for before, after in across)
    words += clipped * sum(n - 1 for n in rows)
    return words + sum(3 + (after > 0) for _, after in down)
