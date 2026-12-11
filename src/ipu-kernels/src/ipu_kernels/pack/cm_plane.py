"""The channel-major plane (``cm_plane``) and its R_MASK rows, for every family.

``cm_plane [c, h, w]``: channel ``c`` is a block of ``nb`` rows (the flattened
plane, 128 elements a row) holding pixel ``(i, j)`` at ``(i + pad) * pitch +
pad + j``, ``pitch = w + pad``, zero elsewhere (the pad ring). The
channel-major convolutions (``kernels/convolutions/dwconv2d_cm`` and the
kernels that load its ``pack.py``) and the pool that writes their input
(``kernels/pooling/maxpool2d_cm_cps``) both store it, so it lives here rather
than in either family: a kernel folder's ``pack.py`` re-exports what it uses.

``mask_bits`` is a scratch region's ``bytes``: one R_MASK row per plane row,
slot 0 enabling the lanes that hold a pixel (:mod:`ipu_kernels.pack.r_mask`
has the bit layout).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from ipu_harness.params import CasePlan
from ipu_isa.geometry import LANES

Array = npt.NDArray[Any]


def geometry(p: Mapping[str, Any]) -> dict[str, int]:
    """The plane's geometry for parameters ``h``, ``w`` and ``pad``.

    Args:
        p: The case's parameters (``h``, ``w``, ``pad``).

    Returns:
        ``pad``, ``pitch`` (``w + pad``) and ``nb``, the rows a channel: up to
        the last element of the bottom pad row.
    """
    h, w, pad = int(p["h"]), int(p["w"]), int(p["pad"])
    pitch = w + pad
    return {"pad": pad, "pitch": pitch, "nb": -(-((h + 2 * pad) * pitch + pad) // LANES)}


def pixel_index(p: Mapping[str, Any]) -> Array:
    """The plane element of every pixel.

    Args:
        p: The case's parameters, as :func:`geometry`'s.

    Returns:
        ``[h, w]`` element indices into one channel's flattened block.
    """
    g = geometry(p)
    i = np.arange(int(p["h"]))[:, None] + g["pad"]
    return i * g["pitch"] + g["pad"] + np.arange(int(p["w"]))[None, :]


class CmPlane:
    """``[c, h, w]`` as ``nb`` rows a channel, the pad ring zero."""

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """``c * nb`` rows."""
        return int(shape[0]) * geometry(plan.params)["nb"]

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` as ``(c * nb, 128)``, each pixel at its plane element."""
        nb = geometry(plan.params)["nb"]
        a = np.asarray(a, dtype=np.float64)
        flat = np.zeros((a.shape[0], nb * LANES))
        flat[:, pixel_index(plan.params).ravel()] = a.reshape(a.shape[0], -1)
        return flat.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``[c, h, w]`` tensor ``r`` holds (the pad ring dropped)."""
        c, h, w = (int(n) for n in shape)
        flat = np.asarray(r).reshape(c, -1)
        return flat[:, pixel_index(plan.params).ravel()].reshape(c, h, w)


def mask_bits(plan: CasePlan) -> bytes:
    """``nb + 1`` FP32-sized rows: R_MASK slot 0 (bit ``i`` = lane ``i``) of each
    block row's pixels in its first 16 bytes; row ``nb`` repeats row 0.

    Args:
        plan: The case (its parameters, as :func:`geometry`'s).

    Returns:
        The scratch region's bytes, ``(nb + 1) * 512``.
    """
    nb = geometry(plan.params)["nb"]
    flat = np.zeros((nb + 1) * LANES, dtype=bool)
    flat[pixel_index(plan.params).ravel()] = True
    flat[nb * LANES :] = flat[:LANES]
    bits = np.packbits(flat.reshape(nb + 1, LANES), axis=1, bitorder="little")
    rows = np.zeros((nb + 1, 4 * LANES), dtype=np.uint8)
    rows[:, :16] = bits
    return rows.tobytes()


cm_plane = CmPlane()
