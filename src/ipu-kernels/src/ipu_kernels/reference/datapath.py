"""Datapath mirrors: a contraction rounded exactly as the emulator rounds it (E07-12).

A math reference (``ipu_kernels.reference.ops``) holds a kernel to a tolerance
tier. These hold it bit for bit (``EXACT``), by repeating the datapath's own
rounding in NumPy, so a family test can check both: a bug the mirror shares
with the emulator is still caught by the math reference, and a rounding
change the tier would hide is caught here (E06-09).

Both compute ``O[b, t, i] = sum_s P[b, i, s] * V[b, t, s]``, lane ``i``,
contracted over ``s``:

* :func:`agg_fold`, ``MULT.RC.VV`` + ``AGG.SUM[.FIRST]``: float32 lane
  products, the pairwise float32 tree per 128-lane chunk (ADR 0008, the ACC
  prototype amendment), and a later chunk's tree added in float32 to the
  partial R_ACC holds;
* :func:`acc_fold`, ``MULT.RC.VE`` + ``ACC.ADD[.FIRST]``: a float32 running
  sum per lane, rounded at every step.

:func:`agg_fold` sums in the tree's order, as ``AGG.SUM`` does; a left fold
gives a different answer that an ``rtol = 1e-6`` check hides.
"""

from __future__ import annotations

import numpy as np

from ipu_isa.geometry import LANES

__all__ = ["acc_fold", "acc_mirror", "agg_fold", "agg_mirror"]


def _tree(chunk: np.ndarray) -> np.ndarray:
    """The ``AGG.SUM`` tree over the last axis: pad to LANES with +0.0, then add
    lanes ``(2j, 2j+1)`` in float32, seven times; a -0.0 root is +0.0."""
    pad = LANES - chunk.shape[-1]
    level = np.concatenate([chunk, np.zeros((*chunk.shape[:-1], pad), np.float32)], axis=-1)
    while level.shape[-1] > 1:
        level = (level[..., 0::2] + level[..., 1::2]).astype(np.float32)
    return level[..., 0] + np.float32(0.0)


def agg_fold(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """``O[b, t, i] = sum_s P[b, i, s] * V[b, t, s]`` through the AGG datapath.

    ``AGG.SUM.FIRST`` sums the active MULT_RES lanes (float32 products) by the
    pairwise float32 tree, its leaves padded to 128 with +0.0. A second
    128-element chunk is a second tree, which ``AGG.SUM`` adds in float32 to
    the partial in R_ACC (the tree first).

    Args:
        P: ``[b, i, s]``.
        V: ``[b, t, s]``.

    Returns:
        ``O``, ``[b, t, i]`` float32.

    Raises:
        ValueError: ``s`` is empty.
    """
    prod = (P[:, None, :, :].astype(np.float32) * V[:, :, None, :].astype(np.float32)).astype(
        np.float32
    )  # [b, t, i, s]
    out = None
    with np.errstate(all="ignore"):
        for lo in range(0, prod.shape[-1], LANES):
            chunk = _tree(prod[..., lo : lo + LANES])
            out = chunk if out is None else (chunk + out).astype(np.float32)
    if out is None:
        raise ValueError("agg_fold: an empty contraction (no s)")
    return out


def acc_fold(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """``O[b, t, i] = sum_s P[b, i, s] * V[b, t, s]`` through the ACC datapath.

    Each step forms float32 lane products and ``ACC.ADD`` writes the running
    sum back as float32; ``ACC.ADD.FIRST`` seeds it at ``s = 0``. One float32
    left fold over ``s``, rounded at every step.

    Args:
        P: ``[b, i, s]``.
        V: ``[b, t, s]``.

    Returns:
        ``O``, ``[b, t, i]`` float32.

    Raises:
        ValueError: ``s`` is empty.
    """
    P = P.astype(np.float32)
    V = V.astype(np.float32)
    acc = None
    for s in range(P.shape[-1]):
        prod = (P[:, None, :, s] * V[:, :, None, s]).astype(np.float32)  # [b, t, i]
        acc = prod if acc is None else (acc + prod).astype(np.float32)
    if acc is None:
        raise ValueError("acc_fold: an empty contraction (no s)")
    return acc


def acc_mirror(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a @ b`` as the ACC datapath rounds it, batched over leading axes.

    ``a`` is ``[..., rows, k]`` and ``b`` ``[..., k, lanes]``: lane ``l`` of row
    ``r`` folds ``b[c, l] * a[r, c]`` over ``c``, i.e. :func:`acc_fold` with
    ``P = b`` transposed and ``V = a`` (the score kernels, ``attn_v_bcast_*``).
    """
    a3, b3 = a.reshape(-1, *a.shape[-2:]), b.reshape(-1, *b.shape[-2:])
    return acc_fold(np.swapaxes(b3, -1, -2), a3).reshape(*a.shape[:-1], b.shape[-1])


def agg_mirror(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a @ b^T`` as the AGG datapath rounds it, batched over leading axes.

    ``b`` is P ``[..., i, s]`` and ``a`` is V ``[..., t, s]``:
    :func:`agg_fold` ``(P = b, V = a)`` (``attn_v_*``).
    """
    a3, b3 = a.reshape(-1, *a.shape[-2:]), b.reshape(-1, *b.shape[-2:])
    return agg_fold(b3, a3).reshape(*a.shape[:-1], b.shape[-2])
