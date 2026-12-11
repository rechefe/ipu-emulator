"""gemm_tm's weight layout (``pack = "gemm_weights"``), loaded by path, and the
host helpers that fuse several linears into one call.

The torch ``Linear`` weight ``w[out, in]`` is laid out in the order the
program consumes it, one 128-lane row a MAC word (gemm_tm.asm, MAPPING):

token-major (``cm_out`` false), ``n_ve = ceil(out / 128) - agg`` VE tiles,
then (``agg``) one AGG tile of ``r = out - 128 n_ve`` outputs::

    VE   row ot * in + i,                   lane j = w[128 ot + j, i]
    AGG  row n_ve * in + it * r + o,        lane j = w[128 n_ve + o, 128 it + j]

channel-major (``cm_out``)::

         row o * ct_in + it,                lane j = w[o, 128 it + j]

zero past ``out`` (VE) and past ``in`` (AGG, cm). ``cm_out`` at one token by
the row (derived ``cmr``) walks the VE layout with every tile VE. ``agg`` is the kernel's
derived value (the cost choice, or ``agg_last``). The host packs the constant
weight once.

``concat_linears`` fuses linears that read one input (q / k / v) into one
call; ``head_slots`` says where each head's 64 features sit in the fused
output rows. ``concat_gate_up`` fuses SwiGLU's gate and up so the output is
the ``gu`` layout the gated down_proj reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

LANES = 128

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


def split(out: int, inp: int, agg: int) -> tuple[int, int]:
    """``(n_ve, r)``: VE tiles and the AGG tile's outputs (0 without one)."""
    n_ve = _tiles(out) - agg
    return n_ve, (out - LANES * n_ve) if agg else 0


def _mode(plan: Any) -> tuple[bool, int]:
    if plan.params["cm_out"] and plan.derived.get("cmr"):
        return False, 0  # cmr: the token-major row first, every tile VE
    return bool(plan.params["cm_out"]), int(plan.derived["agg"])


class GemmWeights:
    """``(out, in)`` as the rows gemm_tm.asm walks (module docstring)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        out, inp = _dims(shape)
        cm, agg = _mode(plan)
        if cm:
            return out * _tiles(inp)
        n_ve, r = split(out, inp, agg)
        return n_ve * inp + _tiles(inp) * r

    def to_rows(self, a: Array, plan: Any) -> Array:
        out, inp = _dims(a.shape)
        cm, agg = _mode(plan)
        a = np.asarray(a, dtype=np.float64)
        cin = _tiles(inp)
        wide = np.zeros((out, cin * LANES))
        wide[:, :inp] = a
        if cm:  # (o, it): w[o, 128 it ..]
            return wide.reshape(out * cin, LANES)
        n_ve, r = split(out, inp, agg)
        padded = np.zeros((n_ve * LANES, inp))
        padded[: min(out, n_ve * LANES)] = a[: n_ve * LANES]
        ve = padded.reshape(n_ve, LANES, inp).transpose(0, 2, 1).reshape(-1, LANES)
        tail = wide[n_ve * LANES :].reshape(r, cin, LANES).transpose(1, 0, 2).reshape(-1, LANES)
        return np.concatenate([ve, tail]) if r else ve

    def from_rows(self, rows: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        out, inp = _dims(shape)
        cm, agg = _mode(plan)
        rows = np.asarray(rows)
        cin = _tiles(inp)
        if cm:
            return rows.reshape(out, cin * LANES)[:, :inp]
        n_ve, r = split(out, inp, agg)
        ve = rows[: n_ve * inp].reshape(n_ve, inp, LANES).transpose(0, 2, 1)
        w = np.zeros((n_ve * LANES + r, inp))
        w[: n_ve * LANES] = ve.reshape(n_ve * LANES, inp)
        if r:
            tail = rows[n_ve * inp : n_ve * inp + cin * r].reshape(cin, r, LANES)
            w[n_ve * LANES :] = tail.transpose(1, 0, 2).reshape(r, cin * LANES)[:, :inp]
        return w[:out]


def _dims(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 2:
        raise ValueError(f"gemm_weights lays out (out, in), not {tuple(shape)}")
    out, inp = (int(d) for d in shape)
    return out, inp


gemm_weights = GemmWeights()


class GemmBias:
    """``b [out]``: ceil(out / 128) rows, lane o % 128; with ``cm_out`` one
    row a channel, b[o] in every lane (the seed of that channel's K^T rows)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        (out,) = (int(d) for d in shape)
        return out if plan.params["cm_out"] else _tiles(out)

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        if plan.params["cm_out"]:
            return np.repeat(a[:, None], LANES, axis=1)
        padded = np.zeros(_tiles(a.shape[0]) * LANES)
        padded[: a.shape[0]] = a
        return padded.reshape(-1, LANES)

    def from_rows(self, rows: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        (out,) = (int(d) for d in shape)
        rows = np.asarray(rows)
        return rows[:, 0] if plan.params["cm_out"] else rows.reshape(-1)[:out]


gemm_bias = GemmBias()


class GemmPitched:
    """``ys`` / ``rs [tokens, out]`` (``pitched``): row t * y_pitch + ot,
    lane o % 128; the rows between tokens belong to other calls (other
    blocks of one wider tensor) and read back as nothing here."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        tokens, out = (int(d) for d in shape)
        return (tokens - 1) * int(plan.derived["y_pitch"]) + _tiles(out)

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        tokens, out = a.shape
        ct, pitch = _tiles(out), int(plan.derived["y_pitch"])
        rows = np.zeros((self.rows(a.shape, plan), LANES))
        padded = np.zeros((tokens, ct * LANES))
        padded[:, :out] = a
        for t in range(tokens):
            rows[t * pitch : t * pitch + ct] = padded[t].reshape(ct, LANES)
        return rows

    def from_rows(self, rows: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        tokens, out = (int(d) for d in shape)
        ct, pitch = _tiles(out), int(plan.derived["y_pitch"])
        rows = np.asarray(rows)
        return np.stack([rows[t * pitch : t * pitch + ct].reshape(-1)[:out] for t in range(tokens)])


gemm_pitched = GemmPitched()


def window_lanes(key_offset: int, tokens: int, kt: int) -> np.ndarray:
    """The lanes of key tile ``kt`` that keys ``key_offset .. + tokens - 1`` fill."""
    keys = np.arange(key_offset, key_offset + tokens)
    return keys[keys // LANES == kt] % LANES


def _slot(lanes: np.ndarray) -> bytes:
    bits = 0
    for lane in lanes:
        bits |= 1 << int(lane)
    return bits.to_bytes(LANES // 8, "little")


def key_masks(plan: Any) -> bytes:
    """``kmask`` (cm_out), one 512-byte row per key tile: the R_MASK image,
    slot 0 every lane (the MACs), slot 1 the lanes outside the key window
    (the cache seed keeps them), slot 2 the window (the bias seed), the rest
    every lane (bit i = lane i)."""
    p, d = plan.params, plan.derived
    every = np.arange(LANES)
    out = b""
    for kt in range(d["kmask_rows"]):  # cmr: + the y-tile staging row (kt = T)
        window = window_lanes(p["key_offset"], p["tokens"], kt)
        outside = np.setdiff1d(every, window)
        row = _slot(every) + _slot(outside) + _slot(window) + _slot(every) * 5
        out += row.ljust(512, bytes(1))
    return out


def concat_linears(
    weights: Sequence[Array], biases: Sequence[Array] | None = None, align: int = 1
) -> tuple[Array, Array | None, list[tuple[int, int]]]:
    """One weight (and bias) for linears that read the same input (q / k / v).

    ``weights[k]`` is torch's ``[out_k, in]``. Each linear's outputs start on a
    multiple of ``align`` features: 1 packs them back to back (SmolVLA's
    q | k | v = 960 + 320 + 320 = 1600 outputs, every 64-feature head on a
    half row, see :func:`head_slots`); 128 starts each on a whole y row (a
    zero-padded 1024 + 384 + 320 = 1728: 8% more words at 960 inputs).
    Returns ``(w_cat, b_cat or None, spans)``, ``spans[k] = (first, out_k)``
    in output features of one token's y row block.
    """
    if not weights:
        raise ValueError("concat_linears: at least one weight")
    inp = weights[0].shape[1]
    spans, rows, bias_rows, at = [], [], [], 0
    for k, w in enumerate(weights):
        out = w.shape[0]
        if w.shape[1] != inp:
            raise ValueError(f"concat_linears: {w.shape} does not read in = {inp}")
        pad = -at % align
        if pad:
            rows.append(np.zeros((pad, inp)))
            bias_rows.append(np.zeros(pad))
            at += pad
        spans.append((at, out))
        rows.append(np.asarray(w, dtype=np.float64))
        bias_rows.append(np.zeros(out) if biases is None else np.asarray(biases[k], np.float64))
        at += out
    b = None if biases is None else np.concatenate(bias_rows)
    return np.concatenate(rows), b, spans


def head_slots(span: tuple[int, int], head_dim: int, ct_out: int) -> list[tuple[int, int]]:
    """Where each head of one fused linear sits: ``(row, lane)`` per head,
    ``row`` within a token's ``ct_out`` y rows (y row ``t * ct_out + row``),
    ``lane`` its first lane. ``head_dim`` must divide 128 and the span's
    start must be a multiple of it, so no head straddles a row."""
    first, out = span
    if LANES % head_dim or first % head_dim or out % head_dim:
        raise ValueError(f"head_slots: heads of {head_dim} must tile rows from {first}")
    slots = [divmod(f, LANES) for f in range(first, first + out, head_dim)]
    if slots and slots[-1][0] >= ct_out:
        raise ValueError("head_slots: the span runs past the y rows")
    return slots


def concat_gate_up(w_gate: Array, w_up: Array) -> Array:
    """SwiGLU's gate and up ``[inter, in]`` as ONE gemm_tm weight
    ``[2 * 128 * ceil(inter / 128), in]`` whose output tiles alternate
    gate tile j, up tile j: the GEMM's y is the gated down_proj's ``gu``
    (row t * 2 ct + 2 j = g tile j, + 1 = u tile j), lanes past inter zero."""
    inter, inp = w_gate.shape
    if w_up.shape != (inter, inp):
        raise ValueError(f"concat_gate_up: {w_gate.shape} vs {w_up.shape}")
    ct = _tiles(inter)
    out = np.zeros((ct, 2, LANES, inp))
    for s, w in enumerate((w_gate, w_up)):
        padded = np.zeros((ct * LANES, inp))
        padded[:inter] = w
        out[:, s] = padded.reshape(ct, LANES, inp)
    return out.reshape(2 * ct * LANES, inp)


def split_gu(gu: Array, inter: int) -> tuple[Array, Array]:
    """``(g, u)`` ``[tokens, inter]`` from a ``gu [tokens, 256 ct]`` row block."""
    gu = np.asarray(gu)
    ct = _tiles(inter)
    tiles = gu.reshape(gu.shape[0], ct, 2, LANES)
    g = tiles[:, :, 0].reshape(gu.shape[0], -1)[:, :inter]
    u = tiles[:, :, 1].reshape(gu.shape[0], -1)[:, :inter]
    return g, u


def fold_kv_bias(b_v: Array, w_o: Array, b_o: Array) -> Array:
    """out_proj's bias with V's bias folded in, so k_proj / v_proj run without
    one (SigLIP): softmax rows sum to 1, so P (V + 1 b_v) = P V + 1 b_v and
    out_proj(. + b_v) = out_proj(.) + w_o b_v; K's bias adds q . b_k to a
    whole score row, which softmax cancels (exactly, up to rounding). Returns
    ``b_o + w_o @ b_v`` (``w_o [hidden, heads * head_dim]``, torch's layout)."""
    return np.asarray(b_o, np.float64) + np.asarray(w_o, np.float64) @ np.asarray(b_v, np.float64)
