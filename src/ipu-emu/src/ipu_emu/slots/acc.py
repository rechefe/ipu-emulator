"""ACC slot handlers: accumulate (ACC.*), reduce (AGG.*), ACC.STRIDE and ACC.RESHAPE.

Every handler is one path for both modes (Q43, Q48): it loads MULT_RES and
R_ACC lanes (FP32 in both) through the active codec (``ipu.codec``), computes
with ``codec.acc_add``/``acc_sub``/``max`` and stores with
``codec.store_acc_events``, which rounds once and stores the IEEE result (an
overflow is an infinity). AGG.* reads the first ``valid_elements`` elements
of its DS half (``ARCH-stage-acc.md``); the whole DS must be valid, checked in
the word's check phase (ADR 0007). AGG.SUM is the pairwise FP32 tree of the
ACC prototype amendment (ADR 0008), ``ipu_emu.numerics.fp32``. The events it reports
(accumulator overflow, NaN result) set the state's sticky arithmetic flags
and never halt (E04-23, Q53).
"""

from __future__ import annotations

import struct
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from ipu_emu.errors import EmulatorError
from ipu_emu.geometry import agg_lane_count, lrd_bytes
from ipu_emu.numerics import fp32
from ipu_isa.acc_stride_enums import (
    get_elements_per_row,
    get_horizontal_stride_bits,
    get_vertical_stride_bits,
)
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.geometry import LANES
from ipu_isa.reshape_mask import RESHAPE_ELEMENT_COUNT, RESHAPE_MASK_LR_OFFSET

if TYPE_CHECKING:
    from ipu_emu.ipu import Ipu
    from ipu_emu.numerics import LaneCodec

#: Bytes of one accumulator lane (float32) in both modes.
_ACC_LANE_BYTES = 4


# ---------------------------------------------------------------------------
# ACC.*: accumulate MULT_RES into R_ACC
# ---------------------------------------------------------------------------


def execute_acc_nop(ipu: Ipu) -> None:
    """Execute NOP in acc slot: No operation."""


def _operands(ipu: Ipu) -> tuple[LaneCodec, np.ndarray, np.ndarray]:
    """The codec, R_ACC (this cycle's snapshot) and MULT_RES, as accumulator lanes."""
    codec = ipu.codec
    acc = codec.load_acc(ipu.view.read("r_acc"))
    res = codec.load_acc(ipu.view.read("mult_res"))
    return codec, acc, res


def _store_events(ipu: Ipu, codec: LaneCodec, out: memoryview, lanes: np.ndarray) -> None:
    """Store accumulator lanes into *out*; record the arithmetic events."""
    events = codec.store_acc_events(out, lanes)
    if events:
        ipu.state.record_arith(events)


def _store_acc(ipu: Ipu, codec: LaneCodec, lanes: np.ndarray) -> None:
    _store_events(ipu, codec, ipu.state.regfile.mutable("r_acc"), lanes)


def _store_mult_res_in_acc(ipu: Ipu) -> None:
    """R_ACC = MULT_RES, through the accumulator load and store (a NaN is quietened)."""
    codec = ipu.codec
    res = codec.load_acc(ipu.view.read("mult_res"))
    _store_acc(ipu, codec, res)


def execute_acc_add(ipu: Ipu) -> None:
    """Execute ACC.ADD: Accumulate mult_res into accumulator (running add)."""
    codec, acc, res = _operands(ipu)
    _store_acc(ipu, codec, codec.acc_add(acc, res))


def execute_acc_add_first(ipu: Ipu) -> None:
    """Execute ACC.ADD.FIRST: Set r_acc to multiply result (no previous sum)."""
    _store_mult_res_in_acc(ipu)


def execute_acc_max(ipu: Ipu) -> None:
    """Execute ACC.MAX: Each R_ACC element takes max(R_ACC[i], MULT_RES[i])."""
    codec, acc, res = _operands(ipu)
    _store_acc(ipu, codec, codec.max(acc, res))


def execute_acc_max_first(ipu: Ipu) -> None:
    """Execute ACC.MAX.FIRST: Overwrite each R_ACC element with MULT_RES (clean init for max)."""
    _store_mult_res_in_acc(ipu)


def execute_acc_sub(ipu: Ipu) -> None:
    """Execute ACC.SUB: Subtract MULT_RES from each R_ACC element (running subtract)."""
    codec, acc, res = _operands(ipu)
    _store_acc(ipu, codec, codec.acc_sub(acc, res))


def execute_acc_sub_first(ipu: Ipu) -> None:
    """Execute ACC.SUB.FIRST: Set each R_ACC element to negated MULT_RES (clean init for subtract)."""
    codec = ipu.codec
    res = codec.load_acc(ipu.view.read("mult_res"))
    # 0 - x, not -x: for x = +0.0 that is +0.0, where negation flips the sign bit.
    _store_acc(ipu, codec, codec.acc_sub(np.zeros_like(res), res))


# ---------------------------------------------------------------------------
# ACC.STRIDE and ACC.RESHAPE: move MULT_RES lanes into R_ACC
# ---------------------------------------------------------------------------


def _stride_indices(elements_in_row: int, horizontal_stride: int, vertical_stride: int):
    """The MULT_RES lane ACC.STRIDE writes to each R_ACC lane, in order (-1 pads with zero)."""
    elements_per_row = get_elements_per_row(elements_in_row)
    num_rows = LANES // elements_per_row

    h_enabled, h_inverted = get_horizontal_stride_bits(horizontal_stride)
    v_enabled, v_inverted = get_vertical_stride_bits(vertical_stride)

    # Build list of source indices (0..127) or -1 for zero padding
    after_h: list[int] = []
    if not h_enabled:
        after_h = list(range(LANES))
        effective_row_len = elements_per_row
    else:
        half = elements_per_row // 2
        for row in range(num_rows):
            base = row * elements_per_row
            if h_inverted:
                indices_in_row = [base + 1 + 2 * j for j in range(half)]
            else:
                indices_in_row = [base + 2 * j for j in range(half)]
            after_h.extend(indices_in_row)
        effective_row_len = half

    num_rows_after_h = len(after_h) // effective_row_len
    if not v_enabled:
        return after_h
    out_indices = []
    row_sel = range(1, num_rows_after_h, 2) if v_inverted else range(0, num_rows_after_h, 2)
    for r in row_sel:
        start = r * effective_row_len
        out_indices.extend(after_h[start : start + effective_row_len])
    return out_indices


@cache
def _stride_gather(
    elements_in_row: int, horizontal_stride: int, vertical_stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """``_stride_indices`` as a gather: (MULT_RES lane per output lane, pad mask)."""
    indices = np.array(
        _stride_indices(elements_in_row, horizontal_stride, vertical_stride), dtype=np.intp
    )
    pad = indices < 0
    indices[pad] = 0
    indices.flags.writeable = False
    pad.flags.writeable = False
    return indices, pad


def execute_acc_stride(
    ipu: Ipu,
    *,
    elements_in_row: int,
    horizontal_stride: int,
    vertical_stride: int,
    offset: int,
) -> None:
    """Execute ACC.STRIDE: Decimate mult_res by horizontal/vertical stride and write into r_acc.

    Operand semantics from ipu_isa.acc_stride_enums (single source of truth).
    offset: LR value; (offset % 4) * 32 is the start index in r_acc (0, 32, 64, or 96).
    A result that runs past R_ACC's last lane raises ``EmulatorError`` before
    any lane is written: the ISA leaves it undefined (MAS-stage-accumulator 6.8),
    an open question rather than a fault.
    """
    indices, pad = _stride_gather(elements_in_row, horizontal_stride, vertical_stride)
    base = (offset % 4) * 32
    codec = ipu.codec
    res = codec.load_acc(ipu.view.read("mult_res"))
    values = np.where(pad, np.zeros_like(res[:1]), res[indices])
    fit = LANES - base
    if len(values) > fit:
        # The ISA leaves start + N > R_ACC undefined (MAS-stage-accumulator 6.8):
        # an open question, not a fault yet, so an EmulatorError before any
        # lane is written.
        raise EmulatorError(
            f"ACC.STRIDE writes {len(values)} elements from lane {base}, "
            f"past the end of R_ACC ({LANES} lanes)"
        )
    # From the first lane written to the end of R_ACC.
    acc_buf = ipu.state.regfile.mutable("r_acc", base * _ACC_LANE_BYTES)
    _store_events(ipu, codec, acc_buf, values)


def _reshape_operands(
    ipu: Ipu, source: int, dest: int, reshape_mask: int
) -> tuple[bytes, bytes, int]:
    """ACC.RESHAPE's source and destination index bytes and its mask, read
    through the view the instruction declares."""
    src_bytes = lrd_bytes(ipu.view.source("lr", "source"), source)
    dst_bytes = lrd_bytes(ipu.view.source("lr", "dest"), dest)
    if reshape_mask >= RESHAPE_MASK_LR_OFFSET:
        mask = ipu.view.lr(reshape_mask - RESHAPE_MASK_LR_OFFSET, "reshape_mask")
    else:
        mask = reshape_mask
    return src_bytes, dst_bytes, mask


def check_acc_reshape(
    ipu: Ipu, *, source: int, dest: int, reshape_mask: int
) -> tuple[FaultId, str] | None:
    """F-5: a mask above RESHAPE_ELEMENT_COUNT, or a participating source or
    destination index of LANES or more."""
    src_bytes, dst_bytes, mask = _reshape_operands(ipu, source, dest, reshape_mask)
    if mask > RESHAPE_ELEMENT_COUNT:
        return (
            FaultId.F5,
            f"ACC.RESHAPE reshape_mask value {mask} exceeds RESHAPE_ELEMENT_COUNT "
            f"({RESHAPE_ELEMENT_COUNT})",
        )
    for i in range(mask, RESHAPE_ELEMENT_COUNT):
        if src_bytes[i] >= LANES or dst_bytes[i] >= LANES:
            return (
                FaultId.F5,
                f"ACC.RESHAPE element {i}: source={src_bytes[i]}, dest={dst_bytes[i]} "
                f"must both be in [0, {LANES - 1}]",
            )
    return None


def execute_acc_reshape(ipu: Ipu, *, source: int, dest: int, reshape_mask: int) -> None:
    """Execute ACC.RESHAPE: scatter MULT_RES elements into R_ACC via two LRDn byte-index arrays.

    ``source``/``dest`` are LrdIdx pair indices (0-7); each resolves to 8 byte
    elements read after the same word's LR writes (forwarded, Q32). Only the trailing
    (RESHAPE_ELEMENT_COUNT - mask) elements (indices mask..RESHAPE_ELEMENT_COUNT-1)
    participate, where mask is either the immediate value (encoded 0-7) or
    the value of the specified LR register (encoded >= RESHAPE_MASK_LR_OFFSET,
    LR_index = encoded - RESHAPE_MASK_LR_OFFSET). A resolved mask greater than
    RESHAPE_ELEMENT_COUNT, or a participating source[i]/dest[i] outside
    [0, 127], is fault F-5, found by :func:`check_acc_reshape` before the word
    runs. MULT_RES is this cycle's value: a MULT in the same word is seen
    (forwarded, Q32 rule 3), as for every other ACC-stage op.
    """
    src_bytes, dst_bytes, mask = _reshape_operands(ipu, source, dest, reshape_mask)
    mult_res = ipu.view.read("mult_res")
    writes = []
    for i in range(mask, RESHAPE_ELEMENT_COUNT):
        writes.append((dst_bytes[i], struct.unpack_from("<I", mult_res, src_bytes[i] * 4)[0]))
    for dest_idx, value in writes:
        ipu.state.regfile.set_r_acc_word(dest_idx, value)


# ---------------------------------------------------------------------------
# AGG.*: reduce MULT_RES into one R_ACC element
# ---------------------------------------------------------------------------


def _check_agg(ipu: Ipu, ds: int) -> None:
    """Raise ``CrContentError`` unless the DS half *ds* is valid (ADR 0007)."""
    ipu.view.ds(ds)


def check_agg_sum_first(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """AGG.SUM.FIRST faults on nothing; its DS must be valid."""
    _check_agg(ipu, ds)


def check_agg_sum(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """AGG.SUM faults on nothing; its DS must be valid."""
    _check_agg(ipu, ds)


def check_agg_max_first(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """AGG.MAX.FIRST faults on nothing; its DS must be valid."""
    _check_agg(ipu, ds)


def check_agg_max(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """AGG.MAX faults on nothing; its DS must be valid."""
    _check_agg(ipu, ds)


def _agg_inputs(ipu: Ipu, ds: int, dest_slot: int) -> tuple[LaneCodec, list, int]:
    """The codec, the first ``valid_elements`` MULT_RES lanes (Python numbers)
    and the R_ACC lane written."""
    valid_elements = ipu.view.ds(ds).valid_elements
    codec = ipu.codec
    active = agg_lane_count(valid_elements)
    lanes = codec.load_acc(ipu.view.read("mult_res"), active).tolist()
    return codec, lanes, int(dest_slot) % LANES


def _agg_dest(ipu: Ipu, codec: LaneCodec, dest: int) -> np.ndarray:
    """R_ACC[dest] from this cycle's snapshot, as one accumulator lane."""
    snap = ipu.view.read("r_acc")
    return codec.load_acc(snap[dest * _ACC_LANE_BYTES :], 1)


def _store_dest(ipu: Ipu, codec: LaneCodec, dest: int, value: np.ndarray | float) -> None:
    """Write one accumulator lane to R_ACC[dest]."""
    out = ipu.state.regfile.mutable("r_acc", dest * _ACC_LANE_BYTES, _ACC_LANE_BYTES)
    _store_events(ipu, codec, out, np.asarray(value).reshape(1))


def _fold_max(lanes: list, seed: float) -> float:
    # Python's max fold: a lane replaces the best only when strictly greater,
    # so a NaN seed stays and the first of equal values (+0.0, -0.0) wins.
    best = seed
    for value in lanes:
        if value > best:
            best = value
    return best


def _tree_inputs(ipu: Ipu, ds: int, dest_slot: int) -> tuple[np.ndarray, int]:
    """The 128 tree leaves (MULT_RES lanes below ``valid_elements``, +0.0 above)
    and the R_ACC lane written."""
    active = agg_lane_count(ipu.view.ds(ds).valid_elements)
    leaves = np.zeros(LANES, dtype=np.float32)
    leaves[:active] = np.frombuffer(ipu.view.read("mult_res"), dtype="<f4", count=active)
    return leaves, int(dest_slot) % LANES


def _store_sum(ipu: Ipu, dest: int, value: np.float32, overflow: bool) -> None:
    """Write the float32 *value* to R_ACC[dest] as it is; record the events."""
    out = ipu.state.regfile.mutable("r_acc", dest * _ACC_LANE_BYTES, _ACC_LANE_BYTES)
    out[:] = np.asarray([value], dtype="<f4").tobytes()
    events = set()
    if overflow:
        events.add(ArithmeticEvent.ACC_OVERFLOW)
    if np.isnan(value):
        events.add(ArithmeticEvent.NAN_RESULT)
    if events:
        ipu.state.record_arith(frozenset(events))


def execute_agg_sum_first(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """Execute AGG.SUM.FIRST: sum active MULT_RES elements, write to R_ACC[dest] (clean init).

    The sum is the pairwise FP32 tree of ``ARCH-stage-acc.md`` (prototype
    amendment): 128 leaves, lanes from ``valid_elements`` on +0.0, seven levels
    of float32 adds, a -0.0 root written +0.0.
    """
    leaves, dest = _tree_inputs(ipu, ds, dest_slot)
    root, overflow = fp32.tree_sum(leaves)
    _store_sum(ipu, dest, root, overflow)


def execute_agg_sum(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """Execute AGG.SUM: sum active MULT_RES elements and add to R_ACC[dest] (running accumulation).

    ``R_ACC[dest] = add(tree, R_ACC[dest])``: the tree of
    :func:`execute_agg_sum_first` first, R_ACC[dest] at cycle start second.
    """
    leaves, dest = _tree_inputs(ipu, ds, dest_slot)
    root, overflow = fp32.tree_sum(leaves)
    snap = ipu.view.read("r_acc")
    seed = np.frombuffer(snap, dtype="<f4", count=1, offset=dest * _ACC_LANE_BYTES)
    total, final_overflow = fp32.add(np.asarray([root], dtype=np.float32), seed.astype(np.float32))
    _store_sum(ipu, dest, total[0], overflow or final_overflow)


def execute_agg_max_first(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """Execute AGG.MAX.FIRST: max of active MULT_RES elements, write to R_ACC[dest] (no seed).

    When no elements are active (valid_elements=0) the identity seed
    (``codec.acc_min()``: -inf) is written, so the destination is always defined.
    """
    codec, lanes, dest = _agg_inputs(ipu, ds, dest_slot)
    _store_dest(ipu, codec, dest, _fold_max(lanes, codec.acc_min().item()))


def execute_agg_max(ipu: Ipu, *, dest_slot: int, ds: int) -> None:
    """Execute AGG.MAX: max of active MULT_RES elements seeded with R_ACC[dest] (running max)."""
    codec, lanes, dest = _agg_inputs(ipu, ds, dest_slot)
    seed = _agg_dest(ipu, codec, dest)[0].item()
    _store_dest(ipu, codec, dest, _fold_max(lanes, seed))
