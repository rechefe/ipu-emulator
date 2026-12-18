"""The row the last AaQ store wrote, and XMEM row metadata as the debugger shows it.

Since ADR 0007 the AaQ stage stores its own result: ``ACTIVATE.QUANTIZE``
writes one row (128 NX8 bytes and the row's metadata word, or 512 FP32 bytes)
and ``ACTIVATE.EXACT`` one FP32 row. No register holds that row any more (the
old ``POST_AAQ_REG``), so the debugger remembers which row was written last:
an XMEM write observer (``ReferenceModel.observe_xmem_writes``), one per
model, records every whole-row write. Only the AaQ slot writes whole rows
while a program runs; the debugger's own edits write single values.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

from ipu_emu.reference import ReferenceModel
from ipu_isa.formats import FORMATS, ElementFormat
from ipu_isa.nx8 import SCALE_BIAS, split_metadata

__all__ = ["AaqRow", "last_aaq_row", "metadata_text", "row_size_bytes", "track_aaq_stores"]

#: The bytes of one XMEM row in each element format: what one AaQ store writes.
_ROW_SIZES = frozenset(info.row_bytes for info in FORMATS.values())


def row_size_bytes(model: ReferenceModel) -> int:
    """Bytes of one XMEM row in *model*'s element format: 128 (NX8) or 512 (FP32)."""
    return FORMATS[model.element_format()].row_bytes


@dataclass(frozen=True)
class AaqRow:
    """The row the last AaQ store wrote, as XMEM holds it now.

    Attributes:
        address: Its first byte, or ``None`` before the first store.
        data: Its bytes (zeros before the first store).
        metadata: Its metadata word in NX8 mode; ``None`` in FP32 mode.
    """

    address: int | None
    data: bytes
    metadata: int | None

    @property
    def row(self) -> int | None:
        """Its row number in the mode's row size, or ``None``."""
        return None if self.address is None else self.address // len(self.data)


class _StoreTracker:
    """Remembers the address of the last whole-row XMEM write."""

    def __init__(self) -> None:
        self.last: int | None = None

    def observe(self, address: int, size: int) -> None:
        if size in _ROW_SIZES and address % size == 0:
            self.last = address


#: One tracker per live model, by identity; an entry goes when its model is
#: collected.
_TRACKERS: dict[int, _StoreTracker] = {}


def _tracker(model: ReferenceModel) -> _StoreTracker | None:
    return _TRACKERS.get(id(model))


def track_aaq_stores(model: ReferenceModel) -> None:
    """Start remembering *model*'s AaQ stores (once per model; later calls do nothing)."""
    if _tracker(model) is None:
        tracker = _StoreTracker()
        model.observe_xmem_writes(tracker.observe)
        _TRACKERS[id(model)] = tracker
        weakref.finalize(model, _TRACKERS.pop, id(model), None)


def last_aaq_row(model: ReferenceModel) -> AaqRow:
    """The row the last AaQ store wrote since :func:`track_aaq_stores`."""
    row_bytes = row_size_bytes(model)
    tracker = _tracker(model)
    address = None if tracker is None else tracker.last
    if address is None or address % row_bytes:
        return AaqRow(None, bytes(row_bytes), None)
    data = model.read_xmem(address, row_bytes)
    nx8 = model.element_format() is ElementFormat.NX8
    return AaqRow(address, data, model.read_xmem_metadata(address) if nx8 else None)


def metadata_text(word: int) -> str:
    """A metadata word as the panes show it: ``scale 2^5``, plus
    ``dynamic exponent 1`` when that bit is set (ADR 0007)."""
    scale, dynamic_exponent = split_metadata(word)
    extra = ", dynamic exponent 1" if dynamic_exponent else ""
    return f"scale 2^{scale - SCALE_BIAS}{extra}"
