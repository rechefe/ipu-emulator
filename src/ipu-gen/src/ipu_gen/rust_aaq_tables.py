"""The AAQ slots' tables for the Rust emulator (planning/rust-port D10, #350).

Part of ``isa.rs`` (:func:`ipu_gen.rust_tables.render_isa_tables` appends
:func:`render_aaq_tables`): the bit of the event ``ACTIVATE.QUANTIZE``
reports and the AaQ LUT layout ``LD.LUT`` loads (``ipu_isa.lut``), in bytes,
so the Rust AAQ handlers read them from ``ipu_isa`` and never list them by
hand.
"""

from __future__ import annotations

from ipu_isa.faults import ArithmeticEvent
from ipu_isa.lut import (
    METADATA_BITS,
    METADATA_LSB,
    SEGMENT_BITS,
    SEGMENT_BYTES,
    SEGMENTS,
    TABLE_BITS,
)
from ipu_isa.registers import REGISTER_DEFINITIONS

__all__ = ["render_aaq_tables"]


def _bytes(bits: int, what: str) -> int:
    """*bits* as whole bytes: the Rust handler moves the LUT a byte at a time."""
    if bits % 8:
        raise ValueError(f"the LUT's {what} ({bits} bits) is not whole bytes")
    return bits // 8


def render_aaq_tables() -> str:
    """The AAQ tables' Rust source, for ``isa.rs``."""
    events = list(ArithmeticEvent)
    full_segments = TABLE_BITS // SEGMENT_BITS
    if full_segments != SEGMENTS - 1:
        raise ValueError("the LUT's last segment is not the one that holds its metadata")
    table_bytes = _bytes(TABLE_BITS, "table")
    lut_bytes = REGISTER_DEFINITIONS["aaq_lut"]["size_bytes"]
    if table_bytes + (METADATA_BITS + 7) // 8 > lut_bytes:
        raise ValueError("the LUT's table and metadata do not fit aaq_lut")
    return (
        "/// The arithmetic event ACTIVATE.QUANTIZE reports: its bit in a flag\n"
        "/// mask (`ARITH_EVENTS`).\n"
        "pub const QUANT_SATURATION_BIT: u32 = "
        f"{events.index(ArithmeticEvent.QUANT_SATURATION)};\n\n"
        "/// The AaQ LUT `LD.LUT` loads (`ipu_isa.lut`), in bytes: the segments\n"
        "/// (each the first `LUT_SEGMENT_BYTES` of a row), the table bytes the\n"
        "/// whole segments fill, the table's end in `aaq_lut` (its metadata\n"
        "/// follows), and where in the last segment its metadata starts, with\n"
        "/// its size in bits.\n"
        f"pub const LUT_SEGMENTS: u32 = {SEGMENTS};\n"
        f"pub const LUT_SEGMENT_BYTES: usize = {SEGMENT_BYTES};\n"
        f"pub const LUT_TABLE_BYTES: usize = {table_bytes};\n"
        f"pub const LUT_METADATA_PAYLOAD_BYTE: usize = {_bytes(METADATA_LSB, 'metadata offset')};\n"
        f"pub const LUT_METADATA_BITS: usize = {METADATA_BITS};\n"
    )
