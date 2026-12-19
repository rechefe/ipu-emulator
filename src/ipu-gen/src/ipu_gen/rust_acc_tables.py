"""The ACC slot's tables for the Rust emulator (planning/rust-port D10, #349).

Part of ``isa.rs`` (:func:`ipu_gen.rust_tables.render_isa_tables` appends
:func:`render_acc_tables`): the bits of the events ACC reports, the
ACC.STRIDE operand decodes and the ACC.RESHAPE constants, so the Rust ACC
handlers read them from ``ipu_isa`` and never list them by hand. The DS
half's layout is ``rust_tables``' (``ds_field``), shared with MULT.
"""

from __future__ import annotations

from collections.abc import Callable

from ipu_isa.acc_stride_enums import (
    ELEMENTS_IN_ROW_NAMES,
    HORIZONTAL_STRIDE_NAMES,
    VERTICAL_STRIDE_NAMES,
    get_elements_per_row,
    get_horizontal_stride_bits,
    get_vertical_stride_bits,
)
from ipu_isa.faults import ArithmeticEvent
from ipu_isa.reshape_mask import RESHAPE_ELEMENT_COUNT, RESHAPE_MASK_LR_OFFSET

__all__ = ["render_acc_tables"]


def _decodable(names: tuple[str, ...], decode: Callable[[int], object]) -> list[int]:
    """The codes of an ACC.STRIDE operand the emulator decodes (the rest are
    reserved: F-1 before any handler runs)."""
    codes = []
    for code in range(len(names)):
        try:
            decode(code)
        except (KeyError, IndexError):
            continue
        codes.append(code)
    return codes


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _stride(
    name: str, source: str, names: tuple[str, ...], decode: Callable[[int], tuple[bool, bool]]
) -> str:
    codes = _decodable(names, decode)
    entries = ", ".join(
        f"({_bool(enabled)}, {_bool(inverted)})"
        for enabled, inverted in (decode(code) for code in codes)
    )
    return (
        f"/// `{source}`: (enabled, inverted) by code.\n"
        f"pub static {name}: [(bool, bool); {len(codes)}] = [{entries}];\n"
    )


def render_acc_tables() -> str:
    """The ACC tables' Rust source, for ``isa.rs``."""
    rows = _decodable(ELEMENTS_IN_ROW_NAMES, get_elements_per_row)
    elements = ", ".join(str(get_elements_per_row(code)) for code in rows)
    events = list(ArithmeticEvent)
    return (
        "/// The arithmetic events ACC reports: each one's bit in a flag mask\n"
        "/// (`ARITH_EVENTS`).\n"
        f"pub const ACC_OVERFLOW_BIT: u32 = {events.index(ArithmeticEvent.ACC_OVERFLOW)};\n"
        f"pub const NAN_RESULT_BIT: u32 = {events.index(ArithmeticEvent.NAN_RESULT)};\n\n"
        "/// ACC.STRIDE `elements_in_row`: elements per row by code\n"
        "/// (`ipu_isa.acc_stride_enums.get_elements_per_row`).\n"
        f"pub static ACC_ELEMENTS_IN_ROW: [usize; {len(rows)}] = [{elements}];\n"
        + _stride(
            "ACC_HORIZONTAL_STRIDE",
            "get_horizontal_stride_bits",
            HORIZONTAL_STRIDE_NAMES,
            get_horizontal_stride_bits,
        )
        + _stride(
            "ACC_VERTICAL_STRIDE",
            "get_vertical_stride_bits",
            VERTICAL_STRIDE_NAMES,
            get_vertical_stride_bits,
        )
        + "/// ACC.RESHAPE's elements per LRD pair (`ipu_isa.reshape_mask`).\n"
        f"pub const RESHAPE_ELEMENT_COUNT: usize = {RESHAPE_ELEMENT_COUNT};\n"
        "/// An ACC.RESHAPE `reshape_mask` code at or above this names LR `code - this`.\n"
        f"pub const RESHAPE_MASK_LR_OFFSET: u32 = {RESHAPE_MASK_LR_OFFSET};\n"
    )
