"""The Rust extension's records and errors as this package's (planning/rust-port).

``ipu_emu._native`` returns a word's commit record as a tuple and raises its
errors as built-in exceptions; :func:`record` and :func:`native_errors`
turn them into :class:`~ipu_emu.commit.CommitRecord` and the errors the
Python backend raises (the :mod:`ipu_emu.errors` classes, and the
``OverflowError`` of an ACTIVATE.EXACT whose result does not fit).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ipu_emu.commit import (
    CommitRecord,
    FaultInfo,
    Outcome,
    RegWrite,
    SlotOp,
    XmemMetaWrite,
    XmemWrite,
)
from ipu_emu.errors import (
    ConfigurationError,
    CrContentError,
    EmulatorError,
    NotYetPortedError,
    RegisterIndexError,
)
from ipu_isa.faults import FaultId

__all__: list[str] = []

#: An op of a native record: (slot, mnemonic, ((operand, value), ...), emulator_only).
_NativeOp = tuple[str, str, list[tuple[str, int]], bool]
#: A register write of a native record: (bank, index, value, None) of a
#: scalar register, (bank, offset, None, data) of a vector one.
_NativeWrite = tuple[str, int, int | None, bytes | None]
#: A native record: (cycle, pc_before, pc_after, ops, reg_writes, outcome,
#: (F-n's n, pc) or None, the arithmetic events' names (sorted), the XMEM
#: ranges written as (address, data), the metadata words written as
#: (address, value), the ops' traces or None). Only a record kept for the
#: alias profile has the ops' traces (``ipu_emu.rust_alias``).
_NativeRecord = tuple[
    int,
    int,
    int,
    list[_NativeOp],
    list[_NativeWrite],
    str,
    tuple[int, int] | None,
    list[str],
    list[tuple[int, bytes]],
    list[tuple[int, int]],
    Any,
]

#: The errors a word can raise out of a run, by the class name the extension
#: gives them (its ``word_error``): as the Python backend's word raises them.
_WORD_ERRORS: dict[str, type[Exception]] = {
    "CrContentError": CrContentError,
    "EmulatorError": EmulatorError,
    "OverflowError": OverflowError,
    "RegisterIndexError": RegisterIndexError,
}


def record(native: _NativeRecord) -> CommitRecord:
    cycle, pc_before, pc_after, ops, writes, outcome, fault, arith, xmem, meta, _ = native
    slots = tuple(SlotOp(slot, mnemonic, dict(fields), emu) for slot, mnemonic, fields, emu in ops)
    reg_writes = tuple(
        RegWrite(bank, index=at, value=value)
        if data is None
        else RegWrite(bank, offset=at, data=data)
        for bank, at, value, data in writes
    )
    info = None if fault is None else FaultInfo(FaultId(fault[0]).label, fault[1])
    return CommitRecord(
        cycle,
        pc_before,
        pc_after,
        slots,
        reg_writes,
        xmem_writes=tuple(XmemWrite(address, bytes(data)) for address, data in xmem),
        outcome=_outcome(outcome),
        fault=info,
        arith_events=tuple(arith),
        xmem_meta_writes=tuple(XmemMetaWrite(address, value) for address, value in meta),
    )


def _outcome(name: str) -> Outcome:
    if name in ("retired", "break", "halt", "fault"):
        return name  # type: ignore[return-value]  # checked against Outcome's values
    raise ValueError(f"the Rust model returned outcome {name!r}")


@contextmanager
def native_errors() -> Iterator[None]:
    """The extension's errors as this package's (``ipu_emu._native``'s
    docstring). Wrap only a call into the extension: a ``ValueError``,
    ``NotImplementedError`` or ``RuntimeError`` raised by Python code inside
    the block would be taken for the extension's."""
    try:
        yield
    except NotImplementedError as error:
        if len(error.args) != 3:  # not the extension's (slot, mnemonic, pc)
            raise
        slot, mnemonic, pc = error.args
        raise NotYetPortedError(f"{slot} {mnemonic}", slot=slot, mnemonic=mnemonic, pc=pc) from None
    except ValueError as error:
        raise ConfigurationError(str(error)) from None
    except RuntimeError as error:
        # A word's error: (class name, message). NotImplementedError is a
        # RuntimeError, but its clause comes first.
        args = error.args
        word_error = (
            _WORD_ERRORS.get(args[0]) if len(args) == 2 and isinstance(args[0], str) else None
        )
        if word_error is None:
            raise
        raise word_error(error.args[1]) from None
