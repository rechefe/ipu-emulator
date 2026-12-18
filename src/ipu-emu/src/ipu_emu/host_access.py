"""The reference model's checks on host accesses (IPU-FLT-7) and its run status.

The implementation behind ``ipu_emu.reference``, split out to keep that module
short; not part of the API. Every refusal is a ``ConfigurationError`` whose
message the API's callers see.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping

from ipu_emu.errors import ConfigurationError
from ipu_emu.geometry import row_fault, xmem_element_width_bytes
from ipu_emu.ipu_state import INST_MEM_SIZE, IpuState
from ipu_emu.run_status import RunState, Status
from ipu_isa.constants import CR_READ_ONLY_INITIAL_VALUES
from ipu_isa.registers import REGISTER_DEFINITIONS, RegisterDefinition

__all__ = [
    "TABLE_IDS",
    "check_pc",
    "check_steppable",
    "checked_table_set",
    "checked_tables",
    "register",
    "register_write",
    "vector_bank_write",
    "run_status",
    "vector_bank_bytes",
]

#: The table IDs a CR can hold: 0 .. 15.
TABLE_IDS = 16


def register(name: str, index: int) -> tuple[RegisterDefinition, int]:
    """Register *index* of bank *name*: its definition and its size in bytes."""
    definition = REGISTER_DEFINITIONS.get(name)
    if definition is None:
        raise ConfigurationError(f"no register {name!r}; registers: {sorted(REGISTER_DEFINITIONS)}")
    if not 0 <= index < definition["count"]:
        raise ConfigurationError(f"{name} has registers 0..{definition['count'] - 1}, not {index}")
    return definition, definition["size_bytes"]


def register_write(name: str, value: int | bytes, index: int) -> tuple[int, bytes]:
    """The bytes ``write_register(name, value, index)`` writes, and the bank
    offset it writes them at, once the write is checked.

    Raises:
        ConfigurationError: No such register, a read-only CR, or a value
            that is not the register's size.
    """
    definition, size = register(name, index)
    if name == "cr" and index in CR_READ_ONLY_INITIAL_VALUES:
        raise ConfigurationError(f"CR{index} is read-only to the host")
    if definition["vector"]:
        if not isinstance(value, (bytes, bytearray)) or len(value) != size:
            raise ConfigurationError(f"{name}[{index}] takes {size} bytes")
        return index * size, bytes(value)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 1 << (8 * size):
        raise ConfigurationError(f"{name}[{index}] takes an unsigned {8 * size}-bit int")
    return index * size, value.to_bytes(size, "little")


def vector_bank_write(name: str, offset: int, data: bytes) -> None:
    """Check ``write_register_bytes(name, offset, data)``.

    Raises:
        ConfigurationError: No such vector bank, or the range is outside it.
    """
    size = vector_bank_bytes(name)
    if offset < 0 or offset + len(data) > size:
        raise ConfigurationError(
            f"{name}[{offset}:{offset + len(data)}] is outside the bank's {size} bytes"
        )


def vector_bank_bytes(name: str) -> int:
    """The size in bytes of the vector bank *name* (every register of it)."""
    definition = REGISTER_DEFINITIONS.get(name)
    if definition is None or not definition["vector"]:
        vectors = sorted(n for n, d in REGISTER_DEFINITIONS.items() if d["vector"])
        raise ConfigurationError(f"no vector register bank {name!r}; banks: {vectors}")
    return definition["count"] * definition["size_bytes"]


def check_pc(pc: object, *, past_imem: bool, what: str) -> int:
    """*pc* when it is a word of IMEM (or, with *past_imem*, the IMEM depth)."""
    last = INST_MEM_SIZE if past_imem else INST_MEM_SIZE - 1
    if isinstance(pc, bool) or not isinstance(pc, int) or not 0 <= pc <= last:
        raise ConfigurationError(f"{what} 0..{last}, not {pc!r}")
    return pc


def _quit_past_imem(state: IpuState) -> bool:
    """A debugger quit moved the PC past IMEM (``ipu_debug``'s quit). A
    program that runs off IMEM is not this: its next fetch faults F-2."""
    return bool(state.quit_requested and state.program_counter >= INST_MEM_SIZE)


def run_status(state: IpuState, started: bool) -> Status:
    """The run state, PC and (when faulted) the fault of *state*; *started*
    says whether a word has been stepped or run since the program loaded."""
    halt = state.halt
    if halt is not None and halt.reason == "fault":
        return Status(RunState.FAULTED, halt.pc, halt.fault)
    if halt is not None:
        return Status(RunState.HALTED, halt.pc)  # the HALT word's PC
    if not started or _quit_past_imem(state):
        # Before the first word, or a debugger quit that moved the PC past IMEM.
        return Status(RunState.HALTED, state.program_counter)
    return Status(RunState.RUNNING, state.program_counter)


def check_steppable(state: IpuState, status: Status) -> None:
    """Refuse to step or run a faulted model, or one halted for good."""
    if status.state is RunState.FAULTED:
        fault = status.fault.label if status.fault is not None else "?"
        raise ConfigurationError(f"faulted ({fault} at PC {status.pc}): reset first (IPU-FLT-7)")
    if state.halt is not None:
        raise ConfigurationError("halted after HALT: reset or load a program first")
    if _quit_past_imem(state):
        raise ConfigurationError(
            f"PC {state.program_counter} is past IMEM: reset or load a program first"
        )


def checked_table_set(
    state: IpuState, tables: Mapping[int, tuple[int, int]]
) -> dict[int, tuple[int, int]]:
    """A copy of *tables* once every ID, first row and row count is an int,
    every ID is 0-15 and every table lies inside XMEM."""
    return checked_tables(xmem_element_width_bytes(state), tables)


def checked_tables(
    element_bytes: int, tables: Mapping[int, tuple[int, int]]
) -> dict[int, tuple[int, int]]:
    """:func:`checked_table_set` in the format of *element_bytes* bytes per element."""
    checked: dict[int, tuple[int, int]] = {}
    for table_id, (first_row, rows) in tables.items():
        for value in (table_id, first_row, rows):
            try:
                operator.index(value)
            except TypeError:
                raise ConfigurationError(
                    f"table {table_id!r}: a table ID, first row and row count are ints, "
                    f"got {value!r}"
                ) from None
        if not 0 <= table_id < TABLE_IDS:
            raise ConfigurationError(f"table ID {table_id} is not 0..{TABLE_IDS - 1}")
        last_row = first_row + rows - 1
        detail = (
            "has no rows"
            if rows < 1
            else row_fault(element_bytes, first_row) or row_fault(element_bytes, last_row)
        )
        if detail is not None:
            raise ConfigurationError(
                f"table {table_id}, rows {first_row}..{last_row}, is not inside XMEM: {detail}"
            )
        checked[table_id] = (first_row, rows)
    return checked
