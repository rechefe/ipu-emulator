"""Capture an emulator test's program and inputs as a parity :class:`Case`
(planning/rust-port, #343).

:func:`inputs_of` reads a state before it runs its first word, its presets
made (``emu_support``'s CR halves, ``cr`` and ``setup``, and whatever the
test wrote since), and returns the host calls that make the same presets on
a new ``ReferenceModel``: each register, XMEM byte span and metadata word that
differs from a new state, the fault enable bits and the table set.
:func:`case_of` adds the program in IMEM, how many words the test ran, and
how the run ended (its status and ``Stats`` counters), which the replay
checks its Python run against. A state whose presets the reference API
cannot make raises :class:`Unreplayable`.

This module reads the emulator's internals; the replay itself
(``parity_replay``) reaches the models through the reference API only.
Not captured: what a test changes during a run (a debug callback's writes),
and constant-ones provenance (a statistic of the identity multiplies, which
the API does not set).
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from typing import Any

from parity_replay import COUNTERS, Case, Expected, HostCall

from ipu_emu.activations import AaqOptions, ActivationParams
from ipu_emu.host_access import run_status
from ipu_emu.ipu_state import IpuState
from ipu_isa.codec.word import DecodedWord
from ipu_isa.constants import CR_READ_ONLY_INITIAL_VALUES
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.registers import REGISTER_DEFINITIONS

__all__ = ["Unreplayable", "case_of", "expected_of", "inputs_of"]


class Unreplayable(Exception):
    """The state holds something the reference API cannot set; the message says what."""


def inputs_of(state: IpuState) -> tuple[HostCall, ...]:
    """The host calls that preset a new ``ReferenceModel`` as *state* is preset.

    Args:
        state: A state with no word run yet.

    Returns:
        The calls, in order: fault enable bits, the table set, registers (in
        ``REGISTER_DEFINITIONS`` order), XMEM, then metadata.

    Raises:
        Unreplayable: The state differs from a new one in what the API cannot set.
    """
    _check_replayable(state)
    fresh = _fresh_banks(state.fmt)
    calls = [*_fault_enables(state), *_tables(state)]
    for name, definition in REGISTER_DEFINITIONS.items():
        calls.extend(
            _register_calls(name, definition, bytes(state.regfile.view(name)), fresh[name])
        )
    calls.extend(_xmem_calls(state))
    return tuple(calls)


def case_of(state: IpuState, inputs: tuple[HostCall, ...]) -> Case:
    """The case of *state* after a test ran it: its program, *inputs*, a
    budget of the words it ran (plus one when the run halted or faulted: the
    word that faulted counts in no statistic) and how the run ended.

    Raises:
        Unreplayable: IMEM holds an empty word inside the program, which a
            program file cannot express.
    """
    words = []
    for pc, word in enumerate(state.inst_mem[0 : state.program_length]):
        if word is None:
            raise Unreplayable(f"IMEM holds no word at PC {pc}, inside the program")
        words.append(DecodedWord(word).to_word())
    budget = words_run(state) + (state.halt is not None)
    return Case(state.fmt, tuple(words), inputs, budget, expected=expected_of(state))


def expected_of(state: IpuState) -> Expected:
    """How the last run of *state* ended: its status and ``Stats`` counters
    (``cycles`` is :func:`words_run`: a lockstep run sets no ``total_cycles``)."""
    counters = tuple(
        words_run(state) if name == "cycles" else getattr(state.stats, name) for name in COUNTERS
    )
    return Expected(run_status(state, True), counters)


def words_run(state: IpuState) -> int:
    """The words the last run of *state* retired: each counts once, as an
    active or an idle multiplier cycle (a runner also sets ``total_cycles``)."""
    stats = state.stats
    return max(stats.total_cycles, stats.mult_active_cycles + stats.mult_idle_cycles)


def _check_replayable(state: IpuState) -> None:
    reasons = {
        "a prototyping state (D8: the Rust backend runs the faithful model only)": (
            state.prototyping
        ),
        "activation parameters": state.activation != ActivationParams(),
        "AAQ options": state.aaq != AaqOptions(),
        "sticky fault flags": bool(state.faults.sticky),
        "sticky arithmetic flags": bool(state.arith_flags),
        "a run already started": state.halt is not None or state.program_counter != 0,
    }
    found = [reason for reason, applies in reasons.items() if applies]
    if found:
        raise Unreplayable("the API cannot preset " + ", ".join(found))


def _fault_enables(state: IpuState) -> Iterator[HostCall]:
    for fault in FaultId:
        if not state.faults.enable.get(fault, True):
            yield HostCall("set_fault_enable", (fault, False))


def _tables(state: IpuState) -> Iterator[HostCall]:
    if state.table_map is not None:
        yield HostCall("bind_tables", (dict(state.table_map),))


@cache
def _fresh_banks(fmt: ElementFormat) -> dict[str, bytes]:
    """Every register bank of a new state in *fmt*."""
    state = IpuState(fmt=fmt)
    return {name: bytes(state.regfile.view(name)) for name in REGISTER_DEFINITIONS}


def _register_calls(name: str, definition: Any, mine: bytes, new: bytes) -> Iterator[HostCall]:
    if mine == new:
        return
    size = definition["size_bytes"]
    if definition["vector"]:
        first, last = _differing_span(mine, new)
        yield HostCall("write_register_bytes", (name, first, mine[first:last]))
        return
    for index in range(definition["count"]):
        value = mine[index * size : (index + 1) * size]
        if value == new[index * size : (index + 1) * size]:
            continue
        if name == "cr" and index in CR_READ_ONLY_INITIAL_VALUES:
            raise Unreplayable(f"the API cannot preset the read-only CR{index}")
        yield HostCall("write_register", (name, int.from_bytes(value, "little"), index))


def _differing_span(a: bytes, b: bytes) -> tuple[int, int]:
    """The first differing byte and one past the last of *a* and *b* (same size)."""
    differing = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return differing[0], differing[-1] + 1


def _xmem_calls(state: IpuState) -> Iterator[HostCall]:
    for base, page in state.xmem.touched_pages():
        data = bytes(page)
        stripped = data.strip(b"\x00")
        if stripped:
            first = len(data) - len(data.lstrip(b"\x00"))
            yield HostCall("write_xmem", (base + first, stripped))
    for address, word in state.xmem.touched_metadata():
        yield HostCall("write_xmem_metadata", (address, word))
