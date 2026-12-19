"""What the fuzzer may put in a program: the spec's instructions that the Rust
backend has ported, and the element formats both backends accept.

Nothing here is hand-listed. The instructions are ``ipu_isa``'s view of
``instruction_spec.py``; the Rust backend's ported list is its own load-time
check, read through the reference API: ``load_program`` of a word holding an
instruction with no Rust handler raises
:class:`~ipu_emu.reference.NotYetPortedError` naming that instruction
(``ipu_emu.rust_model``). A slot port adds handlers, the check accepts them,
and the pool grows with no edit here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ipu_emu.reference import ConfigurationError, NotYetPortedError, ReferenceModel
from ipu_isa.codec.slot import SLOT_CODECS, WORD_CODEC
from ipu_isa.faults import reserved_operand_codes
from ipu_isa.formats import ElementFormat
from ipu_isa.slots import Slot
from ipu_isa.view import Instruction, Isa, isa

#: Whether an instruction may be fuzzed (the Rust backend has ported it).
PortedCheck = Callable[[Instruction], bool]


@dataclass(frozen=True)
class OperandDomain:
    """The codes one operand's field can hold.

    Attributes:
        name: The operand's name in ``instruction_spec.py``.
        bits: The field's width.
        reserved: The codes that mean nothing (``ipu_isa.faults``): a word
            holding one faults F-1 when it runs.
    """

    name: str
    bits: int
    reserved: frozenset[int]


@dataclass(frozen=True)
class PoolInstruction:
    """One instruction the fuzzer may draw.

    Attributes:
        slot: Its slot.
        mnemonic: Its mnemonic, as the spec spells it.
        operands: Each operand's codes, in assembly order.
    """

    slot: Slot
    mnemonic: str
    operands: tuple[OperandDomain, ...]


@dataclass(frozen=True)
class Pool:
    """Everything a fuzz case is drawn from.

    Attributes:
        instances: Every (slot, instance) of the word, in layout order.
        ops: Per slot, its ported instructions other than ``NOP``, in spec order.
        formats: The element formats a model starts in, in enum order.
    """

    instances: tuple[tuple[Slot, int], ...]
    ops: Mapping[Slot, tuple[PoolInstruction, ...]]
    formats: tuple[ElementFormat, ...]

    def instruction(self, slot: Slot, mnemonic: str) -> PoolInstruction:
        """The pool's ``mnemonic`` of ``slot``.

        Raises:
            KeyError: The pool has no such instruction.
        """
        for op in self.ops.get(slot, ()):
            if op.mnemonic == mnemonic:
                return op
        raise KeyError(f"{slot} {mnemonic} is not in the fuzz pool")

    def names(self) -> tuple[str, ...]:
        """``slot MNEMONIC`` of every non-NOP instruction, in layout order."""
        return tuple(f"{slot} {op.mnemonic}" for slot in self.ops for op in self.ops[slot])


def _domain(view: Isa, instruction: Instruction) -> tuple[OperandDomain, ...]:
    domains = []
    for operand in instruction.operands:
        bits = view.layout.operand_bits[operand.type.name]
        reserved = frozenset(reserved_operand_codes(operand.type, bits))
        domains.append(OperandDomain(operand.name, bits, reserved))
    return tuple(domains)


def probe_word(instruction: Instruction) -> int:
    """A one-word program's word: ``instruction`` (all-zero operand codes) in
    instance 0 of its slot, every other slot instance ``NOP``."""
    value = SLOT_CODECS[instruction.slot].encode_with_reserved(
        instruction.mnemonic, [0] * len(instruction.operands)
    )
    return WORD_CODEC.pack({(instruction.slot, 0): value})


def rust_ported() -> PortedCheck:
    """The Rust backend's ported list, as its ``load_program`` reports it.

    Returns:
        A check that loads a one-word program holding the instruction into a
        Rust model: ported unless it raises ``NotYetPortedError`` for that
        instruction. The model runs in FP32, the mode that refuses no
        instruction on load (``ACTIVATE.EXACT`` is FP32 only, ADR 0007).

    Raises:
        ConfigurationError: The Rust backend is not built.
    """
    model = ReferenceModel(ElementFormat.FP32, backend="rust")

    def ported(instruction: Instruction) -> bool:
        try:
            model.load_program([probe_word(instruction)])
        except NotYetPortedError as error:
            if (error.slot, error.mnemonic) != (instruction.slot.value, instruction.mnemonic):
                raise
            return False
        return True

    return ported


def _formats() -> tuple[ElementFormat, ...]:
    accepted = []
    for fmt in ElementFormat:
        try:
            ReferenceModel(fmt, backend="python")
        except ConfigurationError:
            continue
        accepted.append(fmt)
    return tuple(accepted)


def build_pool(ported: PortedCheck | None = None, view: Isa | None = None) -> Pool:
    """The fuzz pool: the spec's instructions that ``ported`` accepts.

    Args:
        ported: Which instructions to draw; default ``rust_ported()``.
        view: The ISA; default ``ipu_isa.isa()``.

    Returns:
        The pool. A slot's ``NOP`` is never drawn as an op: an empty slot
        instance is ``NOP``.
    """
    view = isa() if view is None else view
    check = rust_ported() if ported is None else ported
    instances: list[tuple[Slot, int]] = []
    ops: dict[Slot, tuple[PoolInstruction, ...]] = {}
    for slot in view.layout.layout_order:
        instances.extend((slot, k) for k in range(view.slots[slot].count))
        drawn = tuple(
            PoolInstruction(slot, i.mnemonic, _domain(view, i))
            for i in view.instructions(slot)
            if i.mnemonic.upper() != "NOP" and check(i)
        )
        if drawn:
            ops[slot] = drawn
    return Pool(tuple(instances), ops, _formats())
