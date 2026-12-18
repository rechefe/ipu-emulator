"""A fuzz case: a program, the register and XMEM presets the host writes before
it runs, and the element format the model starts in; how one is drawn from a
seed, encoded into words, and kept as JSON.

A case names each op by slot, instance, mnemonic and operand names, never by
opcode, so a saved case keeps its meaning when ``instruction_spec.py`` gains
an instruction (opcodes come from position).
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ipu_emu.reference import xmem_rows
from ipu_fuzz.pool import OperandDomain, Pool
from ipu_isa.codec.disasm import program_text
from ipu_isa.codec.slot import SLOT_CODECS, WORD_CODEC
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import LANES, XMEM_BYTES
from ipu_isa.registers import REGISTER_DEFINITIONS
from ipu_isa.slots import Slot

#: The case file format's version.
CASE_VERSION = 1
#: The register banks a preset writes: the two that take 32-bit ints.
PRESET_BANKS = ("cr", "lr")
#: The most words a drawn program has.
MAX_WORDS = 32
#: The chance that an operand code is any code of its field, reserved or not.
ANY_CODE_CHANCE = 0.1


@dataclass(frozen=True)
class Op:
    """One non-NOP slot instance of a word.

    Attributes:
        slot: The slot.
        instance: Which instance of the slot.
        mnemonic: The instruction, as the spec spells it.
        operands: Encoded operand values, by operand name, in assembly order.
    """

    slot: Slot
    instance: int
    mnemonic: str
    operands: tuple[tuple[str, int], ...] = ()

    def slot_value(self) -> int:
        """The bits of this op's slot instance."""
        codes = [code for _, code in self.operands]
        return SLOT_CODECS[self.slot].encode_with_reserved(self.mnemonic, codes)


@dataclass(frozen=True)
class RegisterPreset:
    """A register the host writes before the program runs."""

    bank: str
    index: int
    value: int


@dataclass(frozen=True)
class XmemPreset:
    """XMEM bytes the host writes before the program runs."""

    address: int
    data: bytes


@dataclass(frozen=True)
class FuzzCase:
    """One program and its setup.

    Attributes:
        fmt: The element format the model starts in.
        program: Each word's non-NOP ops; an empty word is idle.
        registers: Register presets, written in order.
        xmem: XMEM presets, written in order.
    """

    fmt: ElementFormat
    program: tuple[tuple[Op, ...], ...]
    registers: tuple[RegisterPreset, ...] = ()
    xmem: tuple[XmemPreset, ...] = ()
    origin: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def words(self) -> list[int]:
        """The program's instruction words."""
        return [
            WORD_CODEC.pack({(op.slot, op.instance): op.slot_value() for op in word})
            for word in self.program
        ]

    def listing(self, presets_applied: bool = True) -> str:
        """The case as text: format, presets, then the program as assembly.

        Args:
            presets_applied: Whether the run wrote the presets; when not
                (a backend has not ported the host's writes), each is marked
                ``(not applied: not ported)``.
        """
        note = "" if presets_applied else "  (not applied: not ported)"
        lines = [f"format: {self.fmt.name}"]
        lines += [
            f"preset {r.bank.upper()}{r.index} = 0x{r.value:08x}{note}" for r in self.registers
        ]
        lines += [f"preset XMEM[0x{x.address:x}] = {x.data.hex()}{note}" for x in self.xmem]
        text = program_text(self.words()) if self.program else ""
        lines += [f"{pc:4d}: {line}" for pc, line in enumerate(text.splitlines())]
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        """The case file's content (``README.md``, "Corpus")."""
        return {
            "version": CASE_VERSION,
            "origin": dict(self.origin),
            "format": self.fmt.value,
            "registers": [[r.bank, r.index, r.value] for r in self.registers],
            "xmem": [[x.address, x.data.hex()] for x in self.xmem],
            "program": [
                [[op.slot.value, op.instance, op.mnemonic, dict(op.operands)] for op in word]
                for word in self.program
            ],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FuzzCase:
        """A case from :meth:`to_json`'s content.

        Raises:
            ValueError: An unknown version, or a malformed case.
        """
        if data.get("version") != CASE_VERSION:
            raise ValueError(f"case version {data.get('version')!r}; expected {CASE_VERSION}")
        program = tuple(
            tuple(
                Op(Slot(slot), int(instance), str(mnemonic), _operands(slot, mnemonic, ops))
                for slot, instance, mnemonic, ops in word
            )
            for word in data["program"]
        )
        return cls(
            fmt=ElementFormat(data["format"]),
            program=program,
            registers=tuple(
                RegisterPreset(str(b), int(i), int(v)) for b, i, v in data["registers"]
            ),
            xmem=tuple(XmemPreset(int(a), bytes.fromhex(d)) for a, d in data["xmem"]),
            origin=dict(data.get("origin", {})),
        )

    def dumps(self) -> str:
        """:meth:`to_json` as the text of a case file."""
        return json.dumps(self.to_json(), indent=1) + "\n"


def _operands(slot: str, mnemonic: str, ops: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    """The operands of a case file's op, in the spec's assembly order."""
    instruction = SLOT_CODECS[Slot(slot)].instruction(mnemonic)
    names = [operand.name for operand in instruction.operands]
    if sorted(names) != sorted(ops):
        raise ValueError(f"{slot} {mnemonic}: operands {sorted(ops)}; the spec has {names}")
    return tuple((name, int(ops[name])) for name in names)


def _code(rng: random.Random, domain: OperandDomain) -> int:
    size = 1 << domain.bits
    if rng.random() < ANY_CODE_CHANCE:
        return rng.randrange(size)
    for _ in range(16):
        code = rng.randrange(size)
        if code not in domain.reserved:
            return code
    return next((c for c in range(size) if c not in domain.reserved), 0)


def _word(rng: random.Random, pool: Pool, density: float) -> tuple[Op, ...]:
    ops = []
    for slot, instance in pool.instances:
        choices = pool.ops.get(slot, ())
        if choices and rng.random() < density:
            pick = rng.choice(choices)
            codes = tuple((d.name, _code(rng, d)) for d in pick.operands)
            ops.append(Op(slot, instance, pick.mnemonic, codes))
    return tuple(ops)


def _presets(
    rng: random.Random, fmt: ElementFormat
) -> tuple[tuple[RegisterPreset, ...], tuple[XmemPreset, ...]]:
    registers = []
    for _ in range(rng.randint(0, 4)):
        bank = rng.choice(PRESET_BANKS)
        index = rng.randrange(REGISTER_DEFINITIONS[bank]["count"])
        registers.append(RegisterPreset(bank, index, rng.getrandbits(32)))
    rows = min(xmem_rows(fmt), XMEM_BYTES // LANES)
    xmem = []
    for _ in range(rng.randint(0, 3)):
        size = rng.randint(1, LANES)
        address = rng.randrange(rows) * LANES + rng.randrange(LANES - size + 1)
        xmem.append(XmemPreset(address, rng.randbytes(size)))
    return tuple(registers), tuple(xmem)


def case_rng(seed: int, index: int) -> random.Random:
    """The generator of case ``index`` of seed ``seed``: each case is drawn
    on its own, so one is reproduced from (seed, index) alone."""
    return random.Random(f"ipu-fuzz:{seed}:{index}")


def draw_case(pool: Pool, seed: int, index: int) -> FuzzCase:
    """Case ``index`` of seed ``seed``: the same pool, seed and index give the
    same case.

    Args:
        pool: What to draw from.
        seed: The campaign's seed.
        index: The case's number within the campaign.

    Returns:
        The case.
    """
    rng = case_rng(seed, index)
    fmt = rng.choice(pool.formats)
    density = rng.choice((0.05, 0.2, 0.5, 0.9))
    program = tuple(_word(rng, pool, density) for _ in range(rng.randint(1, MAX_WORDS)))
    registers, xmem = _presets(rng, fmt)
    return FuzzCase(fmt, program, registers, xmem, {"seed": seed, "case": index})


def load_case(text: str) -> FuzzCase:
    """A case from a case file's text."""
    return FuzzCase.from_json(json.loads(text))
