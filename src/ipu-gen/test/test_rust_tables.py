"""The Rust tables generator checks every Rust handler against the spec.

``//src/ipu-emu/rust:isa_tables`` runs it at build time, so each failure here is
a build failure of the Rust emulator (planning/rust-port, #342).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ipu_gen import rust_tables
from ipu_gen.rust_tables import HandlerError
from ipu_isa.operand_types import OPERAND_TYPES
from ipu_isa.slots import Slot
from ipu_isa.timing import View
from ipu_isa.view import isa

SLOTS = Path.cwd() / "src/ipu-emu/rust/core/src/slots"


def _handlers(**extra: str) -> dict[str, str]:
    """The repository's handler sources, with ``extra`` text appended per module."""
    sources = {path.stem: path.read_text() for path in SLOTS.glob("*.rs") if path.stem != "mod"}
    for module, text in extra.items():
        sources[module] = sources.get(module, "") + text
    return sources


def _replacing(**modules: str) -> dict[str, str]:
    """The repository's handler sources, with each module in ``modules`` replaced."""
    return {**_handlers(), **modules}


def test_the_repository_handlers_match_the_spec():
    text = rust_tables.render_dispatch(None, _handlers())
    assert "slots::cond::execute_halt(ipu)" in text


def test_a_renamed_operand_fails():
    wrong = "pub fn execute_lr_set(ipu: &mut Ipu, dest: u32, src: u32) {}\n"
    with pytest.raises(HandlerError, match=r"slots/lr\.rs: execute_lr_set has parameters"):
        rust_tables.render_dispatch(None, _replacing(lr=wrong))


def test_a_missing_operand_fails():
    with pytest.raises(HandlerError, match="named as in instruction_spec.py"):
        rust_tables.render_dispatch(
            None, _replacing(lr="pub fn execute_lr_set(ipu: &mut Ipu) {}\n")
        )


def test_a_handler_for_no_instruction_fails():
    with pytest.raises(HandlerError, match="execute_nothing names no lr instruction"):
        rust_tables.render_dispatch(
            None, _handlers(lr="pub fn execute_nothing(ipu: &mut Ipu) {}\n")
        )


def test_a_handler_defined_twice_fails():
    twice = "pub fn execute_halt(ipu: &mut Ipu) {}\n"
    with pytest.raises(HandlerError, match="execute_halt is defined twice"):
        rust_tables.render_dispatch(None, _handlers(cond=twice))


def test_a_module_for_no_slot_fails():
    with pytest.raises(HandlerError, match="is no slot's module"):
        rust_tables.render_dispatch(None, _handlers(bogus=""))


def test_the_cli_reports_a_mismatch(tmp_path):
    from click.testing import CliRunner

    from ipu_gen.cli import cli

    lr = tmp_path / "lr.rs"
    lr.write_text("pub fn execute_lr_set(ipu: &mut Ipu, x: u32, y: u32) {}\n")
    result = CliRunner().invoke(cli, ["rust-tables", "--out-dir", str(tmp_path / "out"), str(lr)])
    assert result.exit_code != 0
    assert "named as in instruction_spec.py" in result.output


def _lr_instruction(type_name: str):
    """An LR-slot instruction whose write operand has type ``type_name``."""
    view = isa()
    return next(
        instruction
        for instruction in view.instructions(Slot.LR)
        if any(op.write and op.type.name == type_name for op in instruction.operands)
    )


def test_the_lr_write_rule_comes_from_the_write_operands_banks():
    single = _lr_instruction("LrIdx")
    pair = _lr_instruction("LrdIdx")
    index = next(i for i, op in enumerate(pair.operands) if op.write)
    assert rust_tables._lr_write(single).startswith("LrWrite::Lr(")
    assert rust_tables._lr_write(pair) == f"LrWrite::Pair({index})"
    halt = next(i for i in isa().instructions(Slot.COND) if i.mnemonic == "HALT")
    assert rust_tables._lr_write(halt) == "LrWrite::None"
    text = rust_tables.render_isa_tables(None)
    assert "lr_write: LrWrite::Pair(" in text
    assert "lr_write: LrWrite::Lr(" in text


def test_an_lr_write_to_another_bank_fails_generation():
    instruction = _lr_instruction("LrIdx")
    operands = tuple(
        replace(op, type=OPERAND_TYPES["CrIdx"]) if op.write else op for op in instruction.operands
    )
    with pytest.raises(ValueError, match="not an LR or LRD target"):
        rust_tables._lr_write(replace(instruction, operands=operands))


def test_a_ported_instruction_reading_a_forwarded_view_fails_generation():
    instruction = _lr_instruction("LrIdx")
    operands = tuple(
        replace(op, read=View.FORWARDED) if op.read is not None else op
        for op in instruction.operands
    )
    assert any(op.read is not None for op in operands)
    rust_tables._check_reads(instruction)
    with pytest.raises(HandlerError, match="reads only cycle_start views"):
        rust_tables._check_reads(replace(instruction, operands=operands))
