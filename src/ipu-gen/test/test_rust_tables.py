"""The Rust tables generator checks every Rust handler against the spec.

``//src/ipu-emu/rust:isa_tables`` runs it at build time, so each failure here is
a build failure of the Rust emulator (planning/rust-port, #342).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ipu_gen import rust_tables
from ipu_gen.rust_tables import HandlerError

SLOTS = Path.cwd() / "src/ipu-emu/rust/core/src/slots"


def _handlers(**extra: str) -> dict[str, str]:
    """The repository's handler sources, with ``extra`` text appended per module."""
    sources = {path.stem: path.read_text() for path in SLOTS.glob("*.rs") if path.stem != "mod"}
    for module, text in extra.items():
        sources[module] = sources.get(module, "") + text
    return sources


def test_the_repository_handlers_match_the_spec():
    text = rust_tables.render_dispatch(None, _handlers())
    assert "slots::cond::execute_halt(ipu)" in text


def test_a_renamed_operand_fails():
    wrong = "pub fn execute_lr_set(ipu: &mut Ipu, dest: u32, src: u32) {}\n"
    with pytest.raises(HandlerError, match=r"slots/lr\.rs: execute_lr_set has parameters"):
        rust_tables.render_dispatch(None, _handlers(lr=wrong))


def test_a_missing_operand_fails():
    with pytest.raises(HandlerError, match="named as in instruction_spec.py"):
        rust_tables.render_dispatch(None, _handlers(lr="pub fn execute_lr_set(ipu: &mut Ipu) {}\n"))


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
