"""One ISA entry is enough for the generators (E03-24, Part A).

The SV package, the instruction reference, the editor data and the Rust
emulator's decode and dispatch tables rendered from the ISA with ``TESTNEG``
added name it, and every ``*_WIDTH`` localparam stays as the E02-03 golden
pins it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from one_edit import MNEMONIC, RUST_HANDLER_SOURCE, view_with_dummy

from ipu_gen import docs_pages, rust_tables, sv_package, vscode_data
from ipu_isa.slots import Slot
from ipu_isa.view import isa

GOLDEN = Path.cwd() / "src/ipu-gen/test/baselines/ipu_instr_pkg.sv"
_LOCALPARAM = re.compile(r"localparam int unsigned (\w+) = (\d+);")


@pytest.fixture(scope="module")
def view():
    return view_with_dummy()


def test_the_sv_package_names_it_and_keeps_every_width(view):
    text = sv_package.render_sv_package(view=view)
    opcode = len(isa().instructions(Slot.LR))  # the next free one, whatever LR has today
    bits = view.layout.unions[Slot.LR].opcode_bits
    assert f"LR_INST_OPCODE_TESTNEG = {bits}'d{opcode}" in text
    assert re.search(r"^\s*} testneg;$", text, re.MULTILINE)
    assert dict(_LOCALPARAM.findall(text)) == dict(_LOCALPARAM.findall(GOLDEN.read_text()))


def test_the_instruction_reference_documents_it(view, tmp_path):
    page = tmp_path / "instructions.md"
    docs_pages.generate_instruction_docs(page, view)
    assert f"### `{MNEMONIC}` — Test negate" in page.read_text()


def test_the_editor_data_lists_it(view):
    assert MNEMONIC in vscode_data.render_hover_data(None, view)
    assert MNEMONIC in vscode_data.render_tmlanguage(view)


def test_the_rust_tables_decode_it(view):
    text = rust_tables.render_isa_tables(view)
    opcode = len(isa().instructions(Slot.LR))
    assert f"pub static LR_{MNEMONIC}: InstructionSpec" in text
    assert f'slot: Slot::Lr,\n    opcode: {opcode},\n    mnemonic: "{MNEMONIC}",' in text


def test_the_rust_dispatch_calls_its_one_handler(view):
    lr = (Path.cwd() / "src/ipu-emu/rust/core/src/slots/lr.rs").read_text()
    without = rust_tables.render_dispatch(view, {"lr": lr})
    assert "execute_testneg" not in without  # no handler: decoded, but not ported
    with_handler = rust_tables.render_dispatch(view, {"lr": lr + RUST_HANDLER_SOURCE})
    opcode = len(isa().instructions(Slot.LR))
    assert (
        f"(Slot::Lr, {opcode}) => slots::lr::execute_testneg(ipu, op.operands[0], op.operands[1])"
        in with_handler
    )
