"""One ISA entry and one handler are enough, end to end (E03-24, Part B).

Copies the ``ipu_isa``, ``ipu_as`` and ``ipu_emu`` sources to a temporary
directory, makes exactly two edits (the ``TESTNEG`` entry into
``instruction_spec.py``, its handler into the LR slot module ``ipu_emu/slots/lr.py``), then assembles and runs
``SET LR0 CR2 ;; TESTNEG LR1 LR0 ;; HALT ;;`` in a fresh interpreter that
imports the copies. ``KNOWN_MANUAL_EDITS`` lists any further edit adding an
instruction still needs; it is empty, and a listed edit that is no longer
needed fails the test, so the list can only shrink.

The Rust emulator takes the same spec entry and one Rust handler
(``RUST_HANDLER_SOURCE``, into ``core/src/slots/lr.rs``): the test generates
its tables from the edited spec copy with ``ipu_gen``, compiles the copied
crate with the toolchain's ``rustc``, and runs ``TESTNEG LR1 LR0 ;; HALT ;;``
(planning/rust-port, #342). The Rust model has no register file yet, so the
commit records are the evidence.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from one_edit import ENTRY_SOURCE, HANDLER_SOURCE, RUST_HANDLER_SOURCE

import ipu_as
import ipu_emu
import ipu_isa

#: (file under the copied packages, old text, new text, reason and the issue
#: that removes it). Empty: E03-11 made the spec the only ISA input.
KNOWN_MANUAL_EDITS: list[tuple[str, str, str, str]] = []

SPEC = "ipu_isa/instruction_spec.py"
HANDLERS = "ipu_emu/slots/lr.py"

#: Where each edit goes: the end of the spec's "lr" dict, and the start of
#: the LR handlers.
_LR_OPEN = '    "lr": {\n'
_SLOT_CLOSE = "\n    },\n"
_HANDLER_ANCHOR = "def execute_lr_add(ipu"

PROGRAM = "SET LR0 CR2 ;; TESTNEG LR1 LR0 ;; HALT ;;"

RUN = f"""
import ipu_as
import ipu_emu
import ipu_isa
from ipu_as.lark_tree import assemble
from ipu_emu.emulator import load_program, run_until_complete
from ipu_emu.ipu_state import IpuState
from ipu_isa.codec.word import DecodedWord

for package in (ipu_isa, ipu_as, ipu_emu):
    assert package.__file__.startswith({{root!r}}), package.__file__
state = IpuState()
state.regfile.set_cr(2, 5)
load_program(state, [DecodedWord.from_word(word) for word in assemble({PROGRAM!r})])
run_until_complete(state)
print(state.regfile.get_lr(1))
"""


#: The Rust crate's sources and the generator, from the runfiles (BUILD data).
RUST_CORE = Path.cwd() / "src/ipu-emu/rust/core/src"
IPU_GEN = Path.cwd() / "src/ipu-gen/src/ipu_gen"
RUST_HANDLERS = "rust/src/slots/lr.rs"

#: Assemble the program and generate the Rust tables, both from the copies.
GENERATE = """
import sys
from pathlib import Path

import ipu_gen.rust_tables
import ipu_isa
from ipu_as.lark_tree import assemble
from ipu_isa.codec.word import pack_program

root = Path(sys.argv[1])
assert ipu_isa.__file__.startswith(str(root)), ipu_isa.__file__
assert ipu_gen.rust_tables.__file__.startswith(str(root)), ipu_gen.rust_tables.__file__
src = root / "rust/src"
ipu_gen.rust_tables.generate_rust_tables(src, sorted((src / "slots").glob("*.rs")))
(root / "program.bin").write_bytes(pack_program(assemble(sys.argv[2])))
"""

#: Load and run a program file; print each commit record, or the unported op.
RUST_MAIN = """
use ipu_emu_core::{LoadError, Model};

fn main() {
    let path = std::env::args().nth(1).expect("a program file");
    let mut model = Model::new(1_000_000);
    match model.load_program(&std::fs::read(path).expect("readable")) {
        Ok(()) => {}
        Err(LoadError::NotPorted(op)) => {
            println!("not ported: {} {} at {}", op.slot.name(), op.mnemonic, op.pc);
            return;
        }
        Err(LoadError::Config(message)) => panic!("{message}"),
    }
    let mut records = Vec::new();
    model.run(None, &mut records).expect("steppable");
    for record in &records {
        let ops: Vec<String> = record
            .slots
            .iter()
            .map(|op| {
                let fields: Vec<String> =
                    op.fields().map(|(name, value)| format!("{name}={value}")).collect();
                format!("{} {}", op.instruction.mnemonic, fields.join(" "))
            })
            .collect();
        println!("{} {}: {}", record.pc_before, record.outcome.name(), ops.join(", "));
    }
}
"""

RUST_PROGRAM = "TESTNEG LR1 LR0 ;; HALT ;;"


def _copy_sources(root: Path) -> None:
    for package in (ipu_isa, ipu_as, ipu_emu):
        source = Path(package.__file__).parent
        shutil.copytree(source, root / source.name, ignore=shutil.ignore_patterns("__pycache__"))


def _insert_entry(root: Path) -> None:
    path = root / SPEC
    text = path.read_text(encoding="utf-8")
    start = text.index(_LR_OPEN)
    end = text.index(_SLOT_CLOSE, start)
    path.write_text(text[: end + 1] + ENTRY_SOURCE + text[end + 1 :], encoding="utf-8")


def _insert_handler(root: Path) -> None:
    path = root / HANDLERS
    text = path.read_text(encoding="utf-8")
    at = text.index(_HANDLER_ANCHOR)
    path.write_text(text[:at] + HANDLER_SOURCE + text[at:], encoding="utf-8")


def _apply_manual_edits(root: Path, skip: int | None = None) -> None:
    for index, (file, old, new, _) in enumerate(KNOWN_MANUAL_EDITS):
        if index == skip:
            continue
        path = root / file
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, f"{file}: the listed edit no longer applies"
        path.write_text(text.replace(old, new), encoding="utf-8")


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), *sys.path]))
    return subprocess.run(
        [sys.executable, "-c", RUN.format(root=str(root))],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _copy_sources(tmp_path)
    return tmp_path


def test_two_edits_add_a_working_instruction(root: Path):
    _insert_entry(root)
    _insert_handler(root)
    _apply_manual_edits(root)
    result = _run(root)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == -5 & 0xFFFFFFFF


def test_without_the_handler_the_emulator_names_the_missing_handler(root: Path):
    _insert_entry(root)
    _apply_manual_edits(root)
    result = _run(root)
    assert result.returncode != 0
    assert "names handler ipu_emu.slots.lr.execute_testneg, which does not exist" in result.stderr


@pytest.mark.parametrize("index", range(len(KNOWN_MANUAL_EDITS)))
def test_every_listed_manual_edit_is_still_needed(root: Path, index: int):
    _insert_entry(root)
    _insert_handler(root)
    _apply_manual_edits(root, skip=index)
    assert _run(root).returncode != 0, f"{KNOWN_MANUAL_EDITS[index][0]} is no longer needed"


def _sysroot(root: Path) -> Path:
    """A sysroot of the toolchain's standard library: ``lib/rustlib/<target>/lib``.

    The runfiles hold the library files, but not as a tree rustc can find on
    its own (they may resolve into Bazel's repository cache), so link them.
    """
    files = [Path(p).absolute() for p in os.environ["RUST_STDLIB"].split()]
    std = next(f for f in files if f.name.startswith("libstd-"))
    lib = root / "sysroot/lib/rustlib" / std.parent.parent.name / "lib"
    lib.mkdir(parents=True)
    for file in files:
        if file.parent == std.parent:
            (lib / file.name).symlink_to(file)
    return root / "sysroot"


def _rustc(root: Path, *args: str | Path) -> None:
    rustc = Path(os.environ["RUSTC"]).absolute()
    sysroot = root / "sysroot" if (root / "sysroot").exists() else _sysroot(root)
    result = subprocess.run(
        [str(rustc), "--edition=2024", "--sysroot", str(sysroot), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _run_rust(root: Path) -> str:
    """Generate the tables, build the copied crate and a main, run RUST_PROGRAM."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), *sys.path]))
    generated = subprocess.run(
        [sys.executable, "-c", GENERATE, str(root), RUST_PROGRAM],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr
    out = root / "out"
    out.mkdir()
    _rustc(
        root,
        "--crate-type=lib",
        "--crate-name=ipu_emu_core",
        "-o",
        out / "libipu_emu_core.rlib",
        root / "rust/src/lib.rs",
    )
    (root / "main.rs").write_text(RUST_MAIN, encoding="utf-8")
    _rustc(
        root,
        "--extern",
        f"ipu_emu_core={out / 'libipu_emu_core.rlib'}",
        "-o",
        out / "main",
        root / "main.rs",
    )
    result = subprocess.run(
        [str(out / "main"), str(root / "program.bin")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def rust_root(tmp_path: Path) -> Path:
    for package in (ipu_isa, ipu_as):
        source = Path(package.__file__).parent
        shutil.copytree(
            source, tmp_path / source.name, ignore=shutil.ignore_patterns("__pycache__")
        )
    shutil.copytree(IPU_GEN, tmp_path / "ipu_gen", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(RUST_CORE, tmp_path / "rust/src")
    _insert_entry(tmp_path)
    return tmp_path


def test_rust_one_entry_and_one_handler_add_a_working_instruction(rust_root: Path):
    path = rust_root / RUST_HANDLERS
    path.write_text(path.read_text(encoding="utf-8") + RUST_HANDLER_SOURCE, encoding="utf-8")
    _apply_manual_edits(rust_root)
    assert _run_rust(rust_root).splitlines() == [
        "0 retired: TESTNEG dest=1 src=0",
        "1 halt: HALT ",
    ]


def test_rust_without_the_handler_the_instruction_is_not_ported(rust_root: Path):
    _apply_manual_edits(rust_root)
    assert _run_rust(rust_root).strip() == "not ported: lr TESTNEG at 0"
