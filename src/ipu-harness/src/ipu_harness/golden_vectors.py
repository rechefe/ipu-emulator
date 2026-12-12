"""Golden vectors: a kernel's cases as files a bench can read without this repo.

    golden_vectors.py [--format e4] [--case KERNEL/CASE ...] OUT.tar KERNEL...

KERNEL is a ``kernel.toml``, a kernel folder, or ``<registry.toml>::<name>``
(:func:`ipu_harness.family.split_ref`). For each case of each kernel that runs
in the format (NX8 by default: ``e4``), the tar holds a folder
``<kernel>/<case>/`` with a ``manifest.json`` and raw ``.bin`` files:

* ``program*.bin``: the assembled program (one per stage), as ``ipu-as`` writes
  a ``.bin``;
* ``input_<name>.bin``: each input's XMEM rows, ``rows x 128`` bytes, with
  ``input_<name>.meta.bin``, one little-endian 16-bit metadata word per row;
* ``expected_<name>.bin`` and ``expected_<name>.meta.bin``: each output's rows
  after the run, which the case's golden holds the emulator to.

The manifest (``schema`` :data:`SCHEMA`) lists the files, where each region
sits in XMEM, the table set (table ID to first row and rows, with each table's
``jump_back``, ``repetitions`` and role) and the registers the program starts
with, and the case's parameters. The format is documented in ``docs/content/kernels/golden-vectors.md``.
Nothing here needs torch: only the harness that made the vectors does.

A case's vectors are written only when the case passes: a vector is a golden.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ipu_emu.errors import ConfigurationError
from ipu_harness._codec import Array
from ipu_harness.abi import register_writes
from ipu_harness.assembly import assemble
from ipu_harness.cases import Case, expand, inputs_for
from ipu_harness.family import load_kernel
from ipu_harness.manifest import KernelManifest
from ipu_harness.packing import pack
from ipu_harness.params import CasePlan
from ipu_harness.runner import RunOptions, RunResult, run_kernel
from ipu_harness.stages import stage_programs
from ipu_harness.table_ids import TableSet
from ipu_harness.variants import Variant, as_variant
from ipu_isa.errors import IpuError

__all__ = ["SCHEMA", "export_case", "export_kernel", "main"]

#: The manifest's ``schema``: bumped when a key changes meaning or goes.
SCHEMA = "ipu-golden-vector/1"


def _metadata_bytes(words: Sequence[int]) -> bytes:
    return b"".join(word.to_bytes(2, "little") for word in words)


def _write(folder: Path, name: str, data: bytes) -> str:
    (folder / name).write_bytes(data)
    return name


def _programs(plan: CasePlan, folder: Path) -> list[dict[str, Any]]:
    """The case's programs, written: the kernel's own, or each stage's."""
    manifest = plan.manifest
    if manifest.stages is None:
        return [
            {
                "stage": None,
                "source": manifest.asm.name,
                "file": _write(folder, "program.bin", assemble(plan).to_bin()),
            }
        ]
    return [
        {
            "stage": index + 1,
            "source": Path(program).name,
            "file": _write(folder, f"program_stage{index + 1}.bin", assembled.to_bin()),
        }
        for index, (program, assembled) in enumerate(stage_programs(plan))
    ]


def _regions(
    plan: CasePlan, result: RunResult, inputs: Mapping[str, Array], folder: Path
) -> list[dict[str, Any]]:
    """Every input and output region: its rows in XMEM and the files holding them."""
    assert result.placement is not None  # a run that halted placed its tensors
    out: list[dict[str, Any]] = []
    for name, tensor in plan.manifest.tensors.items():
        region = result.placement.regions.get(name)
        if region is None or tensor.role == "scratch":
            continue
        entry: dict[str, Any] = {
            "name": name,
            "role": tensor.role,
            "first_row": region.base_row,
            "rows": region.rows,
        }
        if tensor.role == "input":
            packed = pack(tensor, inputs[name], plan)
            prefix = f"input_{name}"
            data, metadata = packed.data, packed.metadata
        else:
            prefix = f"expected_{name}"
            data, metadata = result.raw_outputs[name], result.raw_metadata.get(name)
        entry["data"] = _write(folder, f"{prefix}.bin", data)
        entry["metadata"] = (
            None
            if metadata is None
            else _write(folder, f"{prefix}.meta.bin", _metadata_bytes(metadata))
        )
        out.append(entry)
    return out


def _tables(plan: CasePlan, result: RunResult) -> list[dict[str, Any]]:
    assert result.tables is not None  # run with RunOptions(tables=True)
    roles = {name: tensor.role for name, tensor in plan.manifest.tensors.items()}
    return [
        {
            "name": table.name,
            "stage": int(table.stage.removeprefix("stage")) if table.stage else None,
            "role": roles[table.name],
            "table_id": table.table_id,
            "cr": table.cr,
            "first_row": table.base_row,
            "rows": table.rows,
            "overhead_rows": table.overhead_rows,
            "repetitions": table.repetitions,
            "jump_back": table.jump_back,
            "whole_run": table.whole_run,
        }
        for table in result.tables.tables
    ]


def _table_set(tables: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Table ID to the XMEM rows it names: its rows and its overhead rows.

    One set for the whole case: a staged kernel lists a table once for each
    stage that uses it, and the set holds it once, with the most rows any stage
    gives it (a table keeps its ID and first row across the stages).
    """
    merged: dict[str, dict[str, int]] = {}
    for table in tables:
        if table["table_id"] is None:
            continue
        rows = table["rows"] + table["overhead_rows"]
        entry = merged.setdefault(
            str(table["table_id"]), {"first_row": table["first_row"], "rows": rows}
        )
        assert entry["first_row"] == table["first_row"], table["name"]  # one ID, one first row
        entry["rows"] = max(entry["rows"], rows)
    return merged


def export_case(manifest: KernelManifest, case: Case, fmt: Variant, folder: Path) -> Path:
    """Run ``case`` in ``fmt`` and write its vectors to ``folder``.

    Args:
        manifest: The kernel.
        case: One of its cases.
        fmt: The element format.
        folder: Where to write; created.

    Returns:
        The manifest file written.

    Raises:
        ConfigurationError: The case does not pass, so it is no golden.
    """
    result = run_kernel(manifest, case, fmt, RunOptions(tables=True))
    if not result.passed:
        raise ConfigurationError(f"{result.describe()}: a case that fails has no golden vectors")
    assert result.plan is not None  # a run that halted kept its plan
    plan = result.plan
    inputs = inputs_for(case, plan).tensors
    folder.mkdir(parents=True, exist_ok=True)
    tables = _tables(plan, result)
    assert result.placement is not None
    ids = TableSet(MappingProxyType(dict(result.table_ids)), MappingProxyType({}))
    registers = register_writes(plan, result.placement, tables=ids)
    document = {
        "schema": SCHEMA,
        "kernel": manifest.name,
        "case": case.name,
        "format": fmt.value,
        "row_bytes": fmt.row_bytes,
        "params": dict(plan.params),
        "programs": _programs(plan, folder),
        "registers": [
            {"register": w.register, "value": w.value, "source": w.source} for w in registers
        ],
        "table_set": _table_set(tables),
        "tables": tables,
        "regions": _regions(plan, result, inputs, folder),
        "compare": {c.output: c.tier.name for c in result.comparisons},
    }
    path = folder / "manifest.json"
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def export_kernel(
    ref: str, fmt: Variant, out_dir: Path, only: Collection[str] | None = None
) -> list[Path]:
    """Every case of kernel ``ref`` that runs in ``fmt``, written under ``out_dir``.

    Args:
        ref: A kernel reference (:func:`ipu_harness.family.split_ref`).
        fmt: The element format.
        out_dir: The root; each case goes to ``<kernel>/<case>``.
        only: ``<kernel>/<case>`` names; when given, only these cases are
            written (a small bench set, or a test's).

    Returns:
        The manifests written.

    Raises:
        ConfigurationError: A case does not plan or does not pass.
    """
    manifest = load_kernel(ref)
    return [
        export_case(manifest, case, fmt, out_dir / manifest.name / _folder_name(case.name))
        for case in expand(manifest)
        if fmt in case.formats
        and case.tier == "default"
        and (only is None or f"{manifest.name}/{case.name}" in only)
    ]


def _folder_name(case: str) -> str:
    """A case name as a folder: ``sweep[rows=7]`` becomes ``sweep-rows=7``."""
    return case.replace("[", "-").replace("]", "")


def _pack_tar(root: Path, output: Path) -> None:
    """``root``'s files as a tar, in name order with no owner or time."""
    with tarfile.open(output, "w") as tar:
        for path in sorted(root.rglob("*")):
            info = tar.gettarinfo(str(path), arcname=str(path.relative_to(root)))
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            if path.is_file():
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                tar.addfile(info)


def main(argv: Sequence[str] | None = None) -> int:
    """The command line. Returns the exit code."""
    parser = argparse.ArgumentParser(prog="golden_vectors.py", description=__doc__.splitlines()[0])
    parser.add_argument("--format", default="e4", help="the element format (default: e4, NX8)")
    parser.add_argument(
        "--case",
        action="append",
        metavar="KERNEL/CASE",
        help="write only this case (repeatable); default: every default-tier case",
    )
    parser.add_argument("output", type=Path, help="the .tar file to write")
    parser.add_argument("kernels", nargs="+", help="kernel.toml, a folder, or REGISTRY.toml::NAME")
    args = parser.parse_args(argv)
    try:
        fmt = as_variant(args.format)
        with tempfile.TemporaryDirectory() as work:
            for ref in args.kernels:
                export_kernel(ref, fmt, Path(work), args.case)
            _pack_tar(Path(work), args.output)
    except (IpuError, ConfigurationError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
