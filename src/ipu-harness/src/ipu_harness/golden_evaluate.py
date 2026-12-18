"""The golden action (``kernels/defs.bzl``): run a kernel's reference on its request.

    golden_evaluate.py REQUEST OUT

Reads a request (:func:`ipu_harness.goldens.write_request`), runs the
reference it names on every entry, and writes the golden archive that
:class:`ipu_harness.goldens.GoldenArchive` reads. It imports PyTorch only when
an entry needs the reference, and nothing of the harness but
:mod:`ipu_harness._reference_call` and :mod:`ipu_harness._golden_files`, so
Bazel reruns it only when the request, the kernel's Python, the shared
references or PyTorch change.

A reference that does not load, or raises for an entry, is recorded, not
raised: the test of a run that needs it fails with the error, as it would
have running the reference itself.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy.typing as npt

from ipu_harness._golden_files import ARCHIVE, REQUEST, VERSION, read_zip, write_zip
from ipu_harness._reference_call import evaluate, load_function

__all__ = ["main", "write_archive"]


def _error(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def write_archive(request: Path, path: Path) -> None:
    """Run the reference on every entry of ``request`` and write the archive to ``path``.

    Raises:
        ValueError: ``request`` is no request of this layout version.
        OSError: A file cannot be read or written.
    """
    meta, arrays = read_zip(request, REQUEST)
    calls: list[dict[str, Any]] = meta["requests"]
    entries: dict[str, dict[str, Any]] = {}
    outputs: dict[str, npt.NDArray[Any]] = {}
    fn, load_error = None, None
    if calls:
        try:
            fn = load_function(Path(meta["directory"]), meta["reference"], meta["op"])
        except Exception as error:  # noqa: BLE001 -- recorded for the tests to report
            load_error = _error(error)
    for call in calls:
        key = str(call["key"])
        entry: dict[str, Any] = {"runs": call["runs"], "error": load_error}
        if fn is not None:
            inputs = {n.partition("/")[2]: a for n, a in arrays.items() if n.startswith(key + "/")}
            try:
                made = evaluate(fn, inputs, call["params"])
            except Exception as error:  # noqa: BLE001 -- recorded for the tests to report
                entry["error"] = _error(error)
            else:
                outputs.update({f"{key}/{name}": a for name, a in made.items()})
        entries[key] = entry
    archive = {
        "version": VERSION,
        "kernel": meta["kernel"],
        "tier": meta["tier"],
        "run": meta["run"],
        "has_reference": meta["reference"] is not None or meta["op"] is not None,
        "entries": entries,
        "skipped": meta["skipped"],
    }
    write_zip(path, ARCHIVE, archive, outputs)


def main(argv: Sequence[str] | None = None) -> int:
    """``REQUEST OUT``. Returns the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: golden_evaluate.py REQUEST OUT", file=sys.stderr)
        return 2
    write_archive(Path(args[0]), Path(args[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
