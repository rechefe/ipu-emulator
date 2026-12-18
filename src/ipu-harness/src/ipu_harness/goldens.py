"""Golden archives: a kernel's reference outputs, computed by Bazel actions (#341).

    goldens.py KERNEL TIER RUN_LABEL OUT   # the request: torch-free
    golden_evaluate.py REQUEST OUT         # the archive: PyTorch

``ipu_kernel()`` (``kernels/defs.bzl``) runs both, once per kernel target and
tier. The *request* (:func:`write_request`) holds every case of the tier in
every format it runs in: the inputs as XMEM holds them (packed and unpacked,
as the runner gives them to the reference) and the parameters, one entry per
distinct pair, keyed by :func:`golden_key`. The *archive*
(:mod:`ipu_harness.golden_evaluate`) holds the reference's outputs for each
entry. Bazel caches an action by its inputs' contents, and both files are
written byte for byte the same from the same content, so an edit that leaves
the request alone (the program, the ABI, a comment) reruns the cheap request
action and not PyTorch.

A kernel test reads the archive (:class:`GoldenArchive`) through
``RunOptions.goldens`` instead of running the reference: it looks up the key
of its own inputs and parameters, so a run the archive does not hold (an
``--input`` file, a case of another tier, a step of a chain) gets an error
that names the target that runs the reference in-process, never another
run's golden.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ipu_emu.reference import ConfigurationError
from ipu_harness._codec import Array
from ipu_harness._golden_files import ARCHIVE, REQUEST, VERSION, golden_key, read_zip, write_zip
from ipu_harness.cases import Case, expand, inputs_for
from ipu_harness.family import load_kernel
from ipu_harness.manifest import KernelManifest
from ipu_harness.packing import held
from ipu_harness.params import Value, plan_case
from ipu_harness.variants import Variant

__all__ = [
    "GoldenArchive",
    "GoldenMiss",
    "ReferenceFailed",
    "Request",
    "golden_key",
    "requests_for",
    "write_request",
]


class GoldenMiss(ConfigurationError):
    """The archive holds no golden for a run's inputs and parameters."""


class ReferenceFailed(RuntimeError):
    """The reference raised (or did not load) when the archive was built."""


@dataclass(frozen=True)
class Request:
    """One distinct reference call of a kernel's tier.

    Attributes:
        key: :func:`golden_key` of ``inputs`` and ``params``.
        runs: The ``(case, format)`` runs that make this call.
        inputs: Each input as XMEM holds it.
        params: The parameters.
    """

    key: str
    runs: tuple[tuple[str, str], ...]
    inputs: Mapping[str, Array]
    params: Mapping[str, Value]


def _needs_reference(case: Case, manifest: KernelManifest) -> bool:
    outputs = [t.name for t in manifest.tensors.values() if t.role == "output"]
    return any(name not in case.expected for name in outputs)


def _call(manifest: KernelManifest, case: Case, fmt: Variant) -> Request:
    """The reference call of one run, as :func:`ipu_harness.runner.run_kernel` makes it."""
    plan = plan_case(manifest, case.values, fmt, case=case.decl)
    given = inputs_for(case, plan).tensors
    tensors = plan.manifest.tensors
    inputs = {name: held(tensors[name], a, plan) for name, a in given.items()}
    key = golden_key(inputs, plan.params)
    return Request(key, ((case.name, fmt.value),), MappingProxyType(inputs), plan.params)


def requests_for(manifest: KernelManifest, tier: str) -> tuple[tuple[Request, ...], list[str]]:
    """Every distinct reference call of ``tier``'s cases.

    A run whose outputs all have expected files calls no reference. A run that
    cannot be planned is left out, named with its error's type only: its test
    fails on the same error and reports it. The message is not kept, as it may
    hold a path of the action's sandbox, and the request's bytes must be the
    same from the same content (Bazel's cache key of the golden action).

    Args:
        manifest: The kernel.
        tier: ``default`` or ``nightly``.

    Returns:
        The calls, in case and format order, and the runs left out
        (``<case>/<format>: <error type>``).
    """
    if manifest.golden.reference is None and manifest.golden.op is None:
        return (), []
    calls: dict[str, Request] = {}
    skipped: list[str] = []
    for case in expand(manifest):
        if case.tier != tier or not _needs_reference(case, manifest):
            continue
        for fmt in case.formats:
            try:
                call = _call(manifest, case, fmt)
            except Exception as error:  # noqa: BLE001 -- the test reports it; keep it here
                skipped.append(f"{case.name}/{fmt.value}: {type(error).__name__}")
                continue
            seen = calls.get(call.key)
            calls[call.key] = (
                call
                if seen is None
                else Request(seen.key, seen.runs + call.runs, seen.inputs, seen.params)
            )
    return tuple(calls.values()), skipped


def write_request(path: Path, manifest: KernelManifest, tier: str, run: str) -> None:
    """Write the request of ``manifest``'s ``tier`` (:func:`requests_for`) to ``path``.

    Args:
        path: The file to write (a zip of JSON and ``.npy`` members).
        manifest: The kernel.
        tier: ``default`` or ``nightly``.
        run: The Bazel target that runs the reference in-process, for the
            message of a run the archive does not hold.
    """
    calls, skipped = requests_for(manifest, tier)
    golden = manifest.golden
    meta = {
        "version": VERSION,
        "kernel": manifest.name,
        "tier": tier,
        "run": run,
        "directory": os.path.relpath(manifest.directory),
        "reference": golden.reference,
        "op": golden.op,
        "requests": [
            {"key": c.key, "runs": [list(r) for r in c.runs], "params": dict(c.params)}
            for c in calls
        ],
        "skipped": skipped,
    }
    arrays = {f"{c.key}/{name}": a for c in calls for name, a in c.inputs.items()}
    write_zip(path, REQUEST, meta, arrays)


class GoldenArchive:
    """A kernel tier's goldens, read from the file ``golden_evaluate`` wrote.

    Pass it as ``RunOptions.goldens``: the runner then takes each run's
    reference outputs from it, and never imports PyTorch.
    """

    def __init__(self, path: Path) -> None:
        """Read ``path``.

        Raises:
            ConfigurationError: It is no golden archive of this version.
            OSError: It cannot be read.
        """
        try:
            meta, arrays = read_zip(path, ARCHIVE)
        except ValueError as error:
            raise ConfigurationError(str(error)) from None
        self.path = path
        self.kernel = str(meta["kernel"])
        self.tier = str(meta["tier"])
        self.run = str(meta["run"])
        self.has_reference = bool(meta["has_reference"])
        self._entries: dict[str, dict[str, Any]] = meta["entries"]
        self._outputs: dict[str, dict[str, Array]] = {}
        for name, a in arrays.items():
            key, _, output = name.partition("/")
            self._outputs.setdefault(key, {})[output] = a

    def __len__(self) -> int:
        return len(self._entries)

    def reference_outputs(
        self, case: str, fmt: Variant, inputs: Mapping[str, Array], params: Mapping[str, Value]
    ) -> dict[str, Array] | None:
        """The reference's outputs for one run, as ``reference.evaluate`` gives them.

        Args:
            case: The case's name (for messages).
            fmt: The format (for messages).
            inputs: Each input as XMEM holds it.
            params: The case's parameters.

        Returns:
            Each output by name (fresh copies), or None when the kernel has no
            reference.

        Raises:
            GoldenMiss: The archive holds no golden for these inputs and
                parameters.
            ReferenceFailed: The reference raised for them, or did not load,
                when the archive was built.
        """
        if not self.has_reference:
            return None
        key = golden_key(inputs, params)
        entry = self._entries.get(key)
        if entry is None:
            raise GoldenMiss(
                f"{self.kernel}/{case}/{fmt.value}: the golden archive holds the {self.tier} "
                f"tier's cases as kernel.toml declares them, not these inputs and parameters; "
                f"run the reference in-process: bazel run {self.run} -- <the same options>"
            )
        if entry["error"] is not None:
            raise ReferenceFailed(
                f"{self.kernel}/{case}/{fmt.value}: the reference failed when the golden "
                f"archive was built: {entry['error']}"
            )
        return {name: a.copy() for name, a in self._outputs.get(key, {}).items()}


def main(argv: Sequence[str] | None = None) -> int:
    """``KERNEL TIER RUN OUT``: write the request. Returns the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 4:
        print("usage: goldens.py KERNEL TIER RUN_LABEL OUT", file=sys.stderr)
        return 2
    kernel, tier, run, out = args
    write_request(Path(out), load_kernel(kernel), tier, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
