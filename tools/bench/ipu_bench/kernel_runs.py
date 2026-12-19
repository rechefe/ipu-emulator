"""Kernel-tree cases and programs for the benchmark modules (E07-25).

Each benchmark runs a kernel of ``kernels/`` through the harness runner, as
``bazel test //kernels/...`` runs it, and checks the outputs; only the
emulated run (``model.run``) is timed.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only: the imports stay lazy, for fresh interpreters
    from ipu_harness.assembly import AssemblyCache
    from ipu_harness.cases import Case
    from ipu_harness.manifest import KernelManifest
    from ipu_harness.variants import Variant


def run_timed(kernel: str, case_name: str, fmt: str | None = None, repeats: int = 1) -> dict:
    """Run one case ``repeats`` times; the fastest emulated run and its cycles.

    Args:
        kernel: A kernel or registry entry of the kernel tree, by name.
        case_name: One of its cases.
        fmt: The variant's name (``"e4"``, ``"fp32"``; ADR 0007); ``None``: the
            case's first.
        repeats: How many runs; the program is assembled once.

    Returns:
        ``{"cycles", "seconds", "samples"}``: the run's cycles, its best time
        and every run's time, in order.

    Raises:
        RuntimeError: A run did not pass (a fault, or an output off its golden).
    """
    from ipu_harness.assembly import AssemblyCache
    from ipu_harness.cases import expand
    from ipu_harness.registry import default_registry
    from ipu_harness.variants import variant

    manifest = default_registry().kernel(kernel)
    case = next(c for c in expand(manifest) if c.name == case_name)
    element = case.formats[0] if fmt is None else variant(fmt)
    cache = AssemblyCache()
    samples = []
    cycles = 0
    for _ in range(max(1, repeats)):
        cycles, seconds = timed_run(manifest, case, element, cache)
        samples.append(seconds)
    return {"cycles": cycles, "seconds": min(samples), "samples": samples}


def timed_run(
    manifest: KernelManifest, case: Case, fmt: Variant, cache: AssemblyCache
) -> tuple[int, float]:
    """Run ``case`` in ``fmt`` once, checked; its cycles and the emulated time.

    Only ``model.run`` is timed (a multi-stage kernel's stages, summed), on a
    model of the backend and mode the environment selects
    (:func:`ipu_bench.backends.activate`).

    Raises:
        RuntimeError: The run did not pass (a fault, or an output off its golden).
    """
    from ipu_emu.reference import ReferenceModel
    from ipu_harness.runner import RunOptions, run_kernel

    seconds: list[float] = []

    class TimedModel(ReferenceModel):
        def run(self, max_cycles=None, *, trace=None):
            start = time.perf_counter()
            try:
                return super().run(max_cycles, trace=trace)
            finally:
                seconds.append(time.perf_counter() - start)

    result = run_kernel(manifest, case, fmt, RunOptions(model_factory=TimedModel), cache=cache)
    if not result.passed:
        raise RuntimeError(result.describe())
    if not seconds:
        raise RuntimeError(f"{manifest.name}/{case.name}/{fmt.value}: the model never ran")
    return result.cycles, sum(seconds)


def has_case(kernel: str, case_name: str, fmt: str | None = None) -> bool:
    """Whether the kernel tree has this kernel, case and variant."""
    from ipu_harness.cases import expand
    from ipu_harness.registry import default_registry

    manifest = default_registry().kernel(kernel)
    return any(
        c.name == case_name and (fmt is None or fmt in {str(f) for f in c.formats})
        for c in expand(manifest)
    )


def default_programs(limit: int | None = None) -> list[tuple[str, str, int]]:
    """Each kernel's default program, rendered: ``(name, text, words)``.

    The program ``:assemble_<name>`` writes (its first format), for every
    kernel and template of the tree, sorted by name. ``limit`` renders only
    the first ``limit`` (rendering assembles, so the tiny budget's cost does
    not grow with the tree).
    """
    import warnings

    from ipu_harness.kernel_bin import default_programs as programs_of
    from ipu_harness.registry import Registry, kernel_tree

    registry = Registry.load(kernel_tree())
    manifests = registry.every_kernel()
    found = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*-only .* slot")
        for manifest in manifests[:limit]:
            program = next(iter(programs_of(manifest).values()))
            found.append((manifest.name, program.rendered, len(program.words)))
    return found
