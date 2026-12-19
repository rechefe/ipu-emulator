"""Time every kernel's default case in every mode (#353): the backend report's numbers.

:func:`measure_run` runs one kernel's default case in one format in each
:mod:`ipu_bench.backends` mode, in one process: the modes take
turns, a round at a time, so a drift in the machine's speed reaches every mode
alike. A mode runs a case ``repeats`` times, or fewer once its runs add up to
``budget_s`` seconds (at least one run): a Python run of the longest kernels
takes minutes. Only ``model.run`` is timed, and every run is checked against
the kernel's golden as the tests check it.
"""

from __future__ import annotations

import statistics
import warnings
from dataclasses import asdict, dataclass

from ipu_bench.backends import activate, by_name


@dataclass(frozen=True)
class Timing:
    """One case in one format in one mode.

    Attributes:
        kernel: The kernel's name.
        format: The format's name (``fp32``, ``e4``).
        mode: The :data:`ipu_bench.backends.MODES` name.
        cycles: The run's cycles.
        samples: Each run's emulated wall time, in seconds, in order.
    """

    kernel: str
    format: str
    mode: str
    cycles: int
    samples: tuple[float, ...]

    @property
    def median_s(self) -> float:
        return statistics.median(self.samples)

    @property
    def cycles_per_s(self) -> float:
        return self.cycles / self.median_s

    def to_json(self) -> dict:
        return {**asdict(self), "samples": list(self.samples)}

    @classmethod
    def from_json(cls, entry: dict) -> Timing:
        return cls(**{**entry, "samples": tuple(entry["samples"])})


def default_runs(only: list[str] | None = None) -> list[tuple[str, str]]:
    """Every kernel's default case in each format, as ``(kernel, format)``, by name.

    The enumeration the kernels' backend parity test compares
    (:func:`ipu_harness.cases.default_runs`).

    Raises:
        ValueError: A name in ``only`` is no kernel, or a kernel did not load.
    """
    from ipu_harness.cases import default_runs as runs_of
    from ipu_harness.registry import default_registry

    registry = default_registry()
    if registry.invalid:
        raise ValueError(f"kernels that do not load: {sorted(map(str, registry.invalid))}")
    kernels = registry.every_kernel()
    if only:
        unknown = sorted(set(only) - {m.name for m in kernels})
        if unknown:
            raise ValueError(f"unknown kernel(s) {unknown}")
        kernels = tuple(m for m in kernels if m.name in only)
    return [(m.name, fmt.value) for m, _, fmt in runs_of(kernels)]


def measure_run(
    kernel: str, fmt: str, modes: list[str], repeats: int, budget_s: float
) -> list[dict]:
    """Time ``kernel``'s default case in ``fmt`` in each of ``modes``.

    Args:
        kernel: The kernel, by name.
        fmt: One of the formats its default case runs in, by name.
        modes: :data:`ipu_bench.backends.MODES` names.
        repeats: The most runs a mode makes.
        budget_s: A mode stops repeating once its runs add up to this.

    Returns:
        A :class:`Timing` per mode, as JSON, in ``modes``' order.

    Raises:
        RuntimeError: A run did not pass, or the modes disagree on its cycles.
    """
    from ipu_bench.kernel_runs import timed_run
    from ipu_harness.assembly import AssemblyCache
    from ipu_harness.cases import default_case
    from ipu_harness.registry import default_registry
    from ipu_harness.variants import variant

    manifest = default_registry().kernel(kernel)
    case = default_case(manifest)
    cache = AssemblyCache()
    samples: dict[str, list[float]] = {mode: [] for mode in modes}
    cycles: dict[str, int] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*-only .* slot")
        for _ in range(max(1, repeats)):
            pending = [m for m in modes if not samples[m] or sum(samples[m]) < budget_s]
            if not pending:
                break
            for mode in pending:
                activate(by_name(mode))
                cycles[mode], seconds = timed_run(manifest, case, variant(fmt), cache)
                samples[mode].append(seconds)
    if len(set(cycles.values())) > 1:
        raise RuntimeError(f"{kernel}/{fmt}: the modes disagree on cycles: {cycles}")
    return [Timing(kernel, fmt, m, cycles[m], tuple(samples[m])).to_json() for m in modes]
