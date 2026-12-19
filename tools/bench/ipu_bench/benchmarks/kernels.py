"""``kernel/<k>/*``: emulator speed and peak memory on two fixed kernel cases.

``identity`` (small) and ``matmul_720x240_x128`` (large: the largest standard
matmul case; E04-02's ``emulator`` module uses a smaller one), each with its
``default`` case, run through the harness runner and checked exactly as
``bazel test //kernels/...`` runs them. On the Python backend's faithful model
(``kernel/<k>/cycles_per_s``, ``kernel/<k>/peak_rss_mb``) and on the Rust
backend (``kernel/<k>/rust_faithful/*``, #353).
"""

from __future__ import annotations

from ipu_bench.backends import PYTHON_FAITHFUL, RUST_FAITHFUL
from ipu_bench.isolated import call, peak_rss_mb
from ipu_bench.result import Budget, Result

SMALL = "identity"
LARGE = "matmul_720x240_x128"


def measure(kernel: str, mode: str = PYTHON_FAITHFUL.name) -> dict:
    """In a fresh interpreter: assemble, then time the run of the default case."""
    from ipu_bench.backends import activate, by_name
    from ipu_bench.kernel_runs import run_timed

    activate(by_name(mode))
    m = run_timed(kernel, "default")
    return {**m, "peak_rss_mb": peak_rss_mb()}


def run(budget: Budget) -> list[Result]:
    results = []
    for kernel in (SMALL,) if budget is Budget.TINY else (SMALL, LARGE):
        # The Python lines keep the names they had before the Rust backend.
        for mode, prefix in ((PYTHON_FAITHFUL, kernel), (RUST_FAITHFUL, f"{kernel}/rust_faithful")):
            m = call("ipu_bench.benchmarks.kernels:measure", kernel=kernel, mode=mode.name)
            extra = f"default case; cycles={m['cycles']} run={m['seconds']:.3f} s"
            results += [
                Result(
                    f"kernel/{prefix}/cycles_per_s",
                    "cycles/s",
                    m["cycles"] / m["seconds"],
                    extra=extra,
                    bigger_is_better=True,
                ),
                Result(f"kernel/{prefix}/peak_rss_mb", "MB", m["peak_rss_mb"], extra=extra),
            ]
    return results
