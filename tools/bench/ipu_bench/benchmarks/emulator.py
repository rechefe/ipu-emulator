"""``emulator/*``: the Q71 emulator targets (E04-02).

* ``IpuState()`` construction: time per construction, ``tracemalloc`` peak and
  the ``ru_maxrss`` growth of the first construction (targets: < 5 ms, < 5 MB).
* Cycles per second of a fixed matmul kernel run to ``HALT``, best of 5 (one
  run with ``--quick``; target: >= 50k cycles/s): ``MATMUL`` in FP32, the
  mode it is written for, ``E4`` (the ``default`` case of ``fully_connected``
  in NX8 e4, the hardware mode; no matmul kernel is written for NX8) and
  ``DYNAMIC`` (the same case in dynamic NX8, whose stores also choose each
  row's exponent width; ADR 0007). Each is a kernel-tree case, run through
  the harness runner and checked. All run on the faithful path of both
  backends (Python: ``emulator/faithful/*``, Rust: ``emulator/rust_faithful/*``)
  and, in a build with ``--define=ipu_proto=1``, also in Python prototyping
  mode (``emulator/prototyping/*``); ``--tiny`` runs E4 only.

``bazel run //src/ipu-emu:bench_emulator`` runs only this module.
"""

from __future__ import annotations

from ipu_bench.backends import available
from ipu_bench.isolated import call, peak_rss_mb
from ipu_bench.result import Budget, Result

# The largest matmul whose default case runs in about 10 s on the faithful path
# (77185 cycles). matmul_720x240_x128 (the default in IMPLEMENTATION-DECISIONS.md,
# still kernels.LARGE) takes about 22 s, which breaks the 30 s bound on --quick.
#: (kernel, case, format, the result's name): the format None is the case's first.
MATMUL = ("matmul_384x192_x128", "default", None, "matmul_384x192_x128.default")
# NX8 variants (ADR 0007): e4, and dynamic.
E4 = ("fully_connected", "default", "e4", "fully_connected.e4")
DYNAMIC = ("fully_connected", "default", "dynamic", "fully_connected.dynamic")
CONSTRUCT_NUMBER = 20
#: Each mode's part of a result name: the Python ones keep the names they had
#: before the Rust backend (a renamed result starts a new history).
_AREA = {
    "python_faithful": "faithful",
    "python_prototyping": "prototyping",
    "rust_faithful": "rust_faithful",
}


def construct() -> dict:
    """In a fresh interpreter: memory of the first ``IpuState()``, then its time."""
    import timeit
    import tracemalloc

    from ipu_emu.ipu_state import IpuState

    rss_before = peak_rss_mb()
    tracemalloc.start()
    state = IpuState()
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_delta = peak_rss_mb() - rss_before
    del state
    seconds = timeit.timeit(IpuState, number=CONSTRUCT_NUMBER) / CONSTRUCT_NUMBER
    return {"seconds": seconds, "traced_mb": traced_peak / (1024 * 1024), "rss_mb": rss_delta}


def cycles(kernel: str, case_name: str, fmt: str | None, repeats: int, mode: str) -> dict:
    """In a fresh interpreter: assemble once, run the case ``repeats`` times.

    ``mode`` is a :data:`ipu_bench.backends.MODES` name.

    Only the emulated run is timed; each run is checked as the tests check it.
    """
    from ipu_bench.backends import activate, by_name
    from ipu_bench.kernel_runs import run_timed

    activate(by_name(mode))
    return run_timed(kernel, case_name, fmt, repeats=repeats)


def run(budget: Budget) -> list[Result]:
    c = call("ipu_bench.benchmarks.emulator:construct")
    first = "the first IpuState() in a fresh interpreter"
    results = [
        Result(
            "emulator/ipu_state_construct_ms",
            "ms",
            c["seconds"] * 1000,
            extra=f"IpuState(), mean of {CONSTRUCT_NUMBER}",
        ),
        Result("emulator/ipu_state_tracemalloc_peak_mb", "MB", c["traced_mb"], extra=first),
        # ru_maxrss is a high-water mark: a construction below the existing peak reads 0.
        Result("emulator/ipu_state_rss_delta_mb", "MB", c["rss_mb"], extra=first),
    ]
    # The smoke test runs the E4 case once per mode, nothing larger.
    repeats = 5 if budget is Budget.FULL else 1
    kernels = (E4,) if budget is Budget.TINY else (MATMUL, E4, DYNAMIC)
    for mode in available():
        for kernel, case_name, fmt, label in kernels:
            m = call(
                "ipu_bench.benchmarks.emulator:cycles",
                kernel=kernel,
                case_name=case_name,
                fmt=fmt,
                repeats=repeats,
                mode=mode.name,
            )
            results.append(
                Result(
                    f"emulator/{_AREA[mode.name]}/{label}/cycles_per_s",
                    "cycles/s",
                    m["cycles"] / m["seconds"],
                    extra=f"cycles={m['cycles']} best of {repeats}: {m['seconds']:.3f} s",
                    bigger_is_better=True,
                )
            )
    return results
