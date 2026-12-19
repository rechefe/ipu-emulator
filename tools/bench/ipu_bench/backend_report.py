"""Write the backend report: Rust against Python on every kernel's default case (#353).

    bazel run //tools/bench:backend_report                # writes tools/bench/backend_report.md
    bazel run //tools/bench:backend_report -- --only identity --out /tmp/r.md

Times every kernel's default case, in each format it runs in, on Python
faithful, Python prototyping and Rust faithful (:mod:`ipu_bench.backend_runs`),
and writes a Markdown report: the machine and the tools, the speedups, the
``//tools/bench`` cases and a row per run. ``:backend_report`` builds this
binary with ``-c opt`` and ``--define=ipu_proto=1`` whatever the command line
says (``defs.bzl``), so one process can run all three modes. Wall times vary
from run to run; the report's structure does not. No test regenerates or
checks the committed report.
"""

from __future__ import annotations

import argparse
import datetime
import math
import multiprocessing
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path

from ipu_bench.backend_runs import Timing, default_runs, measure_run
from ipu_bench.backends import (
    MODES,
    PYTHON_FAITHFUL,
    PYTHON_PROTOTYPING,
    RUST_FAITHFUL,
    Mode,
    available,
)
from ipu_bench.benchmarks import emulator, kernels

#: Where the report goes under ``bazel run``, in the workspace.
REPORT = Path("tools/bench/backend_report.md")
#: The most runs a mode makes of a case, and the seconds after which it stops early.
REPEATS = 3
BUDGET_S = 2.0
#: The ``//tools/bench`` cases (``kernels`` and ``emulator`` modules): kernel and
#: format (``None``: the default case's first).
BENCH_CASES: tuple[tuple[str, str | None], ...] = (
    (kernels.SMALL, None),
    (kernels.LARGE, None),
    *((kernel, fmt) for kernel, _, fmt, _ in (emulator.MATMUL, emulator.E4, emulator.DYNAMIC)),
)
#: (faster, slower, column): each speedup the report shows, ``slower``'s time
#: over ``faster``'s.
SPEEDUPS = (
    (RUST_FAITHFUL, PYTHON_FAITHFUL, "Rust over Py faithful"),
    (RUST_FAITHFUL, PYTHON_PROTOTYPING, "Rust over Py proto"),
    (PYTHON_PROTOTYPING, PYTHON_FAITHFUL, "Proto over faithful"),
)


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _rustc_version() -> str:
    """The compiler that built ``ipu_emu._native``, from the ``.comment`` it embeds."""
    import ipu_emu._native as native

    found = re.search(rb"rustc version ([^\x00]+)", Path(native.__file__).read_bytes())
    return found.group(1).decode(errors="replace").strip() if found else "unknown"


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def _workspace_file(name: str) -> str:
    workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    path = Path(workspace) / name if workspace else None
    return path.read_text().strip() if path and path.is_file() else "unknown"


def _commit() -> str:
    workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY", ".")
    git = ["git", "-C", workspace]
    try:
        commit = subprocess.run(
            [*git, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            [
                *git,
                "diff",
                "--quiet",
                "HEAD",
                "--",
                ".",
                ":(exclude)MODULE.bazel.lock",
                f":(exclude){REPORT}",
            ],
            check=False,
        ).returncode
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit} (with uncommitted changes)" if dirty else commit


def machine() -> list[tuple[str, str]]:
    """The machine, the tools and the build the numbers come from."""
    from ipu_emu.prototyping import build_enabled

    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cores = f"{os.cpu_count()} logical" + (f" ({affinity} usable)" if affinity else "")
    return [
        ("CPU", _cpu_model()),
        ("Cores", cores),
        ("OS", f"{platform.system()} {platform.release()} {platform.machine()}"),
        ("Python", platform.python_version()),
        ("rustc", _rustc_version()),
        ("Bazel", f"{_workspace_file('.bazelversion')} (`.bazelversion`)"),
        ("numpy, torch", f"{_version('numpy')}, {_version('torch')}"),
        ("Build", f"prototyping built: {'yes' if build_enabled() else 'no'}"),
        ("Commit", _commit()),
        ("Date", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")),
    ]


def measure(
    runs: Sequence[tuple[str, str]], modes: Sequence[str], repeats: int, budget_s: float, jobs: int
) -> list[Timing]:
    """Time each kernel of ``runs`` in ``modes``, ``jobs`` kernels at once.

    Each worker is a fresh interpreter (``spawn``); a run's modes run in one
    worker, taking turns, so they share the conditions.
    """
    found: list[Timing] = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
        futures = {
            pool.submit(measure_run, kernel, fmt, list(modes), repeats, budget_s): (kernel, fmt)
            for kernel, fmt in runs
        }
        for done, future in enumerate(as_completed(futures), 1):
            timings = [Timing.from_json(t) for t in future.result()]
            found += timings
            spent = sum(sum(t.samples) for t in timings)
            kernel, fmt = futures[future]
            print(f"[{done}/{len(runs)}] {kernel} {fmt}: {spent:.1f} s emulated", flush=True)
    order = {run: i for i, run in enumerate(runs)}
    rank = {mode: i for i, mode in enumerate(modes)}
    return sorted(found, key=lambda t: (order[(t.kernel, t.format)], rank[t.mode]))


def _ms(seconds: float) -> str:
    ms = seconds * 1000
    return f"{ms:,.0f}" if ms >= 100 else f"{ms:.3g}"


def _rate(rate: float) -> str:
    return f"{rate:,.0f}"


def _x(ratio: float) -> str:
    return f"{ratio:.1f}×" if ratio >= 10 else f"{ratio:.2f}×"


def _geomean(values: Sequence[float]) -> float:
    return math.exp(statistics.fmean(math.log(v) for v in values))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], right: int = 1) -> list[str]:
    """A Markdown table; columns from ``right`` on are right-aligned."""
    align = ["---" if i < right else "---:" for i in range(len(header))]
    return [f"| {' | '.join(row)} |" for row in (header, align, *rows)]


_Runs = dict[tuple[str, str], dict[str, Timing]]
_Pair = tuple[Mode, Mode, str]


def _method(
    by_run: _Runs, modes: Sequence[Mode], repeats: int, budget_s: float, jobs: int, elapsed_s: float
) -> list[str]:
    return [
        "## Method",
        "",
        f"Every kernel's default case, in each format it runs in ({len(by_run)} runs of",
        f"{len({k for k, _ in by_run})} kernels and templates), on "
        + ", ".join(m.label for m in modes)
        + ".",
        "Only the emulated run (`model.run`) is timed; every run is checked against",
        "its golden as the tests check it. A mode runs a case up to "
        f"{repeats} times and stops early",
        f"once its runs add up to {budget_s:g} s; the time shown is the median of its runs",
        f"(the *runs* columns). The modes take turns; {jobs} kernels run at once.",
        f"The whole report took {elapsed_s / 60:.1f} min. Cycles/s is the case's cycles",
        "over its median time. A speedup is the slower mode's median time over the",
        "faster one's.",
    ]


def _speedups(by_run: _Runs, modes: Sequence[Mode], pairs: Sequence[_Pair]) -> list[str]:
    rows = []
    for fast, slow, _ in pairs:
        ratios = [
            r[slow.name].median_s / r[fast.name].median_s
            for r in by_run.values()
            if fast.name in r and slow.name in r
        ]
        total_fast = sum(r[fast.name].median_s for r in by_run.values() if slow.name in r)
        total_slow = sum(r[slow.name].median_s for r in by_run.values() if fast.name in r)
        rows.append(
            (
                f"{fast.label} over {slow.label}",
                _x(total_slow / total_fast),
                _x(_geomean(ratios)),
                _x(statistics.median(ratios)),
                _x(min(ratios)),
                _x(max(ratios)),
            )
        )
    lines = [
        "## Speedups",
        "",
        *_table(("", "All runs' time", "Geometric mean", "Median", "Min", "Max"), rows),
        "",
        "*All runs' time*: the sum of the slower mode's medians over the faster one's.",
        "The rest are over the runs' speedups.",
        "",
        "| Mode | Emulated time, all runs (s) | Cycles/s, all runs |",
        "|---|---:|---:|",
    ]
    total_cycles = sum(next(iter(r.values())).cycles for r in by_run.values())
    for mode in modes:
        seconds = sum(r[mode.name].median_s for r in by_run.values() if mode.name in r)
        lines.append(f"| {mode.label} | {seconds:,.1f} | {_rate(total_cycles / seconds)} |")
    return lines


def _run_tables(by_run: _Runs, modes: Sequence[Mode], pairs: Sequence[_Pair]) -> list[str]:
    header = ["Kernel", "Format", "Cycles"]
    for mode in modes:
        header += [f"{mode.label} (ms)", "runs", "cycles/s"]
    header += [column for _, _, column in pairs]

    def row(kernel: str, fmt: str) -> list[str]:
        run = by_run[(kernel, fmt)]
        cells = [kernel, fmt, f"{next(iter(run.values())).cycles:,}"]
        for mode in modes:
            t = run[mode.name]
            cells += [_ms(t.median_s), str(len(t.samples)), _rate(t.cycles_per_s)]
        cells += [_x(run[slow.name].median_s / run[fast.name].median_s) for fast, slow, _ in pairs]
        return cells

    bench_rows = []
    for kernel, fmt in BENCH_CASES:
        formats = [f for k, f in by_run if k == kernel]
        chosen = formats[0] if fmt is None and formats else fmt
        if (kernel, chosen) in by_run:
            bench_rows.append(row(kernel, chosen))
    return [
        "## The `//tools/bench` cases",
        "",
        "The cases the nightly benchmarks time (`kernels` and `emulator` modules).",
        "",
        *_table(header, bench_rows, right=2),
        "",
        "## Every run",
        "",
        *_table(header, [row(kernel, fmt) for kernel, fmt in by_run], right=2),
    ]


def render(
    timings: Sequence[Timing],
    info: Sequence[tuple[str, str]],
    *,
    repeats: int,
    budget_s: float,
    jobs: int,
    elapsed_s: float,
) -> str:
    """The report, as Markdown."""
    modes = [m for m in MODES if any(t.mode == m.name for t in timings)]
    by_run: _Runs = {}
    for t in timings:
        by_run.setdefault((t.kernel, t.format), {})[t.mode] = t
    pairs = [(a, b, c) for a, b, c in SPEEDUPS if a in modes and b in modes]
    command = "bazel run --local_resources=memory=HOST_RAM*.4 //tools/bench:backend_report"
    lines = [
        "# Backend report: Rust against Python",
        "",
        f"Written by `{command}`",
        "(`tools/bench/README.md`, Backend report); do not edit it by hand. Wall times",
        "differ from run to run and from machine to machine: compare numbers from",
        "one report, not across reports.",
        "",
        "## Machine and tools",
        "",
        *_table(("Item", "Value"), info, right=2),
        "",
        *_method(by_run, modes, repeats, budget_s, jobs, elapsed_s),
        "",
        *_speedups(by_run, modes, pairs),
        "",
        *_run_tables(by_run, modes, pairs),
        "",
    ]
    return "\n".join(lines)


def _default_out() -> Path:
    workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    return Path(workspace) / REPORT if workspace else Path.cwd() / REPORT.name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help=f"the report file (default: {REPORT})")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="most runs per case and mode")
    parser.add_argument(
        "--budget", type=float, default=BUDGET_S, help="seconds after which a mode stops repeating"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(3, (os.cpu_count() or 2) - 1)),
        help="kernels at once",
    )
    parser.add_argument("--only", action="append", metavar="KERNEL", help="only this kernel")
    parser.add_argument(
        "--mode",
        action="append",
        choices=[m.name for m in MODES],
        help="only this mode (default: every mode the build allows)",
    )
    args = parser.parse_args(argv)
    built = available()
    modes = args.mode or [m.name for m in built]
    missing = sorted(set(modes) - {m.name for m in built})
    if missing:
        raise SystemExit(f"this build cannot run {missing}: prototyping needs --config=proto")
    start = time.perf_counter()
    runs = default_runs(args.only)
    timings = measure(runs, modes, args.repeats, args.budget, args.jobs)
    report = render(
        timings,
        machine(),
        repeats=args.repeats,
        budget_s=args.budget,
        jobs=args.jobs,
        elapsed_s=time.perf_counter() - start,
    )
    out = args.out or _default_out()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
