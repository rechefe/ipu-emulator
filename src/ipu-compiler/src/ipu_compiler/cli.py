"""``python -m ipu_compiler MODEL [--run] [--tables] [--strict]``: cover a model
with kernels and print the plan (and, with ``--run``, run it on the emulator).

``MODEL`` is a graph file (``.pt2``, :mod:`ipu_compiler.archive`) or ``dp3``
(the built-in DP3 step; ``--small`` for its quarter-channel config).
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from ipu_compiler import archive
from ipu_compiler.allocate import AllocationError, Memory, allocate
from ipu_compiler.capture import Graph, capture, from_program
from ipu_compiler.execute import Run, execute
from ipu_compiler.findings import annotate
from ipu_compiler.memory import Hardware, bank_scan
from ipu_compiler.models import dp3
from ipu_compiler.planner import plan
from ipu_compiler.report import render

__all__ = ["main"]

#: ``--run`` fails when an output is further from torch's than this part of the
#: largest output, or :data:`LEAST_ERROR`: only that comparison sees an error
#: of the planner or of a rewrite.
LARGEST_ERROR, LEAST_ERROR = 1e-3, 1e-6


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ipu_compiler", description=__doc__)
    parser.add_argument("model", help="a graph file (.pt2), or dp3")
    parser.add_argument("--small", action="store_true", help="the quarter-channel config")
    parser.add_argument(
        "--run",
        action="store_true",
        help="run the plan on the emulator; fail if its output is not torch's",
    )
    parser.add_argument("--tables", action="store_true", help="list every step's tables")
    parser.add_argument("--strict", action="store_true", help="fail when any op runs on the host")
    parser.add_argument("--no-handover", action="store_true",
                        help="assume OQ-11 says no: every hand-over goes through DRAM")  # fmt: skip
    parser.add_argument("--imem", type=int, default=1024, help="IMEM words a context (OQ-4)")
    parser.add_argument("--banks", type=int, default=16)
    parser.add_argument("--max-tables", type=int, default=16, help="table IDs a program")
    parser.add_argument(
        "--reach",
        choices=["decided", "strict"],
        default="decided",
        help="the banks a jump_back keeps active (memory.Hardware.reach)",
    )
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    graph, inputs, reference, title = _load(args.model, small=args.small)
    hw = Hardware(
        banks=args.banks, max_tables=args.max_tables, handover=not args.no_handover,
        imem_words=args.imem, reach=args.reach,
    )  # fmt: skip
    covered = plan(graph, hw=hw)
    memory: Memory | AllocationError
    try:
        memory = allocate(covered, hw=hw)
        tables = memory.tables
    except AllocationError as error:  # the report says why; the tables show where
        memory, tables = error, bank_scan(covered, hw)
    annotate(tables, hw)
    if args.run and isinstance(memory, AllocationError):
        print(f"--run: the plan does not fit XMEM: {memory}", file=sys.stderr)
        return 2
    run = None
    if args.run:
        assert isinstance(memory, Memory)
        start = time.time()
        run = execute(
            covered, inputs, memory=memory, progress=lambda line: print(line, file=sys.stderr)
        )
        if run.outputs:  # none where a step did not halt: the report says which
            _compare(run, [run.mutated[name] for name in _written(graph)], reference())
        print(f"ran in {time.time() - start:.0f} s", file=sys.stderr)
    sys.stdout.write(
        render(
            covered,
            title=title,
            tables=tables,
            hw=hw,
            memory=memory,
            verbose_tables=args.tables,
            run=run,
        )
    )
    ok = run is None or (run.passed and _close(run))
    if run is not None and run.passed and not ok:
        print("--run: the output is not torch's", file=sys.stderr)
    if args.strict and covered.host_ops:
        print(f"--strict: {len(covered.host_ops)} op(s) run on the host", file=sys.stderr)
        ok = False
    return 0 if ok else 1


def _compare(run: Run, mutated: list[np.ndarray], want: list[np.ndarray]) -> None:
    """Record how far ``run``'s outputs and ``mutated`` inputs are from ``want``:
    NaN if one is NaN or infinite where the other is not."""
    got = [*run.outputs, *mutated]
    errors = [_distance(g, w) for g, w in zip(got, want, strict=True)]
    run.error = float(np.max(errors, initial=0.0))  # NaN if any is; max() may drop one
    sizes = [np.abs(w[np.isfinite(w)].astype(np.float64)).max(initial=0.0) for w in want]
    run.scale = float(max(sizes, default=0.0))


def _distance(got: np.ndarray, want: np.ndarray) -> float:
    """The largest |got - want|, a bool as 0 or 1; two NaNs, or two infinities
    of one sign, are the same."""
    if got.shape != want.shape:
        return float("inf")
    a, b = got.astype(np.float64), want.astype(np.float64)
    differ = (a != b) & ~(np.isnan(a) & np.isnan(b))
    return float(np.abs(a[differ] - b[differ]).max(initial=0.0))


def _close(run: Run) -> bool:
    """Whether the comparison with torch holds (none was made: it does)."""
    if run.error is None:
        return True
    return run.error <= max(LARGEST_ERROR * (run.scale or 0.0), LEAST_ERROR)


def _written(graph: Graph) -> list[str]:
    """The caller's inputs the module writes in place (not its buffers)."""
    return [name for name in graph.mutated if name in graph.inputs]


def _load(
    model: str, *, small: bool
) -> tuple[Graph, list[torch.Tensor], Callable[[], list[np.ndarray]], str]:
    """The graph, its inputs, its float64 reference (each output, then each
    input written in place) and a title."""
    if model.endswith(".pt2"):
        loaded = archive.load(model)
        origin = ", ".join(f"{k}={v}" for k, v in loaded.provenance.items())
        graph = from_program(loaded.program)
        written = [graph.inputs.index(name) for name in _written(graph)]
        return (
            graph,
            list(loaded.inputs),
            lambda: [t.numpy() for t in archive.reference(loaded, written)],
            f"{Path(model).stem} ({origin})",
        )
    if model != "dp3":
        raise SystemExit(f"unknown model {model!r}: give a .pt2 graph file or dp3")
    config = dp3.SMALL if small else dp3.DP3
    torch.manual_seed(0)
    net = dp3.ConditionalUnet1D(config)
    inputs = dp3.example_inputs(config)
    return (
        capture(net, inputs),
        list(inputs),
        lambda: [net.double()(*(x.double() for x in inputs)).detach().numpy()],
        f"DP3 ConditionalUnet1D, one denoising step ({'small' if small else 'full'}: {config})",
    )


if __name__ == "__main__":
    raise SystemExit(main())
