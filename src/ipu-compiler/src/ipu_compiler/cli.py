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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ipu_compiler", description=__doc__)
    parser.add_argument("model", help="a graph file (.pt2), or dp3")
    parser.add_argument("--small", action="store_true", help="the quarter-channel config")
    parser.add_argument("--run", action="store_true", help="run the plan on the emulator")
    parser.add_argument("--tables", action="store_true", help="list every step's tables")
    parser.add_argument(
        "--choices", action="store_true", help="list what else could run each step, and its cost"
    )
    parser.add_argument(
        "--dram", action=argparse.BooleanOptionalAction, default=True,
        help="choose kernels by their time with DRAM counted; --no-dram: by their cycles alone",
    )  # fmt: skip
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
    parser.add_argument("--dram-gbs", type=float, default=Hardware.dram_gbs, help="DRAM GB/s")
    parser.add_argument("--clock-ghz", type=float, default=Hardware.clock_ghz, help="IPU clock")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    try:
        hw = _hardware(args)
    except ValueError as error:
        parser.error(str(error))
    graph, inputs, reference, title = _load(args.model, small=args.small)
    covered = plan(graph, hw=hw, dram=args.dram)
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
            choices=args.choices,
            run=run,
        )
    )
    ok = run is None or run.passed  # every step held to its golden; the error is reported
    if args.strict and covered.host_ops:
        print(f"--strict: {len(covered.host_ops)} op(s) run on the host", file=sys.stderr)
        ok = False
    return 0 if ok else 1


def _hardware(args: argparse.Namespace) -> Hardware:
    return Hardware(
        banks=args.banks, max_tables=args.max_tables, handover=not args.no_handover,
        imem_words=args.imem, reach=args.reach,
        dram_gbs=args.dram_gbs, clock_ghz=args.clock_ghz,
    )  # fmt: skip


def _compare(run: Run, mutated: list[np.ndarray], want: list[np.ndarray]) -> None:
    """Record how far ``run``'s outputs and ``mutated`` inputs are from ``want``."""
    got = [*run.outputs, *mutated]
    run.error = max(float(np.abs(g - w).max(initial=0.0)) for g, w in zip(got, want, strict=True))
    run.scale = max(float(np.abs(w).max(initial=0.0)) for w in want)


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
