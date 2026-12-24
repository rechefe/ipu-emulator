"""The plan as text: coverage, the kernel order, the seams, the tables.

Sections, in order:

1. Coverage: how many ops run in kernels, are elided, folded, or run on
   the host.
2. Kernel order: each step, its kernel, what it computes, where each input
   comes from (``R`` resident, ``C`` constant, ``I`` model input, and the
   seams ``H`` host-computed, ``P`` repacked, ``X`` copied to the row a kernel
   pins it to) and its
   predicted cycles (``~``, the kernel's fitted model).
3. Elided: index-only ops folded into their input's rows, by op.
4. Host work and seams: each op the host runs and why, and each edge where
   data leaves XMEM between programs.
5. Tables: the hardware assumed, then per step the banks and DRAM traffic,
   and every finding (over budget, IMEM, FP32-only, emulator-only slots).
6. Compute or memory bound: each kernel's cycles against the time its DRAM
   traffic takes, and the DRAM rate below which memory bounds it
   (:mod:`ipu_compiler.bound`).
7. What else could run each step, and its cost there (``choices``: each one's;
   else the count, and those that would take less time).
8. With a run: each step's cycles and the comparison with torch.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ipu_compiler.allocate import AllocationError, Memory, allocate, blocks
from ipu_compiler.bound import Bound, Option, bounds, options
from ipu_compiler.execute import Run
from ipu_compiler.memory import Hardware, StepTables, held_caches
from ipu_compiler.units import Edge, Elided, Plan, Step

__all__ = ["render"]

_MARK = {
    "resident": "R",
    "constant": "C",
    "model_input": "I",
    "host_compute": "H!",
    "repack": "P!",
    "pinned": "X!",
}

_WHY = {
    "no_pattern": "no pattern",
    "rejected": "pattern rejects it",
    "refused": "registry refuses it",
    "moves_data": "index op moves data",
    "position": "input preparation",
}


def _written(plan: Plan) -> list[tuple[Step, Edge]]:
    """The seams into kernels: what the host writes (not what it reads back)."""
    return [(u, e) for u, e in plan.seams() if isinstance(u, Step) and e.kind != "readback"]


def _coverage(plan: Plan, memory: Memory | AllocationError | None) -> list[str]:
    graph = plan.graph
    covered = sum(len(s.match.nodes) for s in plan.steps)
    aliases = [u for u in plan.units if isinstance(u, Elided)]
    total = len(graph.nodes) + len(plan.folded)
    host = len(plan.host_ops)
    lines = [
        "== Coverage",
        f"ops in the exported graph:            {total}",
        f"  run in kernels ({len(plan.steps)} steps):       {covered}",
        f"  elided (index only, no data moved): {len(aliases)}",
        f"  folded to constants at compile time:{len(plan.folded):4d}",
        f"  run on the host:                    {host}",
        f"kernel inputs crossing the host (seams): {len(_written(plan))}",
        _memory(plan, memory),
    ]
    gaps = plan.gaps()
    if gaps:
        lines.append("host ops by op and why (the work list):")
        example: dict[tuple[str, str], str] = {}
        for u in plan.host_ops:
            example.setdefault((u.node.op, u.kind), u.reason)
        for (op, kind), n in gaps.most_common():
            lines.append(f"  {n:4d} x {op:34s} {_WHY[kind]:22s} {example[op, kind][:90]}")
    return lines


def _memory(plan: Plan, memory: Memory | AllocationError | None) -> str:
    """The XMEM rows the allocation takes at its fullest unit."""
    if memory is None:
        try:
            memory = allocate(plan)
        except AllocationError as error:
            memory = error
    if isinstance(memory, AllocationError):
        return f"memory: does not fit -- {memory}"
    blocks_rows = sum(b.rows for b in blocks(plan))
    return (
        f"XMEM (FP32 rows): peak {memory.peak} of {memory.capacity} "
        f"(rows reused: {blocks_rows} without reuse)"
    )


def _order(plan: Plan, tables: Sequence[StepTables] | None, run: Run | None) -> list[str]:
    lines = ["", "== Kernel order",
             "  #  kernel                 computes                                   inputs"]  # fmt: skip
    by_step = {t.step.index: t for t in tables or ()}
    cycles = {s.index: s.cycles for s in run.steps} if run else {}
    for step in plan.steps:
        ins = " ".join(f"{e.tensor}:{_MARK.get(e.kind, e.kind)}" for e in step.inputs)
        extra = ""
        st = by_step.get(step.index)
        if st is not None:
            extra = f"  banks {st.banks:2d}"
        if step.predicted is not None:
            extra += f"  ~{step.predicted:8.0f} cyc"
        if step.index in cycles:
            extra += f"  {cycles[step.index]:8d} cyc"
        lines.append(f"{step.index:3d}  {step.kernel:22s} {step.match.label:42s} {ins}{extra}")
    predicted = [s.predicted for s in plan.steps]
    known = [p for p in predicted if p is not None]
    if known:
        lines.append(
            f"  predicted (~): {sum(known):.0f} cycles over {len(known)} of {len(predicted)} "
            "steps (the kernels' fitted models)"
        )
    return lines


def _elided(plan: Plan) -> list[str]:
    counts: Counter[str] = Counter()
    for u in plan.units:
        if isinstance(u, Elided):
            counts[f"{u.node.op} ({'rows of a resident' if u.on == 'ipu' else 'host value'})"] += 1
    lines = ["", "== Elided (no kernel, no copy)"]
    lines += [f"  {n:3d} x {op}" for op, n in sorted(counts.items())]
    if plan.folded:
        ops = Counter(n.op for n in plan.folded)
        lines.append("  folded: " + ", ".join(f"{n} x {op}" for op, n in sorted(ops.items())))
    return lines


def _seams(plan: Plan) -> list[str]:
    lines = ["", "== Host work and seams (data leaves the IPU programs)"]
    if not plan.host_ops:
        lines.append("  none: every op runs in a kernel")
    for op in plan.host_ops:
        scope = f" [{op.node.scope}]" if op.node.scope else ""
        lines.append(f"  HOST {op.node.name} = {op.node.op}{scope} ({_WHY[op.kind]}): {op.reason}")
        for e in op.inputs:
            lines.append(f"       reads back {e.value} ({e.rows} rows) from {e.source}")
    seams = _written(plan)
    if seams:
        lines.append("  writes into kernels:")
        for unit, e in seams:
            what = {
                "host_compute": "computed by the host",
                "repack": "repacked by the host",
                "pinned": "a host copy to the row the kernel pins it to",
            }[e.kind]
            lines.append(
                f"    step {unit.index:3d} {unit.kernel}.{e.tensor} <- {e.value} ({e.rows} rows, {what})"
            )
    return lines


def _tables(tables: Sequence[StepTables], hw: Hardware, verbose: bool) -> list[str]:
    lines = ["", "== Tables on the hardware banks", "  assumed:"]
    lines += [f"    {line}" for line in hw.describe()]
    peak = max(tables, key=lambda t: t.banks)
    reads = sum(t.dram_reads for t in tables)
    writes = sum(t.dram_writes for t in tables)
    over = [t for t in tables if t.banks > hw.banks]
    many = [t for t in tables if t.ids > hw.max_tables]
    kept = {t.buffer for st in tables for t in st.tables if t.resident}
    handed = {t.buffer for st in tables for t in st.tables if t.source == "resident"}
    lines += [
        f"  peak banks: {peak.banks} (step {peak.step.index}, {peak.step.kernel}); "
        f"over {hw.banks}: {len(over)} step(s); over {hw.max_tables} tables: {len(many)}",
        f"  DRAM traffic: {reads} rows read, {writes} rows written "
        f"({(reads + writes) * hw.row_bytes / 2**20:.1f} MiB at {hw.row_bytes} B a row)",
        f"  hand-overs resident in their banks: {len(kept)}; spilled to DRAM: {len(handed - kept)}",
        f"  largest program: {max(t.words for t in tables)} words (IMEM {hw.imem_words})",
    ]
    findings: Counter[str] = Counter()
    for st in tables:
        for f in st.findings:
            findings[f"{st.step.kernel}: {f}"] += 1
    if findings:
        lines.append("  findings:")
        lines += [f"    {n:3d} step(s)  {f}" for f, n in sorted(findings.items())]
    if verbose:
        for st in tables:
            lines.append(
                f"  step {st.step.index} {st.step.kernel}: {st.banks} banks "
                f"({st.held_banks} resident, {st.prefetch} the next step's prefetch), "
                f"{st.ids} IDs, DRAM r/w {st.dram_reads}/{st.dram_writes} rows"
            )
            for t in st.tables:
                walk = "whole" if t.whole else f"window of {t.banks} banks, {t.loads} pass(es)"
                if t.resident:
                    walk = f"resident ({t.buffer})"
                elif t.same_as:
                    walk = f"the table {t.same_as} is"
                lines.append(
                    f"      {t.cr:4s} {t.tensor:6s} {t.kind:11s} {t.source:12s} "
                    f"{t.rows:7d}+{t.overhead_rows} rows  {t.banks:2d} bank(s) {walk}"
                    f"  DRAM r/w {t.dram_reads}/{t.dram_writes}"
                )
    return lines


def _bounds(tables: Sequence[StepTables], hw: Hardware, run: Run | None) -> list[str]:
    found = bounds(tables, hw, {s.index: s.cycles for s in run.steps} if run else None)
    known = [b for b in found if b.compute is not None]
    lines = [
        "",
        f"== Compute or memory bound (DRAM at {hw.dram_rate:.0f} B a cycle)",
        "  #  kernel                   compute cyc   memory cyc     DRAM MB  needs B/cyc  bound by",
    ]
    lines += [
        f"{b.step.step.index:3d}  {b.step.step.kernel:22s} {_number(b.compute, 13)} {b.memory:12.0f} "
        f"{b.dram_bytes / 1e6:11.3f} {_number(b.needs, 12, 1)}  {b.by}{' *' if b.skips else ''}"
        for b in found
    ]
    if known:
        compute, overlapped = sum(b.compute or 0 for b in known), sum(b.cycles for b in known)
        lines.append(
            f"  memory bound: {sum(b.by == 'memory' for b in known)} of {len(known)} steps; "
            f"{_total(known, compute, overlapped)}"
        )
    if skipping := [b for b in known if b.skips]:
        still = sum(b.least > (b.compute or 0) for b in skipping)
        lines.append(
            f"  * charged rows the kernel skips (more than one a cycle): {len(skipping)} step(s), "
            f"{sum(b.by == 'memory' for b in skipping)} memory bound; {still} if only rows it can read move"
        )
    if len(known) < len(found):
        lines.append(f"  no cycle model: {len(found) - len(known)} step(s), in no total")
    return lines


def _choices(tables: Sequence[StepTables], hw: Hardware, *, listed: bool) -> list[str]:
    """The kernels that could run each step, against the one that does: steps
    with the same choices at the same cost in one group."""
    groups: dict[tuple[tuple[object, ...], ...], tuple[list[int], list[Option]]] = {}
    for st in tables:
        if found := options(st, hw):
            key = tuple(_option_key(o) for o in found)
            groups.setdefault(key, ([], found))[0].append(st.step.index)
    if not groups:
        return []
    steps = sum(len(at) for at, _ in groups.values())
    faster = {key: _faster(found) for key, (_, found) in groups.items()}
    ahead = sum(len(at) for key, (at, _) in groups.items() if faster[key])
    lines = [
        "",
        "== Choices (each alternative alone, the steps around it as they are)",
        f"  {steps} of {len(tables)} steps had more than one; "
        f"at {ahead} an alternative takes less time with DRAM counted",
    ]
    shown = [(key, *group) for key, group in groups.items() if listed or faster[key]]
    if shown:
        lines.append(
            "  kernel                   compute cyc   memory cyc  convert cyc    total cyc  bound by"
        )
    for key, at, found in shown:
        lines.append(f"  step {', '.join(map(str, at))}:")
        for o in found if listed else [found[0], *faster[key]]:
            lines.append(_option(o, found[0], o in faster[key]))
    return lines


def _option_key(o: Option) -> tuple[object, ...]:
    b, c = o.bound, o.choice
    return (
        c.kernel,
        repr(c.spans[0].params),
        b.compute,
        b.memory,
        c.conversion,
        c.host_rows,
        o.runs,
    )


def _faster(found: Sequence[Option]) -> list[Option]:
    """The alternatives that run and take less time than the first, which does."""
    now = found[0].cycles
    if now is None:
        return []
    return [o for o in found[1:] if o.runs and o.cycles is not None and o.cycles < now]


def _option(o: Option, runs: Option, faster: bool) -> str:
    b, c = o.bound, o.choice
    notes: list[str] = [b.by]
    if c.host_rows:
        notes.append(f"{c.host_rows:.0f} rows through the host")
    if b.step.errors:
        notes.append("does not fit")
    if c.kernel == runs.choice.kernel and not c.chosen:
        mine, its = runs.choice.spans[0].params, c.spans[0].params
        differs = [f"{k}={v}" for k, v in its.items() if mine.get(k) != v]
        notes.append(" ".join(differs) or "other bindings")
    mark = "*" if c.chosen else "<" if faster else " "
    return (
        f"   {mark} {c.kernel:20s} {_number(b.compute, 13)} {b.memory:12.0f} {c.conversion:12.0f} "
        f"{_number(o.cycles, 12)}  {'; '.join(notes)}"
    )


def _total(known: Sequence[Bound], compute: float, overlapped: float) -> str:
    memory = sum(b.memory for b in known)
    ratio = overlapped / compute if compute else 1.0
    return (
        f"compute {compute:.0f} cycles, {overlapped:.0f} with DRAM overlapped ({ratio:.2f}x), "
        f"{compute + memory:.0f} without overlap"
    )


def _number(value: float | None, width: int, digits: int = 0) -> str:
    return f"{'?':>{width}s}" if value is None else f"{value:{width}.{digits}f}"


def _caches(plan: Plan, tables: Sequence[StepTables]) -> list[str]:
    """Each cache: where the banks keep it, its rows, its DRAM traffic a call."""
    held = held_caches(plan, tables)
    lines = ["", "== Caches (kept from call to call, at fixed DRAM rows)"]
    for buffer, name in plan.persistent.items():
        mine = [t for st in tables for t in st.tables if t.buffer == buffer]
        reads, writes = sum(t.dram_reads for t in mine), sum(t.dram_writes for t in mine)
        where = "held in the banks" if buffer in held else "streamed"
        where += ", only read" if name in plan.graph.shared else ""
        lines.append(
            f"  {plan.graph.values[name].target or name:24s} {plan.buffers[buffer]:7d} rows  "
            f"{where:28s}  DRAM r/w {reads}/{writes} rows a call"
        )
    if len(held) < len(plan.persistent):
        lines.append("  (an append drains whole banks: the rows it does not change move too)")
    state = [n for n in plan.graph.mutated if n not in plan.persistent.values()]
    for name in state:
        lines.append(f"  {plan.graph.values[name].target or name:24s} kept on the host")
    return lines


def _run(run: Run) -> list[str]:
    lines = [
        "",
        "== Emulator run",
        f"  {len(run.steps)} steps, {run.cycles} cycles, every step's golden "
        + ("held" if run.passed else "FAILED"),
        f"  kernel inputs the host wrote between steps: {run.host_writes}",
    ]
    if run.error is not None:
        lines.append(
            f"  output vs torch float64: max |error| {run.error:.3g} "
            f"(output max |value| {run.scale or 0:.3g})"
        )
    for s in run.steps:
        if not s.passed:
            lines.append(f"  step {s.index} {s.kernel} FAILED: {s.detail[:300]}")
    return lines


def render(  # noqa: PLR0913 -- every argument is an optional section of the text
    plan: Plan,
    *,
    title: str = "",
    tables: Sequence[StepTables] | None = None,
    hw: Hardware | None = None,
    verbose_tables: bool = False,
    choices: bool = False,
    run: Run | None = None,
    memory: Memory | AllocationError | None = None,
) -> str:
    """The plan as text; with ``tables``, the hardware mapping (under ``hw``);
    ``choices``: every step's alternatives; with ``run``, the emulator run and its comparison; ``memory``: the plan's
    allocation, or why it failed (allocated here when not given)."""
    lines = [f"# {title}"] if title else []
    lines += _coverage(plan, memory) + _order(plan, tables, run) + _elided(plan) + _seams(plan)
    if tables and (plan.persistent or plan.graph.initial):
        lines += _caches(plan, tables)
    if tables:
        lines += _tables(tables, hw or Hardware(), verbose_tables)
        lines += _bounds(tables, hw or Hardware(), run)
        lines += _choices(tables, hw or Hardware(), listed=choices)
    if run is not None:
        lines += _run(run)
    return "\n".join(lines) + "\n"
