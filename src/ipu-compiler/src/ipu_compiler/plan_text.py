"""A plan as stable text, for golden files.

One line per unit, in order, then the buffers: what each kernel covers, where
every input comes from and every output lands. Nothing in it depends on a run,
a machine or a set's order, so a change to it is a change to the plan.
(:mod:`ipu_compiler.report` is the readable report, with counts and tables.)
"""

from __future__ import annotations

from ipu_compiler.units import Edge, Elided, HostOp, Plan, Step

__all__ = ["plan_text"]


def _edge(e: Edge) -> str:
    where = f"@{e.first_row}" if e.first_row else ""
    return f"{e.tensor}={e.value or '-'}:{e.kind}[{e.source}]x{e.rows}{where}"


def plan_text(plan: Plan) -> str:
    """The plan's units and buffers, one per line."""
    lines = []
    for i, u in enumerate(plan.units):
        if isinstance(u, Step):
            outs = " ".join(
                f"{t}={b.buffer}@{b.first_row}x{b.rows}" for t, b in sorted(u.outputs.items())
            )
            lines.append(
                f"{i:3d} STEP {u.index} {u.kernel} [{u.match.label}] nodes={','.join(u.match.nodes)}"
                f" in: {' '.join(_edge(e) for e in u.inputs)} out: {outs}"
            )
        elif isinstance(u, Elided):
            where = f"@{u.first_row}x{u.rows}" if u.on == "ipu" else ""
            lines.append(f"{i:3d} ELIDED {u.node.name} {u.node.op} of {u.source} on {u.on}{where}")
        elif isinstance(u, HostOp):
            ins = " ".join(_edge(e) for e in u.inputs)
            lines.append(f"{i:3d} HOST {u.node.name} {u.node.op} ({u.kind}) in: {ins}")
    lines.append("buffers: " + " ".join(f"{b}x{r}" for b, r in sorted(plan.buffers.items())))
    lines.append("outputs: " + " ".join(plan.graph.outputs))
    return "\n".join(lines) + "\n"
