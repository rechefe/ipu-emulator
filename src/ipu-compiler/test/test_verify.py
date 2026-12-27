"""The verifier names the pass and the first violation: each check on a plan
or graph with one thing broken."""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ipu_compiler.capture import Graph, capture
from ipu_compiler.layout import assign
from ipu_compiler.planner import Edge, plan
from ipu_compiler.relayout import Relayouts
from ipu_compiler.selection import Claim, Selection, select
from ipu_compiler.units import Elided, Placed, Plan, Step
from ipu_compiler.verify import (
    VerifyError,
    check_graph,
    check_layout,
    check_plan,
    check_relayouts,
    check_selection,
)
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")


class Two(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(torch.relu(self.a(x))) + x


@pytest.fixture(scope="module")
def covered():
    return plan(capture(Two().eval(), (torch.randn(2, 128),)))


def test_a_good_plan_passes(covered):
    check_graph(covered.graph, "x")
    check_plan(covered)


def test_a_value_read_before_it_is_produced(covered):
    g = covered.graph
    broken = Graph(g.values, list(reversed(g.nodes)), g.inputs, g.outputs, g.program)
    with pytest.raises(VerifyError, match="after legalize: .* before anything produces it"):
        check_graph(broken, "legalize")


def test_a_missing_output(covered):
    g = covered.graph
    broken = Graph(g.values, g.nodes, g.inputs, [*g.outputs, "nowhere"], g.program)
    with pytest.raises(VerifyError, match="graph result nowhere does not exist"):
        check_graph(broken, "fold_constants")


def test_a_duplicated_node_output(covered):
    g = covered.graph
    broken = Graph(g.values, [*g.nodes, g.nodes[0]], g.inputs, g.outputs, g.program)
    with pytest.raises(VerifyError, match="produced twice"):
        check_graph(broken, "legalize")


def test_overlapping_claims():
    graph = capture(Two().eval(), (torch.randn(2, 128),))
    names = [n.name for n in graph.nodes]
    sel = Selection()
    for last, nodes in ((names[1], names[:2]), (names[2], names[1:3])):
        sel.claims[last] = Claim(tuple(nodes), last, (object(),))  # type: ignore[arg-type]
    with pytest.raises(VerifyError, match="after select: .* is in two claims"):
        check_selection(graph, sel)


def test_a_claim_that_reads_a_value_the_graph_lost():
    registry = default_registry()
    graph = capture(Two().eval(), (torch.randn(2, 128),))
    selection = select(graph, registry, "fp32")
    chosen = assign(graph, selection, Relayouts(registry, "fp32", None))
    check_relayouts(graph, chosen, chosen)
    (lost,) = graph.inputs
    values = {name: value for name, value in graph.values.items() if name != lost}
    with pytest.raises(VerifyError, match=f"reads {lost}, which is no value of the graph"):
        check_relayouts(replace(graph, values=values), chosen, chosen)


def test_covered_must_agree_with_the_claims(covered):
    graph = covered.graph
    first = graph.nodes[0].name
    sel = Selection({first: Claim((first,), first, (object(),))}, {}, {})  # type: ignore[arg-type]
    with pytest.raises(VerifyError, match="covered disagrees"):
        check_selection(graph, sel)


def test_a_variant_that_is_not_the_claims(covered):
    graph = covered.graph
    first = graph.nodes[0].name
    own, other = object(), object()
    sel = Selection({first: Claim((first,), first, (own,))}, {first: first}, {})  # type: ignore[arg-type]
    with pytest.raises(VerifyError, match="after assign: .* none of its own"):
        check_layout(sel, {first: other})  # type: ignore[dict-item]


def test_an_edge_read_before_its_producer(covered):
    first, second = covered.steps[:2]
    swapped = replace(
        covered,
        units=[replace(second, index=0), replace(first, index=1), *covered.units[2:]],
    )
    with pytest.raises(VerifyError, match="after lowering: .* before it is produced"):
        check_plan(swapped)


def test_an_unknown_edge_kind(covered):
    step = covered.steps[0]
    bad = replace(step, inputs=[replace(step.inputs[0], kind="teleport"), *step.inputs[1:]])  # type: ignore[arg-type]
    with pytest.raises(VerifyError, match="unknown edge kind"):
        check_plan(replace(covered, units=[bad, *covered.units[1:]]))


def test_a_constant_edge_without_data(covered):
    step = next(s for s in covered.steps if any(e.value in covered.graph.inputs for e in s.inputs))
    edges = [
        Edge(e.tensor, e.value, "constant", "param", e.rows)
        if e.value in covered.graph.inputs
        else e
        for e in step.inputs
    ]
    units = [replace(step, inputs=edges) if u is step else u for u in covered.units]
    with pytest.raises(VerifyError, match="constant edge .* has no data"):
        check_plan(replace(covered, units=units))


def test_a_buffer_no_unit_writes(covered):
    with pytest.raises(VerifyError, match="no unit that writes it"):
        check_plan(replace(covered, buffers={**covered.buffers, "stray": 4}))


def test_plan_can_skip_verification():
    graph = capture(Two().eval(), (torch.randn(2, 128),))
    assert plan(graph, verify=False).steps


def test_a_variant_covering_other_nodes(covered):
    graph = covered.graph
    last = covered.steps[0].match.nodes[-1]
    sel = Selection()
    variant = covered.steps[0]
    fake = replace(variant.match, nodes=(*variant.match.nodes, "elsewhere"))
    claim = Claim(variant.match.nodes, last, (SimpleNamespace(match=fake, kernel="k"),))  # type: ignore[arg-type]
    sel.claims[last] = claim
    sel.covered.update({n: last for n in variant.match.nodes})
    with pytest.raises(VerifyError, match="k covers other nodes"):
        check_selection(graph, sel)


class Sliced(nn.Module):
    """Three Linears in a row, the first also read past its first row."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = (nn.Linear(128, 128) for _ in range(3))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.a(x)
        return self.c(self.b(y)), y[16:48]


@pytest.fixture(scope="module")
def sliced():
    return plan(capture(Sliced().eval(), (torch.randn(64, 128),)))


def with_edge(covered: Plan, index: int, **changes: object) -> Plan:
    """``covered``, its step ``index``'s ``x`` edge changed."""
    step = covered.steps[index]
    edges = [replace(e, **changes) if e.tensor == "x" else e for e in step.inputs]  # type: ignore[arg-type]
    return with_unit(covered, step, replace(step, inputs=edges))


def with_unit(covered: Plan, old: object, new: Step | Elided) -> Plan:
    return replace(covered, units=[new if u is old else u for u in covered.units])


def with_output(covered: Plan, index: int, at: Placed) -> Plan:
    """``covered``, step ``index``'s one output placed at ``at``."""
    step = covered.steps[index]
    (out,) = step.match.outputs
    moved = with_unit(covered, step, replace(step, outputs={out.tensor: at}))
    return replace(moved, placed={**covered.placed, str(out.value): at})


def test_a_resident_edge_of_another_value(sliced):
    first = sliced.steps[0].match.outputs[0].value
    with pytest.raises(VerifyError, match="its edges are not its match's inputs"):
        check_plan(with_edge(sliced, 2, value=first))


def test_a_step_that_loses_an_edge(sliced):
    step = sliced.steps[1]
    with pytest.raises(VerifyError, match="its edges are not its match's inputs"):
        check_plan(with_unit(sliced, step, replace(step, inputs=step.inputs[1:])))


def test_an_edge_with_the_wrong_rows(sliced):
    with pytest.raises(VerifyError, match="x takes 64 rows, its edge says 5"):
        check_plan(with_edge(sliced, 1, rows=5))


@pytest.mark.parametrize("kind", ["repack", "pinned"])
def test_a_hand_over_in_place_called_a_seam(sliced, kind):
    with pytest.raises(VerifyError, match=f"the {kind} edge x .* should be resident"):
        check_plan(with_edge(sliced, 1, kind=kind))


def test_an_output_whose_rows_are_in_another_order(sliced):
    step = sliced.steps[1]
    (at,) = step.outputs.values()
    broken = with_output(sliced, 1, replace(at, storage=at.storage[::-1].copy()))
    with pytest.raises(VerifyError, match="is not placed in the rows its kernel writes"):
        check_plan(broken)


def test_a_host_op_that_loses_an_edge():
    """Lifetimes read the edges: without it the rows could be reused too soon."""

    class Sine(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(128, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(self.fc(x))

    covered = plan(capture(Sine().eval(), (torch.randn(4, 128),)))
    (host,) = covered.host_ops
    units = [replace(u, inputs=[]) if u is host else u for u in covered.units]
    with pytest.raises(VerifyError, match="its edges are not the placed values it reads"):
        check_plan(replace(covered, units=units))


def test_two_steps_that_write_one_buffer(sliced):
    (first,), (second,) = (s.outputs.values() for s in sliced.steps[:2])
    broken = with_output(sliced, 1, replace(second, buffer=first.buffer))
    buffers = {b: rows for b, rows in sliced.buffers.items() if b != second.buffer}
    with pytest.raises(VerifyError, match=f"writes {first.buffer}, which .* wrote"):
        check_plan(replace(broken, buffers=buffers))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"first_row": 17}, "its rows are not where plan.placed says"),
        ({"rows": 1}, "its rows are not where plan.placed says"),
        ({"on": "host"}, "is on the host, but its source"),
    ],
)
def test_an_alias_that_misstates_its_rows(sliced, changes, message):
    (alias,) = (u for u in sliced.units if isinstance(u, Elided))
    assert (alias.on, alias.first_row, alias.rows) == ("ipu", 16, 32)
    with pytest.raises(VerifyError, match=message):
        check_plan(with_unit(sliced, alias, replace(alias, **changes)))


def test_an_alias_placed_on_other_rows_of_its_source(sliced):
    (alias,) = (u for u in sliced.units if isinstance(u, Elided))
    at = replace(sliced.placed[alias.node.out], first_row=8)
    broken = with_unit(sliced, alias, replace(alias, first_row=8))
    with pytest.raises(VerifyError, match="is not the rows the op takes of"):
        check_plan(replace(broken, placed={**sliced.placed, alias.node.out: at}))


@pytest.mark.parametrize("side", ["inputs", "outputs"])
def test_a_claims_variants_that_bind_different_values(covered, side):
    step = covered.steps[0]
    bindings = getattr(step.match, side)
    other = replace(step.match, **{side: (replace(bindings[0], value="elsewhere"), *bindings[1:])})
    last = step.match.nodes[-1]
    variants = (
        SimpleNamespace(match=step.match, kernel="k"),
        SimpleNamespace(match=other, kernel="j"),
    )
    claim = Claim(step.match.nodes, last, variants)  # type: ignore[arg-type]
    sel = Selection({last: claim}, dict.fromkeys(step.match.nodes, last), {})
    with pytest.raises(VerifyError, match=f"j and k bind different {side}"):
        check_selection(covered.graph, sel)
