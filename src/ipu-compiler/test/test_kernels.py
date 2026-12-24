"""Every routed kernel adheres to the compiler: selection over the zoo's graph
files and the test blocks offers it as a variant (or a hand-over's
conversion runs it), or ``expected_kernels``
lists it with why (both ways: a kernel that becomes reachable leaves the list)."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from pathlib import Path

import torch
from blocks import CASES
from expected_kernels import GROUPS, UNREACHED
from physical_ai import CASES as PHYSICAL_AI

from ipu_compiler import archive
from ipu_compiler.capture import Graph, capture, from_program
from ipu_compiler.layout import assign
from ipu_compiler.planner import fold_constants
from ipu_compiler.relayout import Relayouts, insert
from ipu_compiler.rewrite import legalize
from ipu_compiler.selection import select
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")

GRAPHS = Path(__file__).parent.parent / "graphs"
REGISTRY = default_registry()


def _graphs() -> Iterator[Graph]:
    """One at a time, the zoo's without weights: nothing runs."""
    for path in sorted(GRAPHS.glob("*.pt2")):
        yield from_program(archive.load(path, weights=False).program)
    for make, shape, _ in CASES.values():
        torch.manual_seed(0)
        yield capture(make().eval(), (torch.randn(*shape),))
    for block in PHYSICAL_AI.values():
        torch.manual_seed(0)
        model, inputs = block()
        yield capture(model.eval(), inputs)


def _reached() -> set[str]:
    seen: set[str] = set()
    relayouts = Relayouts(REGISTRY, "fp32")
    for captured in _graphs():
        graph = legalize(fold_constants(captured)[0], REGISTRY, "fp32")
        selection = select(graph, REGISTRY, "fp32")
        chosen = assign(graph, selection, relayouts)
        seen |= {v.kernel for v in insert(graph, selection, chosen, relayouts)[2].values()}
        for claim in selection.claims.values():
            seen |= {v.kernel for v in claim.variants}
    return seen


def test_every_kernel_is_reached_or_listed_and_never_both():
    reached = _reached()
    routed = set(REGISTRY.manifests)
    assert not reached & set(UNREACHED), "reachable now: drop them from expected_kernels"
    assert routed - reached - set(UNREACHED) == set(), "unreached, with no reason listed"
    assert set(UNREACHED) - routed == set(), "listed, but not in the registry"


def test_a_kernel_is_listed_once():
    listed = [k for kernels in GROUPS.values() for k in kernels]
    assert len(listed) == len(set(listed))
