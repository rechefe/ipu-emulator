"""Planning does each piece of work once: the guard against what made it slow
and large. vit_tiny (repeated layers, weightless) is planned, allocated,
annotated and reported once; the limits are counts, never seconds. vit_tiny
offers no element-wise storage, so that limit plans two small blocks."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from ipu_as.session import AssemblySession
from ipu_compiler import archive, findings, planner, report
from ipu_compiler.allocate import allocate
from ipu_compiler.capture import capture, from_program
from ipu_compiler.memory import Hardware
from ipu_compiler.patterns import Binding, elementwise
from ipu_harness import tables

warnings.filterwarnings("ignore")

GRAPH = Path(__file__).parent.parent / "graphs" / "vit_tiny.pt2"


class _Seen:
    """What one run did."""

    def __init__(self) -> None:
        self.hooks: list[str] = []  # the case of each run of a table hook
        self.parsed: list[str] = []  # the text of each program parsed
        self.built: list[str | None] = []  # lowering and its check: each value's rows built
        self.weights: set[str | None] = set()  # the values that are no one's rows
        self.placed: list[Any] = []  # the rows the plan keeps
        self.keys: list[bytes] = []  # the bytes in the relayout questions' keys
        self.lowering = False


def _watch(patch: pytest.MonkeyPatch, seen: _Seen) -> None:
    load_file = tables.load_file

    @functools.cache  # one wrapper a hook: the harness keys what it keeps by the function
    def counted(hook: Callable[..., Any]) -> Callable[..., Any]:
        def run(case: Any) -> Any:
            parts = (case.params, case.pins, case.fills)
            text = repr([sorted(p.items()) for p in parts])
            seen.hooks.append(f"{case.manifest.name} {case.format} {text}")
            return hook(case)

        return run

    class Counted:
        def __init__(self, path: Path) -> None:
            self.module = load_file(path)

        def __getattr__(self, name: str) -> Any:
            return counted(getattr(self.module, name))

    patch.setattr(tables, "load_file", Counted)

    parse = AssemblySession.parse_rendered

    def parsed(session: AssemblySession, rendered: str) -> Any:
        seen.parsed.append(rendered)
        return parse(session, rendered)

    patch.setattr(AssemblySession, "parse_rendered", parsed)

    stored = Binding.stored

    def built(binding: Binding, graph: Any, case: Any) -> Any:
        if seen.lowering:
            seen.built.append(binding.value)
        return stored(binding, graph, case)

    patch.setattr(Binding, "stored", built)

    def during_lowering(run: Callable[..., Any]) -> Callable[..., Any]:
        def marked(*args: Any) -> Any:
            seen.lowering = True
            try:
                return run(*args)
            finally:
                seen.lowering = False

        return marked

    patch.setattr(planner._Lowering, "walk", during_lowering(planner._Lowering.walk))
    patch.setattr(planner, "check_plan", during_lowering(planner.check_plan))


@pytest.fixture(scope="module")
def seen() -> _Seen:
    out = _Seen()
    graph = from_program(archive.load(GRAPH, weights=False).program)
    with pytest.MonkeyPatch.context() as patch:
        _watch(patch, out)
        made: list[Any] = []
        relayouts = planner.Relayouts
        patch.setattr(planner, "Relayouts", lambda *a: made.append(relayouts(*a)) or made[-1])
        covered = planner.plan(graph)
        memory = allocate(covered)
        findings.annotate(memory.tables, Hardware())
        report.render(covered, tables=memory.tables, memory=memory)
    out.placed = [p.storage for p in covered.placed.values()]
    out.weights = {None} | {
        n for n, v in covered.graph.values.items() if v.kind in ("param", "const")
    }
    parts = [part for r in made for key in r._known for part in key]
    while parts:
        part = parts.pop()
        if isinstance(part, tuple):
            parts += part
        elif isinstance(part, bytes):
            out.keys.append(part)
    return out


def test_a_table_hook_runs_once_a_case(seen: _Seen) -> None:
    assert seen.hooks
    assert len(seen.hooks) == len(set(seen.hooks))


def test_a_program_is_parsed_at_most_twice(seen: _Seen) -> None:
    """Once for its words, once for the hardware's refusal."""
    assert seen.parsed
    assert len(seen.parsed) <= 2 * len(set(seen.parsed))


def _held_once(rows: list[Any]) -> bool:
    """Whether equal arrays of ``rows`` are one array."""
    return len({id(r) for r in rows}) == len({(r.shape, r.tobytes()) for r in rows})


def test_the_plan_holds_equal_storages_once(seen: _Seen) -> None:
    assert seen.placed
    assert _held_once(seen.placed)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = (nn.Conv2d(8, 8, 3, padding=1) for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(nn.functional.silu(self.a(x)))


def test_select_offers_equal_storages_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each variant select builds keeps the rows it was offered."""
    offered: list[Any] = []
    stored_as = elementwise.stored_as

    def recorded(graph: Any, match: Any, wanted: Any) -> Any:
        offered.append(wanted)
        return stored_as(graph, match, wanted)

    monkeypatch.setattr(elementwise, "stored_as", recorded)
    blocks = nn.Sequential(_Block(), _Block()).eval()
    planner.plan(capture(blocks, (torch.randn(1, 8, 16, 16),)))
    assert len(offered) > len({(r.shape, r.tobytes()) for r in offered})  # there is a repeat
    assert _held_once(offered)


def test_lowering_builds_no_rows_for_a_weight(seen: _Seen) -> None:
    """A weight's rows are only counted."""
    assert seen.built
    assert [v for v in seen.built if v in seen.weights] == []


def test_a_relayout_key_holds_no_storage(seen: _Seen) -> None:
    assert seen.keys
    assert max(map(len, seen.keys)) <= 32  # a digest
