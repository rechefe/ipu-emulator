"""A KV cache's rows: its home in DRAM, held in the banks or streamed, and the
checks that nothing else takes them."""

from __future__ import annotations

import functools
import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
from decode import D, build

from ipu_compiler.allocate import AllocationError, allocate, verify_persistent
from ipu_compiler.capture import capture
from ipu_compiler.execute import Session
from ipu_compiler.memory import Hardware, held_caches
from ipu_compiler.planner import Plan, plan
from ipu_compiler.positions import Position, PositionError
from ipu_compiler.report import render
from ipu_compiler.verify import VerifyError, check_plan

warnings.filterwarnings("ignore")


@functools.cache
def covered(name: str, max_len: int, n: int = 1) -> Plan:
    model = build(name, max_len)
    given = [] if model.buffered else model.initial_caches()
    return plan(capture(model, (torch.zeros(1, n, D), model.position(0, n), *given)))


def outputs(p: Plan, name: str, hw: Hardware, positions: tuple[int, ...]) -> list[np.ndarray]:
    """Every output and cache of a decode through ``positions`` on ``hw``."""
    model = build(name, 100)
    session = Session(p, memory=allocate(p, hw=hw))
    caches, found = model.initial_caches(), []
    gen = torch.Generator().manual_seed(4)
    for at in positions:
        run = session.run([torch.randn(1, 1, D, generator=gen), model.position(at), *caches])
        assert run.passed, [s.detail for s in run.steps if not s.passed]
        found += run.outputs
        caches = [None] * len(caches)
    return found + [session.state(c).numpy() for c in model.cache_names]


def test_the_same_numbers_held_streamed_or_some_of_each():
    p = covered("four_layers", 100)
    default, small, none = Hardware(), Hardware(banks=12), Hardware(handover=False)
    held = [len(held_caches(p, allocate(p, hw=hw).tables)) for hw in (default, small, none)]
    assert held[0] == 8
    assert 0 < held[1] < 8
    assert held[2] == 0
    first, *others = [outputs(p, "four_layers", hw, (0, 1, 99)) for hw in (default, small, none)]
    for other in others:
        assert all(np.array_equal(a, b) for a, b in zip(first, other, strict=True))


def test_a_streamed_cache_moves_its_rows_and_has_an_id_only_where_it_is_used():
    p = covered("llama", 100)
    memory = allocate(p, hw=Hardware(handover=False))
    assert memory.table_ids == {}
    for buffer, rows in ((b, p.buffers[b]) for b in p.persistent):
        used = [t for st in memory.tables for t in st.tables if t.buffer == buffer]
        assert {t.kind for t in used} == {"read_write", "read_only"}
        (append,) = [t for t in used if t.kind == "read_write"]
        assert append.dram_reads == append.dram_writes >= rows
    text = render(p, memory=memory, tables=memory.tables)
    assert "streamed" in text
    assert "held in the banks" not in text


def test_a_held_cache_takes_its_banks_and_its_id_at_every_step():
    p = covered("llama", 100)
    memory = allocate(p)
    assert sorted(memory.table_ids.values()) == [14, 15]
    assert all(st.held_banks >= 2 and st.banks <= 16 and st.ids <= 16 for st in memory.tables)
    assert not [t for st in memory.tables for t in st.tables
                if t.buffer in p.persistent and t.dram_reads + t.dram_writes]  # fmt: skip


def test_a_step_larger_than_the_banks_says_what_it_needs():
    with pytest.raises(AllocationError, match=r"needs \d+ banks > 2 .*: \d+ rows of 2048"):
        allocate(covered("llama", 100), hw=Hardware(banks=2))


def test_a_caches_home_does_not_depend_on_the_tokens_of_a_call():
    one, eight = covered("two_layers", 100), covered("two_layers", 100, 8)
    a, b = allocate(one), allocate(eight)
    assert len(one.persistent) == 4
    assert {c: a.base[c] for c in one.persistent} == {c: b.base[c] for c in eight.persistent}


def test_verify_finds_rows_or_an_id_taken_from_a_cache():
    p = covered("llama", 100)
    memory = allocate(p)
    first, second = p.persistent
    other = next(b for b in p.buffers if b not in p.persistent)
    with pytest.raises(AllocationError, match="takes rows of the cache"):
        verify_persistent(p, replace(memory, base=memory.base | {other: memory.base[first]}))
    with pytest.raises(AllocationError, match="have not a table ID each"):
        verify_persistent(p, replace(memory, table_ids={first: 15, second: 15}))
    with pytest.raises(AllocationError, match="is no free ID"):
        verify_persistent(p, replace(memory, table_ids={first: 15, second: 16}))


def test_verify_finds_a_cache_no_step_writes():
    p = covered("llama", 100)
    named = dict(p.persistent) | {next(iter(p.persistent)): "x"}
    with pytest.raises(VerifyError):
        check_plan(replace(p, persistent=named))


def test_a_position_is_the_first_of_places_in_a_row():
    at = Position("pos", 3, 10)
    assert at.last == 7
    assert at.first(torch.tensor([7, 8, 9])) == 7
    for places in ([8, 9, 10], [-1, 0, 1], [1, 3, 4], [3, 2, 1]):
        with pytest.raises(PositionError):
            at.first(torch.tensor(places))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
