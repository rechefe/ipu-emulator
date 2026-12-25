"""What bounds a step: DRAM rows by the window a table's banks hold, and the
time they take at the assumed rate."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

from ipu_compiler.bound import bounds, options
from ipu_compiler.capture import capture
from ipu_compiler.memory import (
    Hardware,
    StepTables,
    Table,
    _case_tables,
    _loads,
    _more_banks,
    _traffic,
    _windows_of_both,
    bank_scan,
    in_place_of,
    own_banks,
)
from ipu_compiler.planner import Plan, plan
from ipu_compiler.report import render
from ipu_harness.params import plan_case
from ipu_harness.registry import default_registry
from ipu_isa.formats import ElementFormat

warnings.filterwarnings("ignore")


def _plan(module: nn.Module, *shape: int) -> Plan:
    torch.manual_seed(0)
    return plan(capture(module.eval(), (torch.randn(*shape),)))


@pytest.fixture(scope="module")
def conv() -> Plan:
    """A 7x7 convolution over a 64 x 64 image: 4096 rows, 4 banks."""
    return _plan(nn.Conv2d(3, 64, 7, stride=2, padding=3), 1, 3, 64, 64)


@pytest.fixture(scope="module")
def linear() -> Plan:
    """One token through a Linear: each weight row used once."""
    return _plan(nn.Linear(512, 512, bias=False), 1, 512)


def _input(tables: list[StepTables]) -> Table:
    return next(t for st in tables for t in st.tables if t.source == "model_input")


def test_the_default_rate_is_the_papers():
    assert Hardware().dram_rate == pytest.approx(256 / 1.5)


def test_a_sliding_window_reads_its_image_once(conv):
    """Not once an output pixel: a window of the seven image rows is kept."""
    x = _input(bank_scan(conv))
    assert x.rows == 64 * 64 and x.repetitions == 32 * 32
    assert x.loads == 1 and x.dram_reads == x.rows


def test_fewer_banks_fetch_more_often():
    hw = Hardware()
    t = Table("x", "CR2", "read_only", 50176, 0, 12544, 0, False, "model_input", wider=((1349, 1),))
    assert [_loads(t, banks, hw) for banks in (2, 3, 49)] == [12544, 1, 1]


def test_two_walks_of_one_table():
    a, b = ((0, 8), (1000, 2)), ((0, 3), (5000, 1))
    assert _windows_of_both(a, b, again=False) == ((0, 8), (1000, 3), (5000, 2))
    assert _windows_of_both(a, b, again=True) == ((0, 11), (1000, 5), (5000, 3))


def test_weights_used_once_are_bound_by_a_slow_dram(linear):
    """A matrix-vector product reads about a row a cycle."""
    (fast,) = bounds(bank_scan(linear), Hardware())
    assert fast.needs is not None and 100 < fast.needs < 256 / 1.5
    assert fast.by == "compute"
    slow = Hardware(dram_gbs=64)
    (step,) = bounds(bank_scan(linear, slow), slow)
    assert step.by == "memory" and step.cycles == step.memory
    assert step.memory == pytest.approx(step.dram_bytes / (64 / 1.5))
    assert not step.skips


def test_a_runs_cycles_replace_the_predicted(linear):
    (step,) = bounds(bank_scan(linear), Hardware(), measured={0: 1})
    assert step.compute == 1 and step.by == "memory"


def test_the_report_says_what_bounds_each_step(linear):
    hw = Hardware(dram_gbs=64)
    text = render(linear, tables=bank_scan(linear, hw), hw=hw)
    assert "memory bound: 1 of 1 steps" in text
    assert "charged rows the kernel skips" not in text


def test_rows_past_one_a_cycle_are_marked_an_upper_bound(linear):
    """A step of 100 cycles reads 100 rows at most, whatever its tables are charged."""
    hw = Hardware()
    (step,) = bounds(bank_scan(linear), hw, measured={0: 100})
    assert step.skips and step.by == "memory"
    assert step.least == pytest.approx((100 + step.step.dram_writes) * hw.row_bytes / hw.dram_rate)


def test_an_output_written_in_passes_is_drained_in_each():
    hw = Hardware()
    t = Table("y", "CR6", "write_only", 8192, 0, 33, 0, False, "output", wider=((1500, 1),))
    t.banks = 2
    _traffic(t, hw)
    assert (t.dram_reads, t.dram_writes) == (0, 33 * 8192)
    assert _more_banks(t, hw) == [(3, 32 * 8192), (8, 32 * 8192)]
    t.banks = 3
    _traffic(t, hw)
    assert t.dram_writes == 8192


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_a_rate_that_is_none_is_refused(rate):
    with pytest.raises(ValueError, match="dram_gbs"):
        Hardware(dram_gbs=rate)
    with pytest.raises(ValueError, match="clock_ghz"):
        Hardware(clock_ghz=rate)


@pytest.fixture(scope="module")
def choosy() -> Plan:
    """Two convolutions with several kernels each, one feeding the other."""
    net = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 128, 1))
    return _plan(net, 1, 64, 32, 32)


def test_a_step_with_several_kernels_prices_each(choosy):
    hw = Hardware()
    tables = bank_scan(choosy, hw)
    found = [options(st, hw) for st in tables if st.step.choices]
    assert found
    for st, opts in zip((t for t in tables if t.step.choices), found, strict=True):
        runs, *others = opts
        assert runs.choice.chosen and others and not any(o.choice.chosen for o in others)
        assert runs.choice.kernel == st.step.kernel
        assert runs.bound == bounds([st], hw)[0]


def test_the_step_that_runs_swapped_for_itself_costs_the_same(choosy):
    hw = Hardware()
    for st in bank_scan(choosy, hw):
        for c in st.step.choices:
            if c.chosen:
                again = in_place_of(st, c, hw)
                assert (again.dram_reads, again.dram_writes) == (st.dram_reads, st.dram_writes)


def test_a_price_is_what_the_layout_pass_weighs(choosy):
    """No choice that runs beats the one chosen on compute and conversions."""
    for step in choosy.steps:
        cost = {c.chosen: c.predicted + c.conversion for c in step.choices if c.predicted}
        assert not cost or cost[True] <= min(
            c.predicted + c.conversion for c in step.choices if c.predicted and not c.host_rows
        )


def test_the_report_counts_the_choices_and_lists_them_when_asked(choosy):
    hw = Hardware()
    tables = bank_scan(choosy, hw)
    short = render(choosy, tables=tables, hw=hw)
    full = render(choosy, tables=tables, hw=hw, choices=True)
    assert "== Choices" in short and len(full) > len(short)
    other = next(c.kernel for s in choosy.steps for c in s.choices if not c.chosen)
    assert other in full[full.index("== Choices") :]


def test_slow_dram_makes_the_kernel_that_moves_less_the_faster(choosy):
    """At a rate that bounds every kernel, the report names one that moves fewer rows."""
    hw = Hardware(dram_gbs=0.05)
    tables = bank_scan(choosy, hw)
    ahead = {
        o.choice.kernel
        for st in tables
        for runs, *others in [options(st, hw) or [None]]
        for o in others
        if o.runs and o.cycles is not None and o.cycles < runs.cycles
    }
    text = render(choosy, tables=tables, hw=hw)
    assert ahead and "at 0 an alternative" not in text
    assert any(line.startswith("   < ") for line in text.splitlines())


def _moved(covered: Plan) -> int:
    return sum(st.dram_reads + st.dram_writes for st in bank_scan(covered))


def test_with_dram_counted_a_slightly_slower_choice_that_moves_less_runs():
    """SmolVLA's 2560 -> 960 over 241 tokens: the fastest choice by cycles
    reads the weights once a token, others within 0.1% a few times."""
    graph = capture(nn.Linear(2560, 960, bias=False).eval(), (torch.randn(1, 241, 2560),))
    by_cycles, by_time = plan(graph, dram=False), plan(graph)
    assert _moved(by_time) * 20 < _moved(by_cycles)
    (fast,), (light,) = by_cycles.steps, by_time.steps
    took = [next(c.predicted for c in s.choices if c.chosen) for s in (fast, light)]
    assert took[0] < took[1] < 1.001 * took[0]


def test_a_kernel_the_banks_cannot_hold_gives_way_to_one_they_can():
    graph = capture(nn.Linear(2560, 960, bias=False).eval(), (torch.randn(1, 241, 2560),))
    (step,) = plan(graph).steps
    assert step.manifest.name == "gemm_tm"
    tight = Hardware(banks=own_banks(step.case, Hardware()) - 1)
    (other,) = plan(graph, hw=tight).steps
    assert other.manifest.name == "gemm_tm_blocked"
    assert own_banks(other.case, tight) <= tight.banks


def test_a_scratch_the_case_does_not_touch_takes_no_bank():
    """attn_scores_hd's scaled queries, there for a softcap only."""
    kernel = default_registry().kernel("attn_scores_hd")
    asked = {"heads": 2, "kv_heads": 2, "head_dim": 64, "lq": 4, "lk": 4}
    case = plan_case(kernel, asked, ElementFormat.FP32)
    assert "qs" in case.shapes
    assert "qs" not in [t.tensor for t in _case_tables([case])]
