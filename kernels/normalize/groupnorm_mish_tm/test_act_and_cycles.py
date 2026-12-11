"""groupnorm_mish_tm's activation select and its cycles.

* one binary for every case (act and film are CR12 halves, not Jinja);
* the act dispatch adds no word: every act runs the same cycles;
* the cycles grow by exactly 4 words a row (6 with film) per tile, the P1
  stats' 2 plus E's 2 (4), so a long map (H * W rows) costs what the formula
  says without running it;
* DP3's shapes keep their cycles (the kernel.toml [benchmark] table);
* with no activation, each group of (y - beta) / gamma has mean 0 and
  variance 1 (GroupNorm itself, not a guess that passes the golden);
* T * tiles past 262144 rows is refused, and the largest that fits is not.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32

#: DP3's shapes, measured before the act select (groupnorm_mish_tm.asm CYCLES).
DP3_CYCLES = {
    "default": 512,
    "default_plain": 377,
    "dp3_t8[film=false]": 397,
    "dp3_t8[film=true]": 536,
    "dp3[channels=2048,film=false]": 469,
    "dp3[channels=2048,film=true]": 616,
    "widest[film=false]": 869,
}


def _by_name(cases, prefix):
    return {c.name: c for c in cases if c.name == prefix or c.name.startswith(prefix + "[")}


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


def test_every_act_runs_the_same_cycles(kernel, cases, run_case):
    seen = {}
    for case in _by_name(cases, "acts").values():
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        seen.setdefault(case.values["film"], set()).add(result.cycles)
    assert sorted(seen) == [False, True]
    assert all(len(c) == 1 for c in seen.values()), seen


def test_cycles_grow_by_four_words_a_row_six_with_film(kernel, cases, run_case):
    got = {}
    for case in _by_name(cases, "slope").values():
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        got[case.values["T"], case.values["film"]] = result.cycles
    tiles = 2  # 200 channels
    assert got[11, False] - got[10, False] == 4 * tiles
    assert got[11, True] - got[10, True] == 6 * tiles


def test_dp3_shapes_keep_their_cycles(kernel, cases, run_case):
    named = {c.name: c for c in cases}
    for name, cycles in DP3_CYCLES.items():
        result = run_case(named[name], FP32)
        assert result.passed, result.describe()
        assert result.cycles == cycles, (name, result.cycles)


def test_no_act_gives_unit_groups(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "acts[act=0,film=false]"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    ins = inputs_for(case, plan).tensors
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    n = (y - ins["beta"][None, :]) / ins["gamma"][None, :]
    cpg = plan.params["channels"] // plan.params["groups"]
    for g in range(plan.params["groups"]):
        block = n[:, g * cpg : (g + 1) * cpg]
        assert abs(block.mean()) < 1e-4 and abs(block.var() - 1.0) < 1e-3, g


def _shape(channels, t):
    return {"channels": channels, "T": t, "groups": 1, "act": 1}


@pytest.mark.parametrize(("channels", "t"), [(1152, 29128), (4096, 8193)])
def test_more_than_2_18_rows_is_refused(kernel, channels, t):
    with pytest.raises(PlanError, match="fits"):
        plan_case(kernel, _shape(channels, t), FP32)


@pytest.mark.parametrize(("channels", "t"), [(1152, 29127), (4096, 8192), (1024, 32767)])
def test_up_to_2_18_rows_is_accepted(kernel, channels, t):
    plan_case(kernel, _shape(channels, t), FP32)
