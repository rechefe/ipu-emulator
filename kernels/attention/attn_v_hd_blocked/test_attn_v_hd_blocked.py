"""attn_v_hd_blocked: its cycle count, its two programs, and the staging it is for:
one O tile's heads, where attn_v_hd stages every head."""

from __future__ import annotations

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import PlanError, plan_case
from ipu_harness.registry import default_registry
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_follow_the_formula(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        if case.decl.tier == "nightly":
            continue
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        assert result.cycles == formula(plan.params), case.name


def test_one_program_a_128_or_256_head(kernel, cases):
    """Every shape is a CR; a 256 head (two virtual heads) steps V^T its own way."""
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 2


@pytest.mark.parametrize(
    ("heads", "head_dim", "queries"), [(12, 64, 1024), (15, 64, 241), (8, 256, 816)]
)
def test_it_stages_one_tile_in_fewer_cycles(kernel, heads, head_dim, queries):
    asked = {"heads": heads, "kv_heads": heads, "head_dim": head_dim, "lq": queries, "lk": queries}
    base = default_registry().kernel("attn_v_hd")
    mine, theirs = (plan_case(k, asked, FP32) for k in (kernel, base))
    assert mine.shapes["st"][0] == max(1, 128 // head_dim) * queries + 1
    assert theirs.shapes["st"][0] == heads * max(1, head_dim // 128) * queries + 1
    assert cycle_formula(kernel)(mine.params) < cycle_formula(base)(theirs.params)


def test_a_query_both_accept_routes_to_attn_v_hd():
    verdict = default_registry().resolve(
        "attn_v_hd", **{"heads": 2, "kv_heads": 2, "head_dim": 64, "lq": 4, "lk": 4}
    )
    assert verdict.kernel_name == "attn_v_hd", verdict.reason
    assert "attn_v_hd_blocked" in verdict.alternatives


def test_heads_that_straddle_a_tile_are_refused(kernel):
    asked = {"heads": 16, "kv_heads": 16, "head_dim": 72, "lq": 4, "lk": 4}
    with pytest.raises(PlanError):
        plan_case(kernel, asked, FP32)
