"""gemm_tm_blocked: its cycle count, its programs, and the weight passes it is for:
one a token block, where gemm_tm takes one a token."""

from __future__ import annotations

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import PlanError, plan_case
from ipu_harness.registry import default_registry
from ipu_harness.tables import declared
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


def test_one_program_a_seed_and_activation(kernel, cases):
    """Every shape is a CR; only the seed and the activation render another program."""
    cache = AssemblyCache()
    kinds = set()
    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        assemble(plan, cache)
        kinds.add((plan.params["has_bias"], plan.params["has_residual"], plan.params["act_out"]))
    assert cache.assembled == len(kinds)


#: SmolVLA's linears at their real token counts: (tokens, in, out), weight passes.
LINEARS = {
    (1024, 768, 3072): 13,
    (1024, 3072, 768): 13,
    (1024, 768, 768): 4,
    (241, 2560, 960): 3,
    (50, 720, 2048): 1,
}


@pytest.mark.parametrize("size", LINEARS)
def test_the_weights_are_read_once_a_token_block(kernel, size):
    tokens, inp, out = size
    asked = {"tokens": tokens, "in_features": inp, "out_features": out}
    w = declared(plan_case(kernel, asked, FP32))["w"]
    assert w.repetitions == LINEARS[size]
    assert w.jump_back < 2048  # three banks


@pytest.mark.parametrize("size", LINEARS)
def test_it_is_as_fast_as_gemm_tm(kernel, size):
    """Within 0.1%: gemm_tm's words a token against a sum's row a further input block."""
    tokens, inp, out = size
    asked = {"tokens": tokens, "in_features": inp, "out_features": out}
    base = default_registry().kernel("gemm_tm")
    mine = cycle_formula(kernel)(plan_case(kernel, asked, FP32).params)
    theirs = cycle_formula(base)(plan_case(base, asked, FP32).params)
    assert mine <= 1.001 * theirs


def test_a_query_both_accept_routes_to_gemm_tm():
    verdict = default_registry().resolve(
        "linear_tm", **{"tokens": 4, "in_features": 128, "out_features": 128}
    )
    assert verdict.kernel_name == "gemm_tm", verdict.reason
    assert "gemm_tm_blocked" in verdict.alternatives


def test_a_last_input_tile_of_one_lane_is_refused(kernel):
    with pytest.raises(PlanError):
        plan_case(kernel, {"tokens": 2, "in_features": 129, "out_features": 8}, FP32)
