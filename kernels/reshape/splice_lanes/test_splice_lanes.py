"""splice_lanes: the cycle count of cycles.py, and one program for tokens of as many rows."""

from __future__ import annotations

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_are_a_token_s_words(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == formula(p), case.name


def test_the_offsets_and_the_tokens_are_not_the_program_s(kernel, cases):
    case = next(c for c in cases if c.decl.name == "default")
    cache = AssemblyCache()
    for rows, features, c_b in ((256, 32, 32), (7, 100, 20), (1, 1, 127)):
        values = {**case.values, "rows": rows, "c_a": features, "take": features, "c_b": c_b}
        assemble(plan_case(kernel, values, FP32, case=case.decl), cache)
    assert cache.assembled == 1
