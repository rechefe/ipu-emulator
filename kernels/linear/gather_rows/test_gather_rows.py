"""gather_rows: its cycle model, the VLA embedding cost, and the one-binary
rule (the golden comparison checks every row EXACT)."""

from __future__ import annotations

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
PER_CALL = 15


def expected_cycles(p):
    """The header's count: 3 + count (ct + 1); scatter-add 4 + count (2 ct + 1)."""
    ct = -(-p["dim"] // LANES)
    if p.get("scatter") and p.get("accumulate"):
        return 4 + p["count"] * (2 * ct + 1)
    return 3 + p["count"] * (ct + 1)


def embedding_cost(tokens, dim):
    """(calls, cycles) to gather ``tokens`` rows of width ``dim``, 15 a call."""
    calls = -(-tokens // PER_CALL)
    cycles = sum(
        expected_cycles({"dim": dim, "count": min(PER_CALL, tokens - c * PER_CALL)})
        for c in range(calls)
    )
    return calls, cycles


@pytest.mark.parametrize(
    "name", ["default", "widths", "full", "wide_ids", "scatter", "scatter_add", "scatter_full"]
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


def test_the_vla_embeddings():
    """50 tokens: SmolVLA (D 960, ct 8) and OpenVLA (D 4096, ct 32), 4 calls
    each; one word a 128-lane load / store pair, + 1 an index, + 3 a call."""
    assert embedding_cost(50, 960) == (4, 462)
    assert embedding_cost(50, 4096) == (4, 1662)
    assert 1662 / (50 * 32) < 1.04


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
