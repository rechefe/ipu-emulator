"""RMSNorm outputs a broken kernel could not produce, its cycles, and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is itself trivial on the data; these checks fail a constant
output, a pass-through of x and an output whose RMS over the channels, once
the weight is undone, is not 1 per token. They also check that every case
renders the same program (the shapes reach it only through CRs), and pin
the header's cycle formula and MULT occupancy against the emulator.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def check_not_degenerate(actual, x, weight, eps):
    """Raise AssertionError unless ``actual`` (``[channels, tokens]``) is an
    RMSNorm of ``x`` over the channels (axis 0)."""
    if not actual.std() > 0.1:
        raise AssertionError("output is (near) constant -- degenerate result")
    unweighted = actual / weight[:, None]
    ms = (x.astype(np.float64) ** 2).mean(axis=0)
    expected_rms = np.sqrt(ms / (ms + eps))  # 1 for eps << mean square
    np.testing.assert_allclose(
        np.sqrt((unweighted.astype(np.float64) ** 2).mean(axis=0)),
        expected_rms,
        rtol=1e-3,
        err_msg="y / w does not have unit RMS over the channels",
    )
    if np.allclose(actual, x, rtol=1e-2, atol=1e-2):
        raise AssertionError("output equals the input -- the kernel is a pass-through")


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


@pytest.mark.parametrize("name", ["default", "expert", "openvla"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins["weight"], plan.params["eps"])


def test_the_guard_fails_on_a_pass_through_and_a_constant(kernel, cases):
    _, plan, ins = _case(kernel, cases, "default")
    x, w, eps = ins["x"], ins["weight"], plan.params["eps"]
    with pytest.raises(AssertionError):
        check_not_degenerate(x * w[:, None], x, w, eps)  # not normalized
    with pytest.raises(AssertionError):
        check_not_degenerate(np.full_like(x, 2.0), x, w, eps)


def expected_cycles(channels, tokens):
    """The header's count, derived from the program's words (rmsnorm.asm,
    SCHEDULE): 3 words a channel row a tile (the MULT floor), 7 a tile, 2 a
    further 128-channel weight block, 1 more into the last one, 4 in all."""
    tiles = -(-tokens // 128)
    blocks = -(-channels // 128)
    return 4 + tiles * (3 * channels + 7 + 2 * (blocks - 1) + (blocks > 1))


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        v = case.values
        want = expected_cycles(v["channels"], v["tokens"])
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize("name", ["default", "expert", "openvla"])
def test_mult_is_busy_over_99_percent(kernel, cases, run_case, name):
    """The header's "MULT busy 99.1-99.4%": the words with a MULT op over all."""
    (case,) = [c for c in cases if c.name == name]
    stats = run_case(case, FP32).stats
    assert 0.990 <= stats.mult_active_cycles / stats.cycles <= 0.995, name


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
