"""splice_lanes: the cycle count of cycles.py, and one program for tokens of as many rows."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness import runner
from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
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


@pytest.mark.parametrize("held", [np.nan, np.inf])
@pytest.mark.parametrize(
    ("c_a", "start", "take", "c_b"),
    [(105, 82, 23, 427), (310, 148, 43, 80), (405, 34, 67, 119), (300, 100, 200, 300)],
)
def test_what_r_cyclic_held_before_reaches_no_output(  # noqa: PLR0913 -- a shape and what it held
    kernel, monkeypatch, held, c_a, start, take, c_b
):
    """A window may reach a slot the first token has not loaded: NaN * 0 is NaN."""
    start_kernel = runner.start_kernel

    def start_with(model, *args, **options):
        start_kernel(model, *args, **options)
        bank = "r_cyclic_wide_debug"
        lanes = len(model.read_register(bank)) // 4
        model.write_register(bank, np.full(lanes, held, "<f4").tobytes())

    monkeypatch.setattr(runner, "start_kernel", start_with)
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((3, c_a)), rng.standard_normal((3, c_b))
    params = {"rows": 3, "c_a": c_a, "start": start, "take": take, "c_b": c_b, "join": True}
    y = Chain(FP32).run(kernel, params, {"a": a, "b": b}).result.outputs["y"]
    want = np.concatenate([a[:, start : start + take], b], axis=1)
    np.testing.assert_array_equal(y, want.astype(np.float32))
