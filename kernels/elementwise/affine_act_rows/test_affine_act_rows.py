"""affine_act_rows: the pinned cycle count, a program an activation, the lanes
past the features, the run in place, and an output a broken kernel could not
produce."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_harness.runner import RunOptions, run_kernel
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
ROW_BYTES = 512


def test_cycles(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        assert result.cycles == formula(case.values), case.name


def test_an_activation_and_a_shift_are_a_program_each(kernel, cases):
    cache, kinds = AssemblyCache(), set()
    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        assemble(plan, cache)
        kinds.add((plan.params["act"], plan.params["shift"]))
    assert cache.assembled == len(kinds)


def test_each_group_has_its_own_scale_and_shift(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    ins = {n: np.asarray(a, dtype=np.float64) for n, a in inputs_for(case, plan).tensors.items()}
    result = run_case(case, FP32)
    out = np.asarray(result.outputs["out"], dtype=np.float64)
    group = np.repeat([0, 1], case.values["tokens"])
    np.testing.assert_allclose(out, ins["x"] * ins["s"][group] + ins["c"][group], atol=1e-6)
    for wrong in (ins["x"] * ins["s"][0] + ins["c"][0], ins["x"] * ins["s"][group]):
        assert not np.allclose(out, wrong, atol=1e-2)


def _raw(kernel, case, region, *, in_place=False):
    """``region``'s rows after a run, lanes past the features and all."""
    got = {}

    def execute(context):
        model, at = context.model, context.placement.regions[region]
        if in_place:
            cr = {name: int(register[2:]) for name, register in kernel.abi.items()}
            model.write_register("cr", model.read_register("cr", cr["x"]), cr["out"])
        model.run(context.cycle_limit)
        raw = model.read_xmem(at.base_row * ROW_BYTES, at.rows * ROW_BYTES)
        got["rows"] = np.frombuffer(raw, dtype="<f4").reshape(at.rows, LANES)

    run_kernel(kernel, case, FP32, RunOptions(executor=execute))
    return got["rows"]


def test_the_lanes_past_the_features_are_zero(kernel, cases):
    """sigmoid(0) is 1/2: a store of every lane would leave it there."""
    (case,) = [c for c in cases if c.name == "acts[act=3,shift=true]"]
    rows = _raw(kernel, case, "out")
    assert (rows[1::2, 200 - LANES :] == 0).all() and (rows[1::2, : 200 - LANES] != 0).all()


def test_it_runs_in_place_over_x(kernel, cases):
    (case,) = [c for c in cases if c.name == "acts[act=11,shift=true]"]
    np.testing.assert_array_equal(_raw(kernel, case, "x", in_place=True), _raw(kernel, case, "out"))
