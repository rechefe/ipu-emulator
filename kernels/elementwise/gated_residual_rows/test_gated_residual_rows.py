"""gated_residual_rows: an output a broken kernel could not produce, the
cycle count, one binary, and the run in place over the residual stream."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_harness.runner import RunOptions, run_kernel
from ipu_harness.tables import declared
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
ROW_BYTES = 512


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def test_the_output_is_the_gated_residual(kernel, cases, run_case):
    case, _, ins = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    out = np.asarray(result.outputs["out"], dtype=np.float64)
    y, r, g = (np.asarray(ins[n], dtype=np.float64) for n in ("y", "r", "gate"))
    np.testing.assert_allclose(out, r + y * g, rtol=1e-6, atol=1e-7)
    for wrong in (r, r + y, y * g, r * g + y):
        assert not np.allclose(out, wrong, atol=1e-2)


def test_act_relu_is_resnets_block_exit(kernel, cases, run_case):
    """act = 1, gate = 1: relu(r + y), the same count as act = 0."""
    for name in ("resnet_exit", "resnet_wide"):
        case, _, ins = _case(kernel, cases, name)
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        out = np.asarray(result.outputs["out"], dtype=np.float64)
        y, r = (np.asarray(ins[n], dtype=np.float64) for n in ("y", "r"))
        np.testing.assert_allclose(out, np.maximum(r + y, 0.0), rtol=1e-6, atol=1e-7)
        assert not np.allclose(out, r + y, atol=1e-2)


def test_cycles_follow_the_formula(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        assert result.cycles == formula(case.values), case.name


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


def test_it_runs_in_place_over_the_residual_stream(kernel, cases):
    """out's CR rebound to r's table: r becomes r + gate * y where it is."""
    (case,) = [c for c in cases if c.name == "shapes[tokens=7,features=300]"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    ins = inputs_for(case, plan).tensors
    got = {}

    def execute(context):
        model, region = context.model, context.placement.regions["r"]
        cr = {name: int(register[2:]) for name, register in kernel.abi.items()}
        model.write_register("cr", model.read_register("cr", cr["r"]), cr["out"])
        model.run(context.cycle_limit)
        raw = model.read_xmem(region.base_row * ROW_BYTES, region.rows * ROW_BYTES)
        got["r"] = np.frombuffer(raw, dtype="<f4").reshape(7, 3 * LANES)[:, :300]

    run_kernel(kernel, case, FP32, RunOptions(executor=execute))
    y, r, g = (np.asarray(ins[n], dtype=np.float64) for n in ("y", "r", "gate"))
    np.testing.assert_allclose(got["r"], r + y * g, rtol=1e-6, atol=1e-7)


def test_a_large_map_is_walked_once(kernel):
    """SigLIP-B's position embedding, 6 tiles: blocks of 2048 rows, not a pass a tile."""
    found = declared(plan_case(kernel, {"tokens": 1024, "features": 768}, FP32))
    for name in ("y", "r", "out"):
        table = found[name]
        once = [b for b, n in ((table.jump_back, table.repetitions), *table.wider) if n == 1]
        assert min(once) < 2048, name  # three banks
