"""gemv_act outputs a broken kernel could not produce, its cycle model, the
one-binary rule and the host packing helpers.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, missing an activation, or missing a part of the
sum (the last input tile, the first). The cycle test pins the measured count
to the header's formula, so a pipeline regression (a bubble per MAC, a lost
prefetch) fails even when the values are right.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"gemv_act_{name}", Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pack = _load("pack")


def _tiles(n):
    return -(-n // LANES)


def _mish(v):
    return v * np.tanh(np.logaddexp(0.0, v))


ACTS = {0: lambda v: v, 1: lambda v: np.maximum(v, 0.0), 2: _mish}


def linear(x, w, b, act_in, act_out):
    """float64 ``act_out(act_in(x) @ w.T + b)``."""
    x, w, b = (np.asarray(a, dtype=np.float64) for a in (x, w, b))
    return ACTS[act_out](ACTS[act_in](x) @ w.T + b)


def check_not_degenerate(actual, x, w, b, act_in, act_out):
    """Raise AssertionError unless ``actual`` is the whole activated linear."""
    if not actual.std() > 0.02:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, ACTS[act_out](np.broadcast_to(b, actual.shape)), atol=1e-3):
        raise AssertionError("output is the bias alone")
    near = {"rtol": 1e-4, "atol": 1e-4}
    for other_in, other_out in ((0, act_out), (act_in, 0)):
        if (other_in, other_out) != (act_in, act_out) and np.allclose(
            actual, linear(x, w, b, other_in, other_out), **near
        ):
            raise AssertionError(f"an activation is missing: matches act {other_in}/{other_out}")
    inp = x.shape[1]
    if inp > 1:
        for keep in (slice(0, inp - 1), slice(1, inp)):  # drop the last / the first feature
            part = np.zeros_like(w)
            part[:, keep] = w[:, keep]
            if np.allclose(actual, linear(x, part, b, act_in, act_out), **near):
                raise AssertionError(f"output misses a feature of the sum ({keep})")
    np.testing.assert_allclose(actual, linear(x, w, b, act_in, act_out), **near)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def expected_cycles(batch, inp, out, act_in, act_out):
    """The header's count: dispatch and the act_in pass, per batch row the
    restart and per output tile in + ct_in + 1, the last restart word, HALT."""
    ct_in, ct_out = _tiles(inp), _tiles(out)
    return (
        6
        + 2 * (act_in > 0)
        + 2 * batch * ct_in
        + (act_out > 0)
        + (act_out == 2)
        + batch * (2 + ct_out * (inp + ct_in + 1))
    )


@pytest.mark.parametrize(
    "name",
    ["default", "step_encoder_1", "state_mlp_1", "acts[act_in=2,act_out=2]", "long"],
)
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins["w"], ins["b"], p["act_in"], p["act_out"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, plan, ins = _case(kernel, cases, "acts[act_in=2,act_out=2]")
    x, w, b = ins["x"], ins["w"], ins["b"]
    good = linear(x, w, b, 2, 2)
    check_not_degenerate(good, x, w, b, 2, 2)
    head = w.copy()
    head[:, -1] = 0.0
    for bad in (
        np.full_like(good, 0.3),
        _mish(np.broadcast_to(b, good.shape)),
        linear(x, w, b, 0, 2),
        linear(x, w, b, 2, 0),
        linear(x, head, b, 2, 2),
    ):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b, 2, 2)


def test_relu_zeroes_exactly_the_negative_pre_activations(kernel, cases, run_case):
    case, plan, ins = _case(kernel, cases, "state_mlp_1")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"])
    pre = linear(ins["x"], ins["w"], ins["b"], 0, 0)
    assert 0.2 < (pre < 0).mean() < 0.8, "the data must cross relu's knee"
    assert np.all(y[pre < -1e-5] == 0.0)
    assert np.all(y[pre > 1e-5] > 0.0)


@pytest.mark.parametrize(
    "name", ["default", "step_encoder_2", "state_mlp_2", "acts", "edges", "long"]
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(
            p["batch"], p["in_features"], p["out_features"], p["act_in"], p["act_out"]
        )
        assert result.cycles == want, (case.name, result.cycles, want)


def test_the_tile_loop_runs_at_the_load_floor(kernel, cases, run_case):
    """Per output tile the program spends exactly LOAD = in weight rows +
    ct_in ax rows + 1 bias row words; the rest is per call (<= 1% here)."""
    case, plan, _ = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    p = plan.params
    ct_in, ct_out = _tiles(p["in_features"]), _tiles(p["out_features"])
    floor = p["batch"] * ct_out * (p["in_features"] + ct_in + 1)
    assert floor <= result.cycles <= 1.01 * floor, (result.cycles, floor)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


def test_the_weight_pack_round_trips():
    rng = np.random.default_rng(0)
    for out, inp in ((1, 1), (129, 3), (256, 384)):
        w = rng.standard_normal((out, inp))
        rows = pack.gemv_weights.to_rows(w, None)
        assert rows.shape == (pack.gemv_weights.rows(w.shape), LANES)
        np.testing.assert_array_equal(pack.gemv_weights.from_rows(rows, None, w.shape), w)
        o, i = out - 1, inp - 1  # row ot * in + i, lane o % 128
        assert rows[(o // LANES) * inp + i, o % LANES] == w[o, i]


def test_concat_linears_slices_are_the_separate_linears():
    """One call on the concatenated weight gives every linear's output in its
    own whole y rows (DP3: the 12 cond encoders on one mish(cond))."""
    rng = np.random.default_rng(1)
    outs, inp = (1024, 2048, 4096), 384
    ws = [rng.uniform(-0.05, 0.05, (o, inp)) for o in outs]
    bs = [rng.uniform(-0.05, 0.05, o) for o in outs]
    w, b, spans = pack.concat_linears(ws, bs)
    assert spans == [(0, 8), (8, 16), (24, 32)]
    x = rng.uniform(-3, 3, (1, inp))
    y_rows = linear(x, w, b, 2, 0).reshape(-1, LANES)  # y's rows for batch 1
    for wk, bk, (first, rows) in zip(ws, bs, spans, strict=True):
        np.testing.assert_allclose(
            y_rows[first : first + rows].reshape(1, -1), linear(x, wk, bk, 2, 0), rtol=1e-12
        )
    with pytest.raises(ValueError, match="multiple of 128"):
        pack.concat_linears([ws[0][:100]], [bs[0][:100]])


def test_the_concatenated_call_matches_the_reference(kernel, cases, run_case):
    case, _, ins = _case(kernel, cases, "concat_small")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins["w"], ins["b"], 2, 0)
