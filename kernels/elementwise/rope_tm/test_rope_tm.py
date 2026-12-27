"""rope_tm outputs a broken kernel could not produce, the host contract, the
cycle model, the one-binary rule and the in-place run inside a fused QKV
row group.

- The default case's output is a rotation: per (token, head, pair) the
  2-vector (y[d], y[d + h]) has the norm of (x[d], x[d + h]), and is neither
  x, x * cos, nor the rotation the other way (a sign slip).
- Host contract: cos / sin from position ids 241..290, theta 10000, laid out
  [tokens, 128] by gen.rope_tables, give the y of an independent
  ``apply_rope`` (``x * cos + rotate_half(x) * sin`` on [tokens, heads, D]).
- In place: with y's CR bound to x's table, ystride = the row group and
  yfirst = 0, q and k of a fused [q | k | v] region are rotated where they
  are and v is left alone.
- Whole rows: a run ending mid-row before the row group's end (it would
  rotate the next part's lanes too) is refused.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import at_values, inputs_for
from ipu_harness.chain import Chain
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import PlanError, plan_case
from ipu_harness.runner import RunOptions, run_kernel
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
ROW_BYTES = 512


def _gen():
    spec = importlib.util.spec_from_file_location("rope_tm_gen", Path(__file__).with_name("gen.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def apply_rope(x_thd, positions, theta):
    """SmolVLA's apply_rope on x [tokens, heads, D], float64, written independently."""
    d = x_thd.shape[-1]
    half = d // 2
    timescale = theta ** ((2.0 / d) * np.arange(half))
    radians = positions[:, None] / timescale[None, :]
    cos = np.concatenate([np.cos(radians)] * 2, axis=-1)[:, None, :]
    sin = np.concatenate([np.sin(radians)] * 2, axis=-1)[:, None, :]
    rotate_half = np.concatenate([-x_thd[..., half:], x_thd[..., :half]], axis=-1)
    return x_thd * cos + rotate_half * sin


def test_the_default_case_is_a_rotation(kernel, cases, run_case):
    case, _, ins = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    tokens = case.values["tokens"]
    x = np.asarray(ins["x"], dtype=np.float64).reshape(tokens, 15, 2, 32)
    y = np.asarray(result.outputs["y"], dtype=np.float64)[:, :960].reshape(tokens, 15, 2, 32)
    cos = np.asarray(ins["cos"], dtype=np.float64)[:, None, :32]
    sin = np.asarray(ins["sin"], dtype=np.float64)[:, None, :32]
    assert y.std() > 0.1, "output is (near) constant"
    np.testing.assert_allclose(
        y[:, :, 0] ** 2 + y[:, :, 1] ** 2, x[:, :, 0] ** 2 + x[:, :, 1] ** 2, rtol=1e-5, atol=1e-6
    )
    assert not np.allclose(y, x, atol=1e-2), "output equals the input"
    assert not np.allclose(y[:, :, 0], x[:, :, 0] * cos, atol=1e-2), "rotate_half term lost"
    backwards = x[:, :, 0] * cos + x[:, :, 1] * sin
    assert not np.allclose(y[:, :, 0], backwards, atol=1e-2), "rotated the other way"
    np.testing.assert_array_equal(np.asarray(result.outputs["y"])[:, 960:], 0.0)


@pytest.mark.parametrize(
    ("heads", "d", "theta"),
    [(15, 64, 1e4), (5, 64, 1e4), (20, 64, 1e4), (16, 128, 1e6), (8, 256, 1e4), (1, 256, 1e4)],
)
def test_host_tables_from_positions_match_apply_rope(kernel, heads, d, theta):
    """SmolVLA (64), Qwen3 (128, theta 1e6) and Gemma (256) shapes."""
    tokens, width = 50, heads * d
    positions = np.arange(241, 241 + tokens)
    x_thd = np.random.default_rng(heads + d).uniform(-1, 1, size=(tokens, heads, d))
    x_thd = x_thd.astype(np.float32).astype(np.float64)
    cos, sin = _gen().rope_tables(d, positions, theta=theta)
    step = Chain(FP32).run(
        kernel,
        {"tokens": tokens, "width": width, "features": width, "head_dim": d},
        {
            "x": x_thd.reshape(tokens, width).astype(np.float32),
            "cos": cos.astype(np.float32),
            "sin": sin.astype(np.float32),
        },
        check=True,
    )
    assert step.result.passed, step.result.describe()
    y = np.asarray(step.result.outputs["y"], dtype=np.float64)[:, :width]
    want = apply_rope(x_thd, positions.astype(np.float64), theta).reshape(tokens, width)
    np.testing.assert_allclose(y, want, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("d", [64, 256])
def test_identity_tables_pass_x_through_bit_exact(kernel, d):
    """The expert KV-cache trick: keys already rotated take cos = 1, sin = 0."""
    tokens, width = 3, 2 * d
    x = np.random.default_rng(d).uniform(-1, 1, size=(tokens, width)).astype(np.float32)
    one, zero = np.ones((tokens, LANES), np.float32), np.zeros((tokens, LANES), np.float32)
    step = Chain(FP32).run(
        kernel,
        {"tokens": tokens, "width": width, "features": width, "head_dim": d},
        {"x": x, "cos": one, "sin": zero},
        check=True,
    )
    assert step.result.passed, step.result.describe()
    np.testing.assert_array_equal(np.asarray(step.result.outputs["y"])[:, :width], x)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    """3 words a row + 4 on the shift path; 2 a row + 5 with head_dim 256."""
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        want = formula(p)
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize("head_dim", [4, 8, 32])  # the head sizes no case takes
def test_cycles_at_the_other_head_sizes(kernel, cases, run_case, head_dim):
    default = next(case for case in cases if case.name == "default")
    values = {"tokens": 3, "width": 256, "features": 128, "head_dim": head_dim}
    result = run_case(at_values(default, f"head_dim_{head_dim}", values), FP32)
    assert result.passed, result.describe()
    assert result.cycles == cycle_formula(kernel)(values)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


def test_q_and_k_rotate_in_place_inside_the_fused_qkv_region(kernel, cases):
    """Rebind y to x's table (ystride = 13 rows a token, yfirst = 0) and run:
    rows 0..9 of each token (q | k) become RoPE'd, rows 10..12 (v) and the
    padding stay as they were."""
    (case,) = [c for c in cases if c.name == "fused_qk[tokens=7]"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    ins = inputs_for(case, plan).tensors
    abi = kernel.abi
    out = {}

    def execute(context):
        model, region = context.model, context.placement.regions["x"]
        cr = {name: int(register[2:]) for name, register in abi.items()}
        model.write_register("cr", model.read_register("cr", cr["x"]), cr["y"])
        model.write_register("cr", 13, cr["ystride"])
        model.run(context.cycle_limit)
        raw = model.read_xmem(region.base_row * ROW_BYTES, region.rows * ROW_BYTES)
        out["x"] = np.frombuffer(raw, dtype="<f4").reshape(7, 13 * LANES)

    run_kernel(kernel, case, FP32, RunOptions(executor=execute))
    x = np.zeros((7, 13 * LANES))
    x[:, :1600] = ins["x"]
    cos, sin = (np.asarray(ins[n], dtype=np.float64) for n in ("cos", "sin"))
    q_k = x[:, :1280].reshape(7, 20, 2, 32)
    c, s = cos[:, None, :32], sin[:, None, :32]
    want = x.copy()
    want[:, :1280] = np.stack(
        (q_k[:, :, 0] * c - q_k[:, :, 1] * s, q_k[:, :, 1] * c + q_k[:, :, 0] * s), axis=2
    ).reshape(7, 1280)
    np.testing.assert_array_equal(out["x"][:, 1280:], x[:, 1280:].astype(np.float32))
    np.testing.assert_allclose(out["x"], want, rtol=1e-5, atol=2e-6)
    assert not np.allclose(out["x"][:, :1280], x[:, :1280], atol=1e-2)


def _fused(start, features, width=1600):
    return {"tokens": 3, "width": width, "start": start, "features": features}


@pytest.mark.parametrize(
    "bad",
    [
        _fused(0, 960),  # q alone: row 7 also holds k's first head (lanes 960..1023)
        _fused(0, 1000),
        _fused(128, 100),
    ],
)
def test_a_run_ending_mid_row_inside_the_row_group_is_refused(kernel, bad):
    with pytest.raises(PlanError, match="whole_rows"):
        plan_case(kernel, bad, FP32)


@pytest.mark.parametrize(
    "good",
    [
        _fused(0, 1280),  # q and k in one call
        _fused(0, 896),  # q's first 14 heads, then ...
        _fused(896, 384),  # ... q's last head and k (k_slice): every lane once
        _fused(0, 960, width=960),  # q alone in its own tensor: the run ends the row group
        _fused(1280, 320),  # a mid-row end at the row group's end
    ],
)
def test_a_run_ending_on_a_row_or_the_row_group_is_accepted(kernel, good):
    plan_case(kernel, good, FP32)
