"""RoPE outputs a broken kernel could not produce, the host contract, its
cycles and the one-binary rule.

- The default case's output is a rotation: per (head, pair, token) the 2-vector
  (y1, y2) has the norm of (x1, x2) (cos^2 + sin^2 = 1 on real tables) and is
  neither x nor constant.
- Host contract: cos/sin built from position ids 241..290 with theta 10000,
  laid out [head_dim/2, tokens], give the same y as an independent
  ``apply_rope`` (``x * cos + rotate_half(x) * sin`` on ``[tokens, heads, D]``,
  the SmolVLA formula) - in either head_dim the kernel serves.
- Cycles: 4 heads J + 5 on every case (J = head_dim / 2 * tiles), the
  formula tools/pai_mapping prices models with; every case renders one
  program.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def _gen():
    spec = importlib.util.spec_from_file_location("rope_gen", Path(__file__).with_name("gen.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pairs(a, heads, head_dim):
    tokens = a.shape[-1]
    a = a.reshape(heads, 2, head_dim // 2, tokens)
    return a[:, 0], a[:, 1]


def test_the_default_case_is_a_rotation(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    x = np.asarray(inputs_for(case, plan).tensors["x"])
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    heads, head_dim = case.values["heads"], case.values["head_dim"]

    assert y.std() > 0.1, "output is (near) constant"
    assert not np.allclose(y, x, atol=1e-2), "output equals the input"
    x1, x2 = _pairs(x, heads, head_dim)
    y1, y2 = _pairs(y, heads, head_dim)
    np.testing.assert_allclose(y1**2 + y2**2, x1**2 + x2**2, rtol=1e-5, atol=1e-6)
    # Not a sign flip or a swap of the halves either.
    assert not np.allclose(y1, -x1, atol=1e-2) and not np.allclose(y1, x2, atol=1e-2)


def apply_rope(x_thd: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """SmolVLA's apply_rope on x [tokens, heads, D], float64, written independently."""
    d = x_thd.shape[-1]
    half = d // 2
    timescale = theta ** ((2.0 / d) * np.arange(half))
    radians = positions[:, None] / timescale[None, :]  # [tokens, half]
    cos = np.concatenate([np.cos(radians)] * 2, axis=-1)[:, None, :]
    sin = np.concatenate([np.sin(radians)] * 2, axis=-1)[:, None, :]
    rotate_half = np.concatenate([-x_thd[..., half:], x_thd[..., :half]], axis=-1)
    return x_thd * cos + rotate_half * sin


@pytest.mark.parametrize(("heads", "head_dim"), [(15, 64), (2, 128)])
def test_host_tables_from_positions_match_apply_rope(kernel, heads, head_dim):
    tokens = 50
    positions = np.arange(241, 241 + tokens)
    x_thd = np.random.default_rng(3).uniform(-1, 1, size=(tokens, heads, head_dim))
    x_thd = x_thd.astype(np.float32).astype(np.float64)
    cos, sin = _gen().rope_tables(head_dim, positions, theta=10000.0)

    x = x_thd.transpose(1, 2, 0).reshape(heads * head_dim, tokens)  # channel-major
    step = Chain(FP32).run(
        kernel,
        {"heads": heads, "head_dim": head_dim, "tokens": tokens},
        {"x": x.astype(np.float32), "cos": cos.astype(np.float32), "sin": sin.astype(np.float32)},
        check=True,
    )
    assert step.result.passed, step.result.describe()
    y = np.asarray(step.result.outputs["y"], dtype=np.float64)

    expected = apply_rope(x_thd, positions.astype(np.float64), 10000.0)
    expected = expected.transpose(1, 2, 0).reshape(heads * head_dim, tokens)
    # cos/sin were rounded to fp32 on the host: ~6e-8 relative per table entry.
    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)


def expected_cycles(heads, head_dim, tokens):
    """rope.asm's count: 4 words a head a step j (every one a MULT), J =
    head_dim / 2 * tiles steps, 4 prologue words and HALT."""
    steps = head_dim // 2 * -(-tokens // 128)
    return 4 * heads * steps + 5


def test_cycles_follow_the_header_formula(cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        v = case.values
        want = expected_cycles(v["heads"], v["head_dim"], v["tokens"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
