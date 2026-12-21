"""pfn_pillar outputs a broken kernel could not produce, its cycle model, the
old-vs-new count on PointPillars' shape and the one-binary rule.

The golden comparison holds the kernel to a float64 PillarVFE + PFNLayer over
the 9 features (reference.py). These checks also fail a kernel that drops the
zero padding's relu(b) floor, or applies it to full pillars too (the floor
case raises b so it wins), and pin the measured cycles to the header's
formula, so a pipeline bubble fails even when the values are right.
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

# gemm_tm's pinned cycle formula (its test module, loaded by path: BUILD `uses`).
_spec = importlib.util.spec_from_file_location(
    "pfn_pillar_gemm_tm", Path(__file__).parent.parent / "gemm_tm" / "test_gemm_tm.py"
)
GEMM_TM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GEMM_TM)

KITTI_PILLARS = 12_000
KITTI_POINTS = KITTI_PILLARS * 100  # 100 points a pillar, zero padding included
MAX_TOKENS = 4096  # gemm_tm's tokens bound: the points go in calls of at most 4096


def unfused_cycles(pillars, points, cout):
    """The path pfn_pillar replaces. gemm_tm (in 9, out cout, + bias, relu) over
    every point, by its pinned formula, in calls of at most 4096 tokens; then the
    max over each pillar's points. gemm_tm's y holds one point a row (cout <= 128
    lanes, one tile), so the max reads every y row once: at least 1 ACC.MAX word
    a row, plus 4 a pillar (seed, store, loop). No kernel runs that max step;
    this is its floor, so the ratio below is a lower bound."""
    calls = [MAX_TOKENS] * (points // MAX_TOKENS) + [points % MAX_TOKENS] * bool(
        points % MAX_TOKENS
    )
    linear = sum(
        GEMM_TM.expected_cycles(
            GEMM_TM._params(tokens=t, in_features=9, out_features=cout, has_bias=True, act_out=3)
        )
        for t in calls
    )
    return linear + points + 4 * pillars


def cycle_model(pillars, cout):
    """The header's cycle count."""
    return 11 + 12 * pillars + (5 * cout + 2) * pillars


def pfn(x, st, w, b, max_points, floor):
    """float64 max over the real points of relu(W f + b), with or without the padding."""
    p = st.shape[0]
    pts = x.reshape(p, 4, -1).astype(np.float64)
    out = []
    for i in range(p):
        n = int(st[i, 5])
        cx, cy = float(st[i, 0]), float(st[i, 1])
        u, v, z, r = pts[i, :, :n]
        xa, ya = u + cx, v + cy
        f = np.stack([xa, ya, z, r, xa - xa.mean(), ya - ya.mean(), z - z.mean(), u, v], axis=1)
        h = np.maximum(f @ w.T + b, 0.0).max(axis=0)
        if floor and n < max_points:
            h = np.maximum(h, np.maximum(b, 0.0))
        out.append(h)
    return np.array(out)


@pytest.mark.parametrize("name", ["default", "couts", "floor", "full", "points"])
def test_the_output_is_each_pillars_max(kernel, cases, run_case, name):
    expanded = [c for c in cases if c.name == name or c.name.startswith(name + "[")]
    assert expanded, name
    for case in expanded:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        t = inputs_for(case, plan).tensors
        x, st, wb = (np.asarray(t[k], dtype=np.float64) for k in ("x", "st", "wb"))
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        y = np.asarray(result.outputs["y"])
        p = case.values
        mp = p.get("max_points", 100)
        w, b = wb[:, :9], wb[:, 9]
        np.testing.assert_allclose(y, pfn(x, st, w, b, mp, True), rtol=1e-4, atol=1e-4)
        if name == "floor":
            assert not np.allclose(y, pfn(x, st, w, b, mp, False), atol=1e-3), (
                "padding floor not applied"
            )
        assert y.std() > 0.05
        assert result.cycles == cycle_model(p["pillars"], p["cout"])


def test_it_beats_gemm_tm_plus_the_max_rows_on_pointpillars():
    new = cycle_model(KITTI_PILLARS, 64)
    old = unfused_cycles(KITTI_PILLARS, KITTI_POINTS, 64)
    assert new == 4_008_011
    assert old == 18_051_516  # gemm_tm 16,803,516 + the max rows 1,248,000
    assert 4.5 < old / new < 4.51


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
