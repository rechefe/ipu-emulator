"""pfn_pillar outputs a broken kernel could not produce, its cycle model, the
old-vs-new count on PointPillars' shape and the one-binary rule.

The golden comparison holds the kernel to a float64 PillarVFE + PFNLayer over
the 9 features (reference.py). These checks also fail a kernel that drops the
zero padding's relu(b) floor, or applies it to full pillars too (the floor
case raises b so it wins), and pin the measured cycles to the header's
formula, so a pipeline bubble fails even when the values are right.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32

# PointPillars' PFN today (docs mapping): gemm_tm (in 9, out 64) over the
# 1.2 M points, 293 calls of 4096 tokens, then the ACC.MAX rows (1 cycle a
# 2-point row + 4 a pillar).
OLD_PFN = 25_202_930 + 1_248_000
KITTI_PILLARS = 12_000


def cycle_model(pillars, cout):
    """The header's cycle count."""
    return 11 + 12 * pillars + (5 * cout + 2) * pillars


def pfn(x, st, w, b, max_points, floor):
    """float64 max over the real points of relu(W f + b), with or without the padding."""
    p = st.shape[0]
    pts = x.reshape(p, 4, -1).astype(np.float64)
    out = []
    for i in range(p):
        n = int(st[i, 12])
        cx, cy = float(st[i, 0]), float(st[i, 2])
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
    assert new == 4_008_011
    assert new * 6 < OLD_PFN


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
