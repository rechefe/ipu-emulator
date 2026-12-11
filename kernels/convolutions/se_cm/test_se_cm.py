"""se_cm: both modes' cycle formulas pinned, the fold checked end to end (a
1x1 conv with wbs on x equals the conv with wb on the gated x), the model
shapes from the formula, and the one-binary rule."""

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
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("se_cm_pack", HERE / "pack.py")
PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PACK)


def expected_cycles(p):
    """The header's counts."""
    c = p["channels"]
    if p["fold"] and c > 255:
        return 16 + -(-c // LANES) + PACK.chunks(c) * (10 + 2 * p["cout"])
    if p["fold"]:
        return 13 + 2 * p["cout"] + 5 * (c > LANES)
    tiles = -(-c // LANES)
    return 4 + c * (PACK.geometry(p)["nb"] + 1) + 2 * tiles + (tiles > 1)


def pool(c, hw):
    return {"channels": c, "h": hw, "w": hw, "pad": 1, "fold": False, "cout": 1}


def fold(c, cout):
    return {"channels": c, "h": 1, "w": 1, "pad": 1, "fold": True, "cout": cout}


def test_model_shapes_from_the_formula():
    assert expected_cycles(pool(32, 48)) == 678  # global_avgpool_tm 2 308
    assert expected_cycles(fold(32, 16)) == 45  # channel_scale_rows 2 309
    assert expected_cycles(pool(40, 150)) == 7_246  # 11 254
    assert expected_cycles(fold(40, 24)) == 61  # 11 255
    assert expected_cycles(fold(576, 96)) == 16 + 5 + 3 * (10 + 192)


@pytest.mark.parametrize("name", ["default", "pool_tiles", "fold", "fold_big"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("width", ["144", "511"])
def test_fold_equals_gating_the_plane(kernel, cases, run_case, width):
    case = next(c for c in cases if c.name.startswith("fold") and width in c.name)
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    t = inputs_for(case, plan).tensors
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    c = plan.params["channels"]
    wb = np.asarray(t["wb"], dtype=np.float64)
    gate = 1.0 / (1.0 + np.exp(-np.asarray(t["z"], dtype=np.float64)))
    x = np.random.default_rng(0).uniform(-1, 1, (c, 7))
    wbs = np.asarray(result.outputs["wbs"], dtype=np.float64)
    want = wb[:, :c] @ (x * gate[:, None]) + wb[:, c:]
    np.testing.assert_allclose(wbs[:, :c] @ x + wbs[:, c:], want, rtol=1e-5, atol=1e-6)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
