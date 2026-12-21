"""conv2d_cm_smallcout: the cycle formula pinned, the valid columns checked
against torch's Conv2d (an independent reference), the model-shape
utilisation from the formula, the pack round trip, and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load(HERE / "pack.py", "conv2d_cm_pack")
CONV2D_TM = _load(HERE.parent / "conv2d_tm" / "test_conv2d_tm.py", "conv2d_tm_test")


def expected_cycles(p):
    """The header's count: setup, per output row seed + windows + units + store."""
    cin, cout, h, w, k = (p[n] for n in ("cin", "cout", "h", "w", "k"))
    g = PACK.geometry(p)
    carries = (k - 1) * (g["pitch"] % LANES) // LANES
    per_row = 4 + int(p["acc"]) + k * (cin * k + 1) + 3 * (k - 1) + carries + 3
    return 5 + (k > 3) + cout * g["nb"] * per_row + cout - 1


def utilisation(p):
    """MACs / (128 cycles) from the formula (real pixels only)."""
    macs = p["h"] * p["w"] * p["cin"] * p["cout"] * p["k"] ** 2
    return macs / (LANES * expected_cycles(p))


def test_model_shapes_from_the_formula():
    dreamer = {"cin": 96, "cout": 3, "h": 64, "w": 64, "k": 5, "extra": 0, "acc": False}
    peract = {"cin": 64, "cout": 1, "h": 100, "w": 100, "k": 3, "extra": 0, "acc": True}
    assert expected_cycles(dreamer) == 240_182
    assert expected_cycles(peract) == 46_931
    assert utilisation(dreamer) > 0.95
    assert utilisation(peract) > 0.95
    # the same Dreamer conv on conv2d_tm (its own pinned formula): the header's 9.63M
    tm = dict(cin=96, cout=3, h_in=64, w_in=64, kh=5, kw=5, sh=1, sw=1, ph=2, pw=2)
    assert CONV2D_TM.expected_cycles(dict(tm, act=0, residual=False)) == 9_626_645


@pytest.mark.parametrize("name", ["default", "dreamer_strip", "k3_acc", "k7", "carry", "edges"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "k7"])
def test_valid_columns_are_torch_conv2d(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    p = plan.params
    t = inputs_for(case, plan).tensors
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    g = PACK.geometry(p)
    y = np.asarray(result.outputs["y"], dtype=np.float64)[:, : p["h"] * g["pitch"]]
    y = y.reshape(p["cout"], p["h"], g["pitch"])[:, :, : p["w"]]
    wb = torch.tensor(np.asarray(t["wb"], dtype=np.float64))
    k, cin = p["k"], p["cin"]
    want = F.conv2d(
        torch.tensor(np.asarray(t["x"], dtype=np.float64))[None],
        wb[:, :-1].reshape(-1, cin, k, k),
        wb[:, -1],
        padding=g["pad"],
    )[0].numpy()
    assert y.std() > 0.05
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-4)


def test_pack_round_trips(kernel, cases):
    for name in ("default", "k3_acc"):
        (case,) = [c for c in cases if c.name == name]
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        t = inputs_for(case, plan).tensors
        for tensor, pack in (("x", PACK.conv2d_cm_x), ("wb", PACK.conv2d_cm_weights)):
            a = np.asarray(t[tensor], dtype=np.float64)
            rows = pack.to_rows(a, plan)
            assert rows.shape == (pack.rows(a.shape, plan), LANES)
            np.testing.assert_array_equal(pack.from_rows(rows, plan, a.shape), a)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
