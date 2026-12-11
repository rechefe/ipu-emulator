"""cm_phase_split: the cycle count pinned to walk.py's replay, every case
exact (golden), the stored rows bit-equal to conv2d_cm_s2's x pack (so the
chain needs no host step, the ring and every pad element zero), the YOLOv8n
shapes from the walk, and the one-binary rule."""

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


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cm_phase_split_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")
WALK = _load("walk")

#: YOLOv8n 640: (channels, h = w) -> cycles; feeds conv2d_cm_s2 (16 -> 32, 32 -> 64)
MODEL = {(16, 320): 151_011, (32, 160): 103_955}


@pytest.mark.parametrize("key", sorted(MODEL))
def test_model_shapes_from_the_walk(key):
    c, hw = key
    assert WALK.walk({"channels": c, "h": hw, "w": hw}) == MODEL[key]


def test_cycles_follow_the_walk(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == WALK.walk(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "wide"])
def test_rows_are_conv2d_cm_s2_x_rows(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    x = np.asarray(inputs_for(case, plan).tensors["x"], dtype=np.float64)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    want = PACK.phase_split.to_rows(x, plan).astype(np.float32)
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    got = raw[: want.size].reshape(want.shape)
    lead = 4  # never written (kernel.toml); conv2d_cm_s2 reads them only in masked lanes
    np.testing.assert_array_equal(got[lead:], want[lead:])


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
