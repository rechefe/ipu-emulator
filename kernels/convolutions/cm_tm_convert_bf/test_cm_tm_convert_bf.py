"""cm_tm_convert_bf: the cycle count pinned to walk.py's replay, the model-shape
numbers from it (against cm_tm_convert's), the pad ring stored zero (tm -> cm),
the tm pad lanes stored zero (cm -> tm), and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cycles import cycle_formula
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cm_tm_convert_bf_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")


expected_cycles = cycle_formula(load_manifest(Path(__file__).parent))


def shape(channels, hw, to_cm=False):
    return {"channels": channels, "h": hw, "w": hw, "pad": 1, "stride": 1, "to_cm": to_cm}


MODEL = {
    # (channels, h = w): (cm -> tm, tm -> cm); cm_tm_convert: 1 to 1.27 cycles an element
    (24, 150): (83_706, 101_506),
    (40, 150): (163_036, 176_586),
    (32, 48): (9_307, 11_919),
    (144, 24): (13_527, 15_351),
}


@pytest.mark.parametrize("key", sorted(MODEL))
def test_model_shapes_from_the_walk(key):
    c, hw = key
    got = (expected_cycles(shape(c, hw)), expected_cycles(shape(c, hw, to_cm=True)))
    assert got == MODEL[key]
    assert max(got) / (c * hw * hw) < 0.2  # every pass included


def test_cycles_follow_the_walk(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["to_cm", "c2_32[to_cm=true]", "tiles[to_cm=true]"])
def test_pad_ring_is_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y_cm"], dtype=np.float32)
    flat = raw[: p["channels"] * nb * LANES].reshape(p["channels"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    assert np.count_nonzero(np.asarray(result.outputs["y_cm"])) > 0.9 * flat[:, ~ring].size


@pytest.mark.parametrize("name", ["default", "tiles[to_cm=false]"])
def test_tm_pad_lanes_are_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    ct = -(-p["channels"] // LANES)
    raw = np.frombuffer(result.raw_outputs["y_tm"], dtype=np.float32)
    rows = raw[: p["h"] * p["w"] * ct * LANES].reshape(-1, ct * LANES)
    assert np.all(rows[:, p["channels"] :] == 0.0)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
