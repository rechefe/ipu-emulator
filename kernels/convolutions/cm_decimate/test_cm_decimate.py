"""cm_decimate: the cycle count pinned to walk.py's replay, the model-shape
numbers from it, the output ring stored zero, and the one-binary rule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
HERE = Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cm_decimate_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load("pack")
WALK = _load("walk")


def expected_cycles(p):
    """walk.py's word-by-word replay of the program."""
    return WALK.walk(p)["cycles"]


def shape(channels, hw, pad=2):
    return {"channels": channels, "h": hw, "w": hw, "pad": pad, "pad_out": pad}


MODEL = {
    # (channels, h = w): cycles; cm_tm_convert stride 2 (cm -> tm) is about 1 an output element
    (144, 150): 80_225,
    (192, 75): 47_439,
    (288, 38): 31_119,
    (816, 19): 43_263,
    (96, 48): 13_359,
    (144, 24): 9_375,
    (240, 12): 7_935,
    (672, 6): 12_783,
}


@pytest.mark.parametrize("key", sorted(MODEL))
def test_model_shapes_from_the_walk(key):
    c, hw = key
    assert expected_cycles(shape(c, hw)) == MODEL[key]


def test_cycles_follow_the_walk(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


@pytest.mark.parametrize("name", ["default", "even", "wide"])
def test_pad_ring_is_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    o = PACK.out_params(p)
    nbo = PACK.geometry(o)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: p["channels"] * nbo * LANES].reshape(p["channels"], nbo * LANES)
    ring = np.ones(nbo * LANES, dtype=bool)
    ring[PACK.pixel_index(o).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    assert np.count_nonzero(flat[:, ~ring]) > 0.9 * flat[:, ~ring].size


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
