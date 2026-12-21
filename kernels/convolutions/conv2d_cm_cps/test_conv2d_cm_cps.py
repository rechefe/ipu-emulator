"""conv2d_cm_cps: every case against torch (golden), the cycle formula pinned
against the emulator, the rings stored zero, the layouts' bridges to
cm_tm_convert_bf, BEVFormer-tiny's ResNet-50 layer1 old vs new, and the
one-binary rule."""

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


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load(HERE / "pack.py", "conv2d_cm_cps_pack")


def expected_cycles(p):
    """Setup 4 (+1 to reach the act 1 body), a wrap 3 an (phase, output
    channel), the phase switch 1, the last wrap's test and HALT 2; a row
    9 cin taps + 2 nch + 4."""
    cin, cout, h, w = (int(p[n]) for n in ("cin", "cout", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nch = -(-cin // 28)
    return 8 + int(p["act"]) + 6 * cout + 2 * cout * nb * (9 * cin + 2 * nch + 4)


def utilisation(p):
    """Real MACs / (128 cycles)."""
    return p["h"] * 2 * p["w"] * p["cin"] * p["cout"] * 9 / (LANES * expected_cycles(p))


def test_cases_against_torch_and_the_cycle_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles, expected_cycles(p))


@pytest.mark.parametrize("name", ["default", "chunks"])
def test_pad_rings_are_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: 2 * p["cout"] * nb * LANES].reshape(2 * p["cout"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    assert np.count_nonzero(flat[:, ~ring]) > 0.4 * flat[:, ~ring].size


def test_cps_is_the_p64_image_as_2c_cm_planes():
    """x's rows are cm_tm_convert_bf's to_cm planes of the P64 tm image read
    as 2 c channels (lanes 64 p + c = pixel (i, 2 m + p), channel c)."""
    rng = np.random.default_rng(3)
    c, h, w = 64, 3, 10
    a = rng.uniform(-1, 1, (c, h, w))
    p64 = a.transpose(1, 2, 0).reshape(h, w // 2, 2 * c)  # [i, m, 64 p + c]
    planes = p64.transpose(2, 0, 1)  # 2 c channels [h, w / 2]
    np.testing.assert_array_equal(PACK.split(a), planes)
    np.testing.assert_array_equal(PACK.merge(planes), a)


def test_pack_round_trips(kernel, cases):
    from ipu_harness.cases import inputs_for

    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        t = inputs_for(case, plan).tensors
        for tensor, pack in (("x", PACK.cm_plane), ("wb", PACK.cps_weights)):
            a = np.asarray(t[tensor], dtype=np.float64)
            rows = pack.to_rows(a, plan)
            assert rows.shape == (pack.rows(a.shape, plan), LANES)
            np.testing.assert_array_equal(pack.from_rows(rows, plan, a.shape), a)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
