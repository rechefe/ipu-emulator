"""maxpool2d_cm_cps: every case against torch (golden), the cycle formula
pinned against the emulator, the rings stored zero, the x pack, and the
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


PACK = _load(HERE / "pack.py", "maxpool2d_cm_cps_pack")


def expected_cycles(p):
    """Prologue 5, 18 an iteration (both phases' row b), a channel's end 2 +
    kx (kx = nb - nbx: the all-ring row's two stores), then the last
    channel's extra test (kx) and HALT."""
    c, h, w = (int(p[n]) for n in ("c", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nbx = -(-(h + 1) * (w + 1) // LANES)
    kx = nb - nbx
    return 6 + kx + 18 * c * nbx + c * (2 + kx)


def test_cases_against_torch_and_the_cycle_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles, expected_cycles(p))


@pytest.mark.parametrize("name", ["default", "flush"])
def test_pad_rings_are_stored_zero(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    p = plan_case(kernel, case.values, FP32, case=case.decl).params
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    nb = PACK.geometry(p)["nb"]
    raw = np.frombuffer(result.raw_outputs["y"], dtype=np.float32)
    flat = raw[: 2 * p["c"] * nb * LANES].reshape(2 * p["c"], nb * LANES)
    ring = np.ones(nb * LANES, dtype=bool)
    ring[PACK.pixel_index(p).ravel()] = False
    assert np.all(flat[:, ring] == 0.0)
    assert np.all(flat[:, ~ring] != 0.0)


def test_pack_round_trips(kernel, cases):
    """x is the image's sub-images (to_sub / from_sub), stored as its rows."""
    from ipu_harness.cases import inputs_for

    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        p = plan.params
        x = np.asarray(inputs_for(case, plan).tensors["x"], dtype=np.float64)
        img = PACK.from_sub(x, p)
        assert img.shape == (p["c"], 2 * p["h"], 4 * p["w"])
        np.testing.assert_array_equal(PACK.to_sub(img, p), x)
        rows = PACK.cm_plane.to_rows(x, plan)
        assert rows.shape == (PACK.cm_plane.rows(x.shape, plan), LANES)
        np.testing.assert_array_equal(PACK.cm_plane.from_rows(rows, plan, x.shape), x)


def test_the_reference_unpacks_x_as_pack_does(kernel, cases):
    """reference.py's own unpack (it loads no pack code: the golden action
    carries the shared references only) equals pack.py's from_sub."""
    pytest.importorskip("torch")
    from ipu_harness.cases import inputs_for

    ref = _load(HERE / "reference.py", "maxpool2d_cm_cps_reference")
    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        x = np.asarray(inputs_for(case, plan).tensors["x"], dtype=np.float64)
        np.testing.assert_array_equal(ref._from_sub(x, plan.params), PACK.from_sub(x, plan.params))


def test_the_ring_holds_a_pixel_of_the_window_it_pads():
    """Row -1 and column -1 of the sub-images (the only ring elements a
    pixel's taps read) hold the pixel of the clamped row and column."""
    p = {"h": 3, "w": 4}
    src = PACK.source_index(p).reshape(-1, 8, LANES).transpose(1, 0, 2).reshape(8, -1)
    P = p["w"] + 1
    for k in range(8):
        a, q = 1 - k // 4, k % 4
        assert src[k, 1] == q  # (i, m) = (-1, 0): image row 2 i + a < 0 -> row 0, column q
        assert src[k, P] == a * 16  # (0, -1): row a, column q - 4 < 0 -> column 0


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
