"""conv1d_tm_c64: outputs a broken kernel could not produce, its cycle model,
the cost claim against conv1d_tm, and the one-binary rule.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the bias alone, or the centre tap alone, and one whose two steps of
a pair are swapped or equal (a pair kernel writing one half into both rows).
The cycle test pins the measured count to the formula in the header.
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
LANES = 128
HERE = Path(__file__).parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load(HERE / "pack.py", "conv1d_tm_c64_pack")
CONV1D_TM = _load(HERE.parent / "conv1d_tm" / "test_conv1d_tm.py", "conv1d_tm_test")
conv1d = CONV1D_TM.conv1d


def _tiles(n):
    return -(-n // LANES)


def accepted(cout, t_in, k, stride, pad):
    """kernel.toml's refusals: cout <= 64, pad < k, stride < k, t_out >= 2."""
    t_out = (t_in + 2 * pad - k) // stride + 1
    return cout <= 64 and pad < k and stride < k and t_out >= 2


def expected_cycles(cin, cout, t_in, k, stride, pad):
    """The header's count: init and entry, per pair its union taps' walk and
    5 + clip words, the split of every pair but the last (2), and the last
    pair's split (1 or 2) and HALT."""
    ct_in, ku = _tiles(cin), k + stride
    t_out = (t_in + 2 * pad - k) // stride + 1
    npairs = (t_out + 1) // 2
    xend = min(t_in, (t_out - 1) * stride - pad + k) if t_out % 2 else t_in
    cycles = 7 + (ct_in > 1) + (pad == 0) + (t_out % 2 == 0) + 2 * (npairs - 1)
    for p in range(npairs):
        tlo = 2 * p * stride - pad
        ntaps = min(ku, xend - tlo) - max(0, -tlo)
        cycles += ntaps * (cin + ct_in) + 5 + (tlo < 0) + (tlo + ku > xend)
    return cycles


def check_not_degenerate(actual, x, w, b, stride, pad):
    """Raise AssertionError unless ``actual`` is a conv that used every tap."""
    if not actual.std() > 0.05:
        raise AssertionError("output is (near) constant -- degenerate result")
    if np.allclose(actual, np.broadcast_to(b, actual.shape), atol=1e-3):
        raise AssertionError("output is the bias alone")
    k = w.shape[2]
    centre = np.zeros_like(w)
    centre[:, :, k // 2] = w[:, :, k // 2]
    if np.allclose(actual, conv1d(x, centre, b, stride, pad), atol=1e-3):
        raise AssertionError("output uses the centre tap only")
    if np.allclose(actual[0::2], actual[1::2][: len(actual[0::2])], atol=1e-3):
        raise AssertionError("a pair's two steps are equal")
    np.testing.assert_allclose(actual, conv1d(x, w, b, stride, pad), rtol=1e-4, atol=1e-4)


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


@pytest.mark.parametrize("name", ["default", "nomad_up1", "downsample"])
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    case, plan, ins = _case(kernel, cases, name)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = plan.params
    y = np.asarray(result.outputs["y"])
    check_not_degenerate(y, ins["x"], ins["w"], ins["b"], p["stride"], p["pad"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, _, ins = _case(kernel, cases, "default")
    x, w, b = ins["x"], ins["w"], ins["b"]
    good = conv1d(x, w, b, 1, 2)
    check_not_degenerate(good, x, w, b, 1, 2)
    centre = np.zeros_like(w)
    centre[:, :, 2] = w[:, :, 2]
    swapped = good.reshape(-1, 2, good.shape[1])[:, ::-1].reshape(good.shape)
    doubled = np.repeat(good[0::2], 2, axis=0)
    for bad in (
        np.full_like(good, 0.3),
        np.broadcast_to(b, good.shape),
        conv1d(x, centre, b, 1, 2),
        swapped,
        doubled,
    ):
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, x, w, b, 1, 2)


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "nomad_up1",
        "nomad_t4",
        "action_in",
        "downsample",
        "dp_t16",
        "odd",
        "strides",
        "wide_taps",
        "small",
    ],
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        want = expected_cycles(p["cin"], p["cout"], p["t_in"], p["k"], p["stride"], p["pad"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_cost_minus_one_beats_conv1d_tm_on_every_accepted_shape():
    """kernel.toml's cost = -1: strictly fewer cycles than conv1d_tm's pinned
    formula on every shape this kernel accepts (cin's tiles, cout, t_in, k,
    stride, pad swept over the declared ranges; t_in up to 40 and cin past
    a tile boundary cover every clipping pattern)."""
    for cin in (1, 2, 3, 8, 64, 127, 128, 129, 256, 1000):
        for t_in in range(1, 41):
            for k in range(2, 8):
                for stride in range(1, 5):
                    for pad in range(0, 7):
                        if not accepted(64, t_in, k, stride, pad):
                            continue
                        new = expected_cycles(cin, 64, t_in, k, stride, pad)
                        old = CONV1D_TM.expected_cycles(cin, 64, t_in, k, stride, pad)
                        assert new < old, (cin, t_in, k, stride, pad, new, old)


def test_the_nomad_shapes():
    """NoMaD's 64-channel convs (k 5 at T 8 and 4, the k 3 s 2 downsample):
    conv1d_tm's count -> this kernel's (both formulas pinned by their tests)."""
    pins = {
        (64, 8, 5, 1, 2): (2266, 1336),
        (64, 4, 5, 1, 2): (942, 542),
        (256, 4, 5, 1, 2): (3645, 2087),
        (2, 8, 5, 1, 2): (158, 96),
        (64, 8, 3, 2, 1): (744, 606),
    }
    for (cin, t, k, s, pad), (old, new) in pins.items():
        assert CONV1D_TM.expected_cycles(cin, 64, t, k, s, pad) == old
        assert expected_cycles(cin, 64, t, k, s, pad) == new


def test_the_weight_layout_round_trips(kernel, cases):
    _, plan, ins = _case(kernel, cases, "downsample")
    w = ins["w"]
    rows = PACK.conv1d_tm_c64_weights.to_rows(w, plan)
    assert rows.shape == (PACK.conv1d_tm_c64_weights.rows(w.shape, plan), LANES)
    s, k = plan.params["stride"], plan.params["k"]
    cin = w.shape[1]
    # union tap d = 1, channel 3: lower half tap 1, upper half tap 1 - 2 < 0 (zero)
    np.testing.assert_array_equal(rows[1 * cin + 3, :64], w[:, 3, 1])
    np.testing.assert_array_equal(rows[1 * cin + 3, 64:], 0)
    # union tap d = k: lower half zero, upper half tap k - s
    np.testing.assert_array_equal(rows[k * cin + 3, :64], 0)
    np.testing.assert_array_equal(rows[k * cin + 3, 64:], w[:, 3, k - s])
    np.testing.assert_array_equal(PACK.conv1d_tm_c64_weights.from_rows(rows, plan, w.shape), w)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
