"""selective_scan_tm outputs a broken kernel could not produce, its pinned
cycle counts, the one-binary rule, and a prefill + decode sequence carried
across calls against torch.

- Not degenerate: y varies, differs from the skip D x alone, from the scan
  without softplus on dt, and (carry_in) from the scan from h = 0; h_out
  differs from h.
- Cycles: 3 rows + 8 + T (2 + ct (4N + 5)) words carrying h in, and from h = 0
  token 0 costs 3 ct (+ ct (N + 2) storing h(0)) instead of a block
  (expected_cycles); every block is at 4N + 5 words, LOAD-bound.
- Sequence: a 3-token prefill from h = 0 then two 1-token decodes, the state
  handed over in XMEM, match one float64 scan over the 5 tokens, written
  here in mamba_ssm's selective_scan_ref form (A [C, N] = -exp(A_log),
  natural exp, state [C, N]), not the kernel's reference.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def _module(name):
    spec = importlib.util.spec_from_file_location(
        f"selective_scan_tm_{name}", Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REF = _module("reference")


def expected_cycles(  # noqa: PLR0913 -- one keyword per kernel parameter
    tokens: int,
    channels: int,
    d_state: int = 16,
    carry_in: bool = False,
    carry_out: bool = False,
    **_params: object,
) -> int:
    ct = -(-channels // 128)
    rows = tokens * ct
    block = 4 * d_state + 5
    tok = 2 + ct * block  # bc row load, the blocks, the token loop word
    head = 3 + 3 * rows + 4  # setup, softplus + delta x, the branch
    if carry_in:
        return head + tokens * tok + 1
    store0 = carry_out or tokens > 1
    tok0 = 10 + 3 * ct + 2 + (not carry_out) + store0 * ct * (d_state + 2)
    tok0 += 5 if tokens > 1 else 2
    return head + tok0 + (tokens - 1) * tok + 1


def _case(cases, name):
    (case,) = [c for c in cases if c.name == name]
    return case


def _run(kernel, cases, run_case, name):
    case = _case(cases, name)
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    ins = {
        k: torch.from_numpy(np.asarray(v, np.float64))
        for k, v in inputs_for(case, plan).tensors.items()
    }
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    return result, plan.params, ins


def _split(ins, p):
    n, lane = p["d_state"], p["bc_lane"]
    bc = ins["bc"]
    return bc[:, lane : lane + n], bc[:, lane + n : lane + 2 * n]


@pytest.mark.parametrize(
    "name",
    ["default", "decode[channels=200]", "prefill[tokens=5,channels=384,d_state=4]"],
)
def test_not_degenerate(kernel, cases, run_case, name):
    result, p, ins = _run(kernel, cases, run_case, name)
    y = np.asarray(result.outputs["y"], np.float64)
    assert y.std() > 0.05, "y is (near) constant"
    b, c = _split(ins, p)
    x, dt, a2, d = ins["x"], ins["dt"], ins["a2"], ins["d"].reshape(-1)
    h0 = ins.get("h", torch.zeros(p["d_state"], p["channels"], dtype=torch.float64))
    wrong = {
        "D x": d * x,
        "no softplus": REF.scan(x, dt, b, c, a2, d, h0, act=lambda v: v)[0],
    }
    if p["carry_in"]:
        wrong["h = 0"] = REF.scan(x, dt, b, c, a2, d, torch.zeros_like(h0))[0]
        h_out = np.asarray(result.outputs["h_out"], np.float64)
        assert not np.allclose(h_out, h0.numpy(), rtol=1e-2, atol=1e-3), "h_out equals h"
    for what, value in wrong.items():
        assert not np.allclose(y, value.numpy(), rtol=1e-2, atol=1e-3), f"y equals {what}"


def test_cycles_follow_the_formula(kernel, cases, run_case):
    """Every default-tier case: the blocks at their LOAD floor, plus token 0 and setup."""
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = {
            "d_state": 16,
            "carry_in": False,
            "carry_out": False,
            **case.values,
        }
        assert result.cycles == expected_cycles(**p), (case.name, result.cycles)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


def selective_scan_mamba(u, delta, a, b, c, d):
    """mamba_ssm's selective_scan_ref (delta_softplus=True, no z, no delta bias)
    for one sequence, written independently of reference.py: u, delta [L, C],
    A [C, N], B, C [L, N], D [C]. Returns y [L, C] and the last state [C, N]."""
    delta = torch.log1p(torch.exp(delta))  # softplus
    delta_a = torch.exp(torch.einsum("lc,cn->lcn", delta, a))
    delta_b_u = torch.einsum("lc,ln,lc->lcn", delta, b, u)
    x = torch.zeros_like(a)
    ys = []
    for i in range(u.shape[0]):
        x = delta_a[i] * x + delta_b_u[i]
        ys.append(torch.einsum("cn,n->c", x, c[i]))
    return torch.stack(ys) + u * d, x


def test_prefill_then_decode_matches_torch(kernel):
    rng = np.random.default_rng(11)
    channels, n, lane, total = 200, 16, 13, 5
    x = rng.uniform(-1, 1, (total, channels))
    dt = rng.uniform(-3, 1, (total, channels))
    bc = rng.uniform(-1, 1, (total, lane + 2 * n))
    a2 = -np.exp(rng.uniform(np.log(0.5), np.log(16.0), (n, channels))) * REF.LOG2E
    d = rng.uniform(-1, 1, channels)
    base = {"channels": channels, "d_state": n, "bc_lane": lane, "carry_out": True}
    chain = Chain(FP32)
    ys, state = [], {}
    for lo, hi in ((0, 3), (3, 4), (4, 5)):
        params = {**base, "tokens": hi - lo, "carry_in": bool(state)}
        tensors = {"x": x[lo:hi], "dt": dt[lo:hi], "bc": bc[lo:hi], "a2": a2, "d": d}
        step = chain.run(kernel, params, {**tensors, **state}, check=True)
        assert step.result.passed, step.result.describe()
        ys.append(np.asarray(step.result.outputs["y"], np.float64))
        state = {"h": step.resident["h_out"]}
    a = torch.from_numpy(a2.T * np.log(2.0))  # A [C, N]: a2 = A^T log2(e)
    y_ref, h_ref = selective_scan_mamba(
        torch.from_numpy(x),
        torch.from_numpy(dt),
        a,
        torch.from_numpy(bc[:, lane : lane + n]),
        torch.from_numpy(bc[:, lane + n : lane + 2 * n]),
        torch.from_numpy(d),
    )
    np.testing.assert_allclose(np.vstack(ys), y_ref.numpy(), rtol=1e-4, atol=1e-5)
    h_last = np.asarray(step.result.outputs["h_out"], np.float64)  # [N, C]
    np.testing.assert_allclose(h_last, h_ref.numpy().T, rtol=1e-4, atol=1e-5)
    assert np.abs(h_ref.numpy()).max() > 0.05, "the state barely moved"
