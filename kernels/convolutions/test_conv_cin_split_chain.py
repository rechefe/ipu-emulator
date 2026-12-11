"""A kxk conv whose cin is neither <= 128 nor a multiple of 128 (conv2d_tm
refuses it: cin_ok), done as two token-major tensors chained through the
residual input:

    y = conv2d_tm(x[:, :, :128], w[:, :128], bias)
    y = act(conv2d_tm(x[:, :, 128:], w[:, 128:], 0, r=y))

against torch conv2d in float64. The act applies on the last call only. The
summed cycles equal the two calls' ``expected_cycles``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

HERE = Path(__file__).parent
CONV = HERE / "conv2d_tm"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CYCLES = _load(CONV / "test_conv2d_tm.py", "split_conv2d_tm_test").expected_cycles


def _wb(w, b):
    """torch weight [cout, cin, kh, kw] + bias -> [cout, cin*kh*kw + 1]."""
    return np.concatenate([w.reshape(w.shape[0], -1), b[:, None]], 1).astype(np.float32)


def run_split(x, w, b, act, geo):
    h, wd, cin = x.shape
    cout, _, k, _ = w.shape
    chain = Chain(ElementFormat.FP32)
    kernel = load_manifest(CONV)
    base = {"h_in": h, "w_in": wd, "kh": k, "kw": k, "ph": 1, "pw": 1, "cout": cout}
    pa = {**base, "cin": 128, "act": 0, "residual": False}
    pb = {**base, "cin": cin - 128, "act": act, "residual": True}
    a = chain.run(
        kernel,
        pa,
        {"x": x[:, :, :128].astype(np.float32), "wb": _wb(w[:, :128], b)},
        check=True,
    )
    assert a.result.passed, a.result.describe()
    bs = chain.run(
        kernel,
        pb,
        {
            "x": x[:, :, 128:].astype(np.float32),
            "wb": _wb(w[:, 128:], np.zeros(cout)),
            "r": a.resident["y"],
        },
        check=True,
    )
    assert bs.result.passed, bs.result.describe()
    full = {k: v for k, v in pa.items()}
    cyc = (a.result.cycles, bs.result.cycles)
    want = (CYCLES({**full, "sh": 1, "sw": 1}), CYCLES({**pb, "sh": 1, "sw": 1}))
    return np.asarray(bs.result.outputs["y"], np.float64).reshape(h, wd, cout), cyc, want


@pytest.mark.parametrize(
    "cin,cout,act", [(144, 96, 0), (192, 64, 2)], ids=["144to96", "192to64_silu"]
)
def test_cin_split_chain_matches_torch(cin, cout, act):
    rng = np.random.default_rng(cin)
    h = wd = 5
    x = rng.uniform(-1, 1, (h, wd, cin)).astype(np.float32).astype(np.float64)
    w = rng.uniform(-0.1, 0.1, (cout, cin, 3, 3)).astype(np.float32).astype(np.float64)
    b = rng.uniform(-0.3, 0.3, cout).astype(np.float32).astype(np.float64)
    got, cyc, want_cyc = run_split(x, w, b, act, None)
    ref = F.conv2d(
        torch.from_numpy(x).permute(2, 0, 1)[None],
        torch.from_numpy(w),
        torch.from_numpy(b),
        padding=1,
    )[0].permute(1, 2, 0)
    ref = (F.silu(ref) if act == 2 else ref).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-5)
    assert ref.std() > 0.05
    assert cyc == want_cyc, (cyc, want_cyc)
    print(f"cin {cin} -> {cout}: cycles {cyc} = {sum(cyc)} (expected {sum(want_cyc)})")
