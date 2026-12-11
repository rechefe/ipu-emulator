"""An MBConv with squeeze-excite on channel-major planes, one Chain, against
torch in float64 (12 x 12, 8 -> 32 -> 8 channels):

    x tm -> cm_tm_convert -> pwconv2d_cm expand (silu) -> dwconv2d_cm k3 (silu)
    -> se_cm pool -> gemm_tm FC1 (silu) -> gemm_tm FC2 -> se_cm fold
    -> pwconv2d_cm project (+ the skip) -> cm_tm_convert -> y tm

gemm_tm is kernels/linear's (a declared use: FAMILY_DEPS convolutions ->
linear). The SE gate is folded into the project's weights (se_cm fold), so
the project convolves x * sigmoid(z) without a per-channel multiply pass.
After every cm stage the pad ring (and the plane's tail) is read back from
XMEM and must be exactly zero.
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
from ipu_harness.registry import kernel_tree
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
H = W = 12
CIN, EXP, SQ = 8, 32, 8  # SE squeeze width 8
PAD = 1


def _load(path):
    spec = importlib.util.spec_from_file_location(f"mbconv_cm_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _load(HERE / "pwconv2d_cm" / "pack.py")
PARAMS = {"h": H, "w": W, "pad": PAD}


def _f32(a):
    return np.asarray(a, np.float32).astype(np.float64)


def assert_ring_zero(chain, resident, channels, stage):
    """Every element of the cm plane that is not a pixel is exactly 0."""
    rows = chain.read(resident)
    flat = rows.reshape(channels, -1)
    keep = np.ones(flat.shape[1], bool)
    keep[PACK.pixel_index(PARAMS).ravel()] = False
    assert not flat[:, keep].any(), f"{stage}: the pad ring / plane tail is not zero"
    assert flat[:, ~keep].any(), f"{stage}: the pixels are all zero"


GROUPS = 4


def reference(x, p, gn=False):
    """x [h, w, c] token-major -> y [h, w, c]."""
    xc = torch.from_numpy(x).permute(2, 0, 1)
    t = lambda a: torch.from_numpy(a)  # noqa: E731
    e = torch.einsum("oc,chw->ohw", t(p["w1"]), xc) + t(p["b1"])[:, None, None]
    if gn:
        e = F.group_norm(e[None], GROUPS, t(p["g1"]), t(p["be1"]), 1e-5)[0]
    e = F.silu(e)
    d = F.conv2d(e[None], t(p["wd"]).reshape(EXP, 1, 3, 3), t(p["bd"]), padding=1, groups=EXP)[0]
    if gn:
        d = F.group_norm(d[None], GROUPS, t(p["g2"]), t(p["be2"]), 1e-5)[0]
    d = F.silu(d)
    pooled = d.mean(dim=(1, 2))
    z = t(p["w3"]) @ F.silu(t(p["w2"]) @ pooled + t(p["b2"])) + t(p["b3"])
    s = torch.sigmoid(z)
    y = torch.einsum("oc,chw->ohw", t(p["w4"]), d * s[:, None, None]) + t(p["b4"])[:, None, None]
    return (y + xc).permute(1, 2, 0).numpy()


def make_case(seed):
    rng = np.random.default_rng(seed)
    p = {
        "w1": rng.uniform(-0.5, 0.5, (EXP, CIN)),
        "b1": rng.uniform(-0.2, 0.2, EXP),
        "wd": rng.uniform(-0.3, 0.3, (EXP, 9)),
        "bd": rng.uniform(-0.2, 0.2, EXP),
        "w2": rng.uniform(-0.5, 0.5, (SQ, EXP)),
        "b2": rng.uniform(-0.2, 0.2, SQ),
        "w3": rng.uniform(-1.5, 1.5, (EXP, SQ)),
        "b3": rng.uniform(-0.5, 0.5, EXP),
        "w4": rng.uniform(-0.3, 0.3, (CIN, EXP)),
        "g1": rng.uniform(0.5, 1.5, EXP),
        "be1": rng.uniform(-0.5, 0.5, EXP),
        "g2": rng.uniform(0.5, 1.5, EXP),
        "be2": rng.uniform(-0.5, 0.5, EXP),
        "b4": rng.uniform(-0.2, 0.2, CIN),
    }
    p = {k: _f32(v) for k, v in p.items()}
    x = _f32(rng.uniform(-1.0, 1.0, (H, W, CIN)))
    return x, p


def run_chain(x, p, gn=False):
    chain = Chain(FP32)
    conv = HERE
    lin = kernel_tree() / "linear" / "gemm_tm"
    cyc = {}

    def normalize(step, name, gamma, beta, x):
        s = step(
            name,
            load_manifest(kernel_tree() / "normalize" / "groupnorm_cm"),
            {"channels": EXP, "groups": GROUPS, "h": H, "w": W, "pad": PAD, "act": 3},
            {"x": x, "gamma": gamma.astype(np.float32), "beta": beta.astype(np.float32)},
        )
        assert_ring_zero(chain, s.resident["y"], EXP, name)
        return s.resident["y"]

    def step(name, kernel, params, inputs):
        s = chain.run(kernel, params, inputs, check=True)
        assert s.result.passed, f"{name}: {s.result.describe()}"
        cyc[name] = s.result.cycles
        return s

    plane = {"h": H, "w": W, "pad": PAD}
    to_cm = step(
        "to_cm",
        load_manifest(conv / "cm_tm_convert"),
        {"channels": CIN, **plane, "to_cm": True},
        {"x_tm": x.astype(np.float32)},
    )
    x_cm = chain.hold(to_cm.resident["y_cm"])
    assert_ring_zero(chain, x_cm, CIN, "to_cm")

    wb1 = np.concatenate([p["w1"], p["b1"][:, None]], 1).astype(np.float32)
    expand = step(
        "expand",
        load_manifest(conv / "pwconv2d_cm"),
        {"cin": CIN, "cout": EXP, **plane, "act": 0 if gn else 1},
        {"x": x_cm, "wb": wb1},
    )
    assert_ring_zero(chain, expand.resident["y"], EXP, "expand")
    e_cm = expand.resident["y"]
    if gn:
        e_cm = normalize(step, "gn1", p["g1"], p["be1"], e_cm)

    wbd = np.concatenate([p["wd"], p["bd"][:, None]], 1).astype(np.float32)
    dw = step(
        "dw",
        load_manifest(conv / "dwconv2d_cm"),
        {"channels": EXP, **plane, "k": 3, "act": 0 if gn else 1},
        {"x": e_cm, "wb": wbd},
    )
    d_cm = dw.resident["y"]
    if gn:
        d_cm = normalize(step, "gn2", p["g2"], p["be2"], d_cm)
    d_cm = chain.hold(d_cm)
    assert_ring_zero(chain, d_cm, EXP, "dw")

    pool = step(
        "pool",
        load_manifest(conv / "se_cm"),
        {"channels": EXP, "fold": False, **plane},
        {"x": d_cm},
    )
    gemm = load_manifest(lin)
    fc1 = step(
        "fc1",
        gemm,
        {"tokens": 1, "in_features": EXP, "out_features": SQ, "has_bias": True, "act_out": 1},
        {"x": pool.resident["p"], "w": p["w2"].astype(np.float32), "b": p["b2"].astype(np.float32)},
    )
    fc2 = step(
        "fc2",
        gemm,
        {"tokens": 1, "in_features": SQ, "out_features": EXP, "has_bias": True},
        {"x": fc1.resident["y"], "w": p["w3"].astype(np.float32), "b": p["b3"].astype(np.float32)},
    )
    wb4 = np.concatenate([p["w4"], p["b4"][:, None]], 1).astype(np.float32)
    fold = step(
        "fold",
        load_manifest(conv / "se_cm"),
        {"channels": EXP, "fold": True, "cout": CIN, **plane},
        {"z": fc2.resident["y"], "wb": wb4},
    )
    project = step(
        "project",
        load_manifest(conv / "pwconv2d_cm"),
        {"cin": EXP, "cout": CIN, **plane, "res": True},
        {"x": d_cm, "wb": fold.resident["wbs"], "r": x_cm},
    )
    assert_ring_zero(chain, project.resident["y"], CIN, "project")
    out = step(
        "to_tm",
        load_manifest(conv / "cm_tm_convert"),
        {"channels": CIN, **plane},
        {"x_cm": project.resident["y"]},
    )
    return np.asarray(out.result.outputs["y_tm"], np.float64).reshape(H, W, CIN), cyc


@pytest.mark.parametrize("gn", [False, True], ids=["plain", "groupnorm"])
def test_the_mbconv_chain_matches_torch(gn):
    x, p = make_case(7)
    got, cyc = run_chain(x, p, gn)
    want = reference(x, p, gn)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-5)
    assert want.std() > 0.1 and not np.allclose(want, x, atol=1e-2)
    print(f"mbconv cm chain (groupnorm={gn}) cycles {cyc} = {sum(cyc.values())}")
