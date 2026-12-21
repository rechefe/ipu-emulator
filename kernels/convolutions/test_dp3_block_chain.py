"""One DP3 ``ConditionalResidualBlock1D`` on one Chain, every step on the
emulator, against torch in float64:

    gemv_act (Mish(cond) -> Linear 384 -> 2C: FiLM scale, bias)
    conv1d_tm (k = 5, pad 2) -> groupnorm_mish_tm (8 groups, FiLM)
    conv1d_tm (k = 5, pad 2) -> groupnorm_mish_tm (no FiLM)
    + the residual (the block's input, or a 1x1 conv1d_tm of it when
      the channel counts differ)

at the real DP3 shape: 512 channels, T = 16 (a ``down0.1`` block), and the
first block, action dim 26 -> 512, with its 1x1 residual convolution. The
encoder's ``scale`` / ``bias`` (its first and next C outputs) are
groupnorm_mish_tm's FiLM rows in place; each convolution's ``y`` is the next
norm's ``x``, with no host copy. Each step's cycles are held to its
kernel's formula (``expected_cycles`` of conv1d_tm and gemv_act, the
``DP3_CYCLES`` pins of groupnorm_mish_tm); the residual add (not priced in
the mapping) is only bounded by its header's 4 cycles a row.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
KERNELS = HERE.parent
T, C, GROUPS, COND, K, PAD = 16, 512, 8, 384, 5, 2
EPS = 9.999999747378752e-06  # 1e-5 as FP32 holds it (what the kernel takes)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_dp3_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CYC_CONV = _load(HERE / "conv1d_tm" / "test_conv1d_tm.py", "conv_test").expected_cycles
CYC_GEMV = _load(KERNELS / "linear" / "gemv_act" / "test_gemv_act.py", "gemv_test").expected_cycles
GN_TEST = _load(KERNELS / "normalize" / "groupnorm_mish_tm" / "test_act_and_cycles.py", "gn_test")
#: groupnorm_mish_tm's cycles at 512 channels, T = 16: 512 with FiLM, 377 without
GN_FILM, GN_PLAIN = GN_TEST.DP3_CYCLES["default"], 377


def as_layout(resident, kernel, name):
    """``resident`` read through ``kernel``'s pack of tensor ``name``. groupnorm_mish_tm's
    ``gn_rows`` / ``gn_vec`` at ``w64 = 0`` are the harness's row-major default,
    the very rows conv1d_tm and gemv_act write (pack ``None``): the same rows,
    named by the consumer's pack, no copy."""
    tensor = load_manifest(KERNELS / kernel).tensors[name]
    assert tensor.pack is not None
    return replace(resident, pack=tensor.pack, parent=resident)  # live while it is


def relabel(resident):
    """The same rows with no pack (conv1d_tm's / residual_add_rows' default)."""
    return replace(resident, pack=None, parent=resident)


def f32(rng, *shape, lim):
    return rng.uniform(-lim, lim, shape).astype(np.float32)


@pytest.mark.parametrize("cin", [C, 26])
def test_the_block_matches_torch(cin):  # noqa: PLR0915 one linear scenario
    rng = np.random.default_rng(cin)
    x = rng.normal(0, 1, (T, cin)).astype(np.float32)
    cond = rng.normal(0, 1, (1, COND)).astype(np.float32)
    w1, b1 = f32(rng, C, cin, K, lim=1 / math.sqrt(cin * K)), f32(rng, C, lim=0.1)
    w2, b2 = f32(rng, C, C, K, lim=1 / math.sqrt(C * K)), f32(rng, C, lim=0.1)
    wf, bf = f32(rng, 2 * C, COND, lim=1 / math.sqrt(COND)), f32(rng, 2 * C, lim=0.1)
    gn = {f"{n}{i}": rng.uniform(0.5, 1.5, C).astype(np.float32) for n in ("g",) for i in (1, 2)}
    gn |= {f"b{i}": f32(rng, C, lim=0.3) for i in (1, 2)}
    wr, br = f32(rng, C, cin, 1, lim=1 / math.sqrt(cin)), f32(rng, C, lim=0.1)

    chain, cycles = Chain(FP32), {}

    def step(label, formula, name, params, inputs):
        s = chain.run(load_manifest(KERNELS / name), params, inputs, check=True)
        assert s.result.passed, f"{label}: {s.result.describe()}"
        if formula is not None:
            assert s.result.cycles == formula, (label, s.result.cycles, formula)
        for res in s.resident.values():
            chain.hold(res)
        cycles[label] = s.result.cycles
        return s

    conv = "convolutions/conv1d_tm"
    gn_name = "normalize/groupnorm_mish_tm"
    film = step(
        "film encoder", CYC_GEMV(1, COND, 2 * C, 2, 0), "linear/gemv_act",
        {"batch": 1, "in_features": COND, "out_features": 2 * C, "act_in": 2, "act_out": 0},
        {"x": cond, "w": wf, "b": bf},
    )  # fmt: skip
    rows = C // 128  # tiles: scale is the first rows, bias the next
    gnk = "normalize/groupnorm_mish_tm"
    scale = as_layout(film.resident["y"].slice(0, rows), gnk, "scale")
    bias = as_layout(film.resident["y"].slice(rows, rows), gnk, "bias")

    c1 = step(
        "conv1", CYC_CONV(cin, C, T, K, 1, PAD), conv,
        {"cin": cin, "cout": C, "t_in": T, "k": K, "stride": 1, "pad": PAD},
        {"x": x, "w": w1, "b": b1},
    )  # fmt: skip
    gp = {"channels": C, "T": T, "groups": GROUPS, "eps": EPS, "act": 2, "w64": 0}
    n1 = step(
        "groupnorm+mish+FiLM", GN_FILM, gn_name, {**gp, "film": True},
        {"x": as_layout(c1.resident["y"], gnk, "x"), "gamma": gn["g1"], "beta": gn["b1"], "scale": scale, "bias": bias},
    )  # fmt: skip
    c2 = step(
        "conv2", CYC_CONV(C, C, T, K, 1, PAD), conv,
        {"cin": C, "cout": C, "t_in": T, "k": K, "stride": 1, "pad": PAD},
        {"x": relabel(n1.resident["y"]), "w": w2, "b": b2},
    )  # fmt: skip
    n2 = step(
        "groupnorm+mish", GN_PLAIN, gn_name, {**gp, "film": False},
        {"x": as_layout(c2.resident["y"], gnk, "x"), "gamma": gn["g2"], "beta": gn["b2"], "scale": scale, "bias": bias},
    )  # fmt: skip
    if cin == C:
        res = x.reshape(T * C // 128, 128)  # row t * 4 + j, as the add reads it
    else:
        res = step(
            "residual 1x1 conv", CYC_CONV(cin, C, T, 1, 1, 0), conv,
            {"cin": cin, "cout": C, "t_in": T, "k": 1, "stride": 1, "pad": 0},
            {"x": x, "w": wr, "b": br},
        ).resident["y"]  # fmt: skip
    ct = C // 128
    out = step(
        "residual add", None, "elementwise/residual_add_rows",
        {"tokens": 128, "channels": T * ct, "per_row": 1},
        {"a": relabel(n2.resident["y"]), "b": res},
    )  # fmt: skip
    assert cycles["residual add"] <= 4 * T * ct + 20

    # torch, float64
    t = lambda a: torch.from_numpy(np.asarray(a)).double()  # noqa: E731
    F = torch.nn.functional

    def conv1d(v, w, b, pad):
        return F.conv1d(v.T[None], t(w), t(b), padding=pad)[0].T

    def norm_mish(v, g, b):
        return F.mish(F.group_norm(v.T[None], GROUPS, t(g), t(b), EPS)[0].T)

    embed = F.linear(F.mish(t(cond)), t(wf), t(bf))[0]
    h = norm_mish(conv1d(t(x), w1, b1, PAD), gn["g1"], gn["b1"])
    h = embed[:C][None] * h + embed[C:][None]
    h = norm_mish(conv1d(h, w2, b2, PAD), gn["g2"], gn["b2"])
    want = h + (t(x) if cin == C else conv1d(t(x), wr, br, 0))

    got = np.asarray(out.result.outputs["y"], np.float64).reshape(T, C)
    np.testing.assert_allclose(got, want.numpy(), rtol=2e-4, atol=5e-5)
    # not degenerate: FiLM is not the identity and the block moves the stream
    assert np.abs(embed[:C].numpy() - 1).max() > 0.01
    assert np.abs(got - (t(x).numpy() if cin == C else 0)).max() > 0.05, "the block does nothing"
    err = np.abs(got - want.numpy()).max()
    print(f"dp3 block cin={cin}: cycles {cycles}, total {sum(cycles.values())}, max err {err:.2e}")
