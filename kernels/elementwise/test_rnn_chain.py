"""Recurrent cells on one Chain: the gate GEMM (kernels/linear/gemm_tm) ->
rnn_cell_tm for several steps, against torch's own cells in float64.

The GEMM is two gemm_tm calls a step with no host copy: h W_hh^T (+ bias)
on the cell's resident h_out, then x W_ih^T with that product as the
residual seed (has_residual), which writes the cell's gate tensor. Both
weights' output rows are permuted tile-interleaved by
rnn_cell_tm/reference.gate_rows. For the PyTorch GRU the h call's nx rows and
the x call's nh rows are zero, so one [x | h] GEMM would do the same 4 H
outputs (the cell needs h W_hn apart from x W_in: r gates only it).
DreamerV3's 2023 GRU (``nets.py`` RSSM._gru at c64680b: Linear with
norm='layer', no bias, LayerNorm eps 1e-3 over all 3 deter units) puts
kernels/normalize/layernorm_rows between the GEMM and the cell (gamma / beta
permuted the same way; LayerNorm is permutation-invariant); the cell adds
the update gate's -1. The permutation argument needs deter % 128 == 0:
otherwise gate_rows pads each gate's last tile, the padding lanes sit
between real features, and LayerNorm over the first 3 deter lanes would
count padding and miss real units. The test asserts it.

Cross-family use: linear (gemm_tm) and normalize (layernorm_rows), declared
in kernels/families.bzl FAMILY_DEPS["elementwise"].
"""

from __future__ import annotations

import importlib.util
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


def _ref():
    path = HERE / "rnn_cell_tm" / "reference.py"
    spec = importlib.util.spec_from_file_location("rnn_cell_tm_reference_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REF = _ref()
GEMM = load_manifest(KERNELS / "linear" / "gemm_tm")
CELL = load_manifest(HERE / "rnn_cell_tm")
LN = load_manifest(KERNELS / "normalize" / "layernorm_rows")


def _step_gemm(chain, tokens, x, w, b=None, r=None):
    params = {
        "tokens": tokens,
        "in_features": w.shape[1],
        "out_features": w.shape[0],
        "has_bias": b is not None,
        "has_residual": r is not None,
    }
    ins = {"x": x, "w": w}
    if b is not None:
        ins["b"] = b
    if r is not None:
        ins["r"] = r
    step = chain.run(GEMM, params, ins, check=True)
    assert step.result.passed, step.result.describe()
    return step


@pytest.mark.parametrize(
    ("cell", "batch", "inp", "hid", "steps"), [("lstm", 2, 48, 256, 3), ("gru", 2, 20, 128, 3)]
)
def test_gemm_then_cell_matches_torch(cell, batch, inp, hid, steps):
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    xs = rng.uniform(-1, 1, (steps, batch, inp))
    mod = (torch.nn.LSTMCell if cell == "lstm" else torch.nn.GRUCell)(inp, hid).double()
    wi = mod.weight_ih.detach().numpy()
    wh = mod.weight_hh.detach().numpy()
    bi = mod.bias_ih.detach().numpy()
    bh = mod.bias_hh.detach().numpy()
    if cell == "lstm":
        w_x = REF.gate_rows(np.split(wi, 4), hid)
        w_h = REF.gate_rows(np.split(wh, 4), hid)
        b_h = REF.gate_rows(np.split(bi + bh, 4), hid)
    else:
        wix, whx = np.split(wi, 3), np.split(wh, 3)
        bix, bhx = np.split(bi, 3), np.split(bh, 3)
        zx, zh = np.zeros((hid, inp)), np.zeros((hid, hid))
        w_x = REF.gate_rows([wix[0], wix[1], wix[2], zx], hid)
        w_h = REF.gate_rows([whx[0], whx[1], zh, whx[2]], hid)
        b_h = REF.gate_rows([bix[0] + bhx[0], bix[1] + bhx[1], bix[2], bhx[2]], hid)
    h0 = rng.uniform(-0.5, 0.5, (batch, hid))
    c0 = rng.uniform(-0.5, 0.5, (batch, hid))

    chain = Chain(FP32)
    h_in, state = h0, ({"c": c0} if cell == "lstm" else {})
    held_now = []
    for t in range(steps):
        hw = _step_gemm(chain, batch, h_in, w_h, b=b_h)
        gates = _step_gemm(chain, batch, xs[t], w_x, r=hw.resident["y"])
        ins = {"gates": gates.resident["y"], **state}
        if cell == "gru":
            ins["h"] = h_in
        out = chain.run(
            CELL, {"batch": batch, "hidden": hid, "lstm": cell == "lstm"}, ins, check=True
        )
        assert out.result.passed, out.result.describe()
        for held in held_now:
            chain.release(held)
        h_in = chain.hold(out.resident["h_out"])
        held_now = [h_in]
        if cell == "lstm":
            state = {"c": chain.hold(out.resident["c_out"])}
            held_now.append(state["c"])
    h_ipu = np.asarray(out.result.outputs["h_out"], np.float64)

    h, c = torch.from_numpy(h0), torch.from_numpy(c0)
    with torch.no_grad():
        for t in range(steps):
            x = torch.from_numpy(xs[t])
            if cell == "lstm":
                h, c = mod(x, (h, c))
            else:
                h = mod(x, h)
    np.testing.assert_allclose(h_ipu, h.numpy(), rtol=1e-4, atol=2e-5)
    assert np.abs(h.numpy() - h0).max() > 0.05


def test_dreamer_2023_gemm_layernorm_cell():
    """GRU with LayerNorm (DreamerV3 2023): gemm_tm x2 -> layernorm_rows -> cell."""
    batch, inp, deter, steps, eps = 2, 32, 256, 2, 1e-3
    assert deter % 128 == 0, "LayerNorm over gate_rows' layout needs whole tiles"
    rng = np.random.default_rng(5)
    k = 1 / np.sqrt(deter + inp)
    w = rng.uniform(-k, k, (3 * deter, deter + inp))  # on [deter, x], no bias (norm='layer')
    gamma = rng.uniform(0.5, 1.5, 3 * deter)
    beta = rng.uniform(-0.5, 0.5, 3 * deter)
    w_h = REF.gate_rows(np.split(w[:, :deter], 3), deter)
    w_x = REF.gate_rows(np.split(w[:, deter:], 3), deter)
    g_p = REF.gate_rows(np.split(gamma, 3), deter)
    b_p = REF.gate_rows(np.split(beta, 3), deter)
    xs = rng.uniform(-1, 1, (steps, batch, inp))
    h0 = rng.uniform(-0.5, 0.5, (batch, deter))

    chain = Chain(FP32)
    h_in = h0
    for t in range(steps):
        hw = _step_gemm(chain, batch, h_in, w_h)
        pre = _step_gemm(chain, batch, xs[t], w_x, r=hw.resident["y"])
        ln = chain.run(
            LN,
            {"batch": batch, "features": 3 * deter, "eps": float(np.float32(eps))},
            {"x": pre.resident["y"], "gamma": g_p, "beta": b_p},
            check=True,
        )
        assert ln.result.passed, ln.result.describe()
        out = chain.run(
            CELL,
            {"batch": batch, "hidden": deter, "dreamer": True},
            {"gates3": ln.resident["y"], "h": h_in},
            check=True,
        )
        assert out.result.passed, out.result.describe()
        if t:
            chain.release(h_in)
        h_in = chain.hold(out.resident["h_out"])
    h_ipu = np.asarray(out.result.outputs["h_out"], np.float64)

    h = torch.from_numpy(h0)
    eps32 = float(np.float32(eps))
    for t in range(steps):
        x = torch.cat([h, torch.from_numpy(xs[t])], 1) @ torch.from_numpy(w).T
        x = torch.nn.functional.layer_norm(x, (3 * deter,), eps=eps32)
        x = x * torch.from_numpy(gamma) + torch.from_numpy(beta)
        reset, cand, update = x.split(deter, 1)
        h = REF.dreamer_cell(reset, cand, update, h)
    np.testing.assert_allclose(h_ipu, h.numpy(), rtol=1e-4, atol=2e-5)
    assert np.abs(h.numpy() - h0).max() > 0.05
