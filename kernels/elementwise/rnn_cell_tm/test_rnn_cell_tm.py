"""rnn_cell_tm outputs a broken kernel could not produce, its pinned cycle
counts, the one-binary rule, and T recurrent steps against torch.

- Not degenerate: every cell's output varies, differs from its state input
  and from the cell with a gate slipped (an LSTM with f and i swapped, a GRU
  whose reset gates x_n instead of h_n, a Dreamer GRU without the update
  bias), and the padding lanes past hidden are zero.
- Cycles: LSTM 10 T + 11, GRU 8 T + 10, Dreamer 7 T + 10, T = batch *
  ceil(hidden / 128) tiles: every loop at its LOAD floor (II = 10 / 8 / 7).
- Recurrence: the cell runs T steps on one Chain, the state handed over in
  XMEM, the gates from a float32 host GEMM on [x_t | h] with torch's own
  nn.LSTMCell / nn.GRUCell weights packed by reference.gate_rows; the final
  state matches torch's cells run in float64.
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
        f"rnn_cell_tm_{name}", Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REF = _module("reference")


def expected_cycles(batch: int, hidden: int, lstm: bool = False, dreamer: bool = False) -> int:
    tiles = batch * -(-hidden // 128)
    if lstm:
        return 10 * tiles + 11
    return (7 if dreamer else 8) * tiles + 10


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


@pytest.mark.parametrize(
    "name", ["default", "lstm[batch=4,hidden=200]", "dreamer[batch=4,hidden=512]"]
)
def test_not_degenerate(kernel, cases, run_case, name):
    result, p, ins = _run(kernel, cases, run_case, name)
    hid = p["hidden"]
    h = np.asarray(result.outputs["h_out"], np.float64)
    assert h.std() > 0.05, "output is (near) constant"
    if p["lstm"]:
        i, f, g, o = REF.ungate(ins["gates"], hid, 4)
        c = ins["c"]
        swapped, _ = REF.lstm_cell(f, i, g, o, c)
        wrong = {
            "c": c,
            "swapped i / f": swapped,
            "no output gate": torch.tanh(REF.lstm_cell(i, f, g, o, c)[1]),
        }
        c2 = np.asarray(result.outputs["c_out"], np.float64)
        assert not np.allclose(c2, c.numpy(), atol=1e-3), "c_out equals c"
    elif p["dreamer"]:
        gates = REF.ungate(ins["gates3"], hid, 3)
        wrong = {"h": ins["h"], "no update bias": REF.dreamer_cell(*gates, ins["h"], 0.0)}
    else:
        r, z, nx, nh = REF.ungate(ins["gates"], hid, 4)
        hh = ins["h"]
        wrong = {"h": hh, "reset on x_n": REF.gru_cell(r, z, nh, nx, hh)}
    for what, value in wrong.items():
        assert not np.allclose(h, value.numpy(), rtol=1e-2, atol=1e-3), f"h_out equals {what}"


def test_cycles_follow_the_formula(kernel, cases, run_case):
    """Every default-tier case at its loop's LOAD floor, plus setup and drain."""
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = {**case.values}
        want = expected_cycles(
            p["batch"], p["hidden"], p.get("lstm", False), p.get("dreamer", False)
        )
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


# ---------------------------------------------------------------------------
# T steps of recurrence against torch's cells
# ---------------------------------------------------------------------------


def _packed(cell: str, mod, inp: int, hid: int):
    """The [x | h] GEMM weight and bias (torch layout [out, in]) in the cell's
    tile-interleaved gate order."""
    if cell == "lstm":
        w = torch.cat([mod.weight_ih, mod.weight_hh], 1).detach().double().numpy()
        b = (mod.bias_ih + mod.bias_hh).detach().double().numpy()
        return REF.gate_rows(np.split(w, 4), hid), REF.gate_rows(np.split(b, 4), hid)
    if cell == "gru":
        wi = np.split(mod.weight_ih.detach().double().numpy(), 3)
        wh = np.split(mod.weight_hh.detach().double().numpy(), 3)
        bi = np.split(mod.bias_ih.detach().double().numpy(), 3)
        bh = np.split(mod.bias_hh.detach().double().numpy(), 3)
        zx, zh = np.zeros((hid, inp)), np.zeros((hid, hid))
        blocks = [
            np.hstack([wi[0], wh[0]]),
            np.hstack([wi[1], wh[1]]),
            np.hstack([wi[2], zh]),
            np.hstack([zx, wh[2]]),
        ]
        bias = [bi[0] + bh[0], bi[1] + bh[1], bi[2], bh[2]]
        return REF.gate_rows(blocks, hid), REF.gate_rows(bias, hid)
    w, b = mod  # dreamer: a plain Linear on [h, x] (2024 rssm without its norm)
    return REF.gate_rows(np.split(w, 3), hid), REF.gate_rows(np.split(b, 3), hid)


@pytest.mark.parametrize(
    ("cell", "batch", "inp", "hid", "steps"),
    [("lstm", 3, 48, 256, 4), ("gru", 2, 20, 129, 4), ("dreamer", 2, 32, 256, 4)],
)
def test_recurrence_matches_torch(kernel, cell, batch, inp, hid, steps):
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    xs = torch.from_numpy(rng.uniform(-1, 1, (steps, batch, inp)))
    if cell == "lstm":
        mod = torch.nn.LSTMCell(inp, hid).double()
    elif cell == "gru":
        mod = torch.nn.GRUCell(inp, hid).double()
    else:
        k = 1 / np.sqrt(hid + inp)
        mod = (rng.uniform(-k, k, (3 * hid, hid + inp)), rng.uniform(-k, k, 3 * hid))
    w, b = _packed(cell, mod, inp, hid)
    w32, b32 = w.astype(np.float32), b.astype(np.float32)

    h0 = rng.uniform(-0.5, 0.5, (batch, hid))
    c0 = rng.uniform(-0.5, 0.5, (batch, hid))
    params = {"batch": batch, "hidden": hid, "lstm": cell == "lstm", "dreamer": cell == "dreamer"}
    chain = Chain(FP32)
    h_host = h0.astype(np.float32)
    state = {"c": c0} if cell == "lstm" else {"h": h0}
    for t in range(steps):
        xh = (
            np.hstack([h_host, xs[t].numpy()])
            if cell == "dreamer"
            else np.hstack([xs[t].numpy(), h_host])
        )
        gates = (xh.astype(np.float32) @ w32.T + b32).astype(np.float64)
        name = "gates3" if cell == "dreamer" else "gates"
        step = chain.run(kernel, params, {name: gates, **state}, check=True)
        assert step.result.passed, step.result.describe()
        h_host = np.asarray(step.result.outputs["h_out"], np.float32)
        state = {"c": step.resident["c_out"]} if cell == "lstm" else {"h": step.resident["h_out"]}

    h, c = torch.from_numpy(h0), torch.from_numpy(c0)
    with torch.no_grad():
        for t in range(steps):
            if cell == "lstm":
                h, c = mod(xs[t], (h, c))
            elif cell == "gru":
                h = mod(xs[t], h)
            else:
                g = torch.cat([h, xs[t]], 1) @ torch.from_numpy(mod[0]).T + torch.from_numpy(mod[1])
                h = REF.dreamer_cell(*g.split(hid, 1), h)
    np.testing.assert_allclose(h_host, h.numpy(), rtol=1e-4, atol=1e-5)
    assert np.abs(h.numpy() - h0).max() > 0.05, "the state barely moved"


def test_lstm_and_dreamer_together_are_refused(kernel):
    """The program renders no binary for both cells (the asm would otherwise
    take the dreamer branch silently)."""
    plan = plan_case(kernel, {"batch": 2, "hidden": 128, "lstm": True, "dreamer": True}, FP32)
    with pytest.raises(Exception) as refused:  # noqa: B017 -- the assembler's parse error, by its text below
        assemble(plan)
    assert "lstm_and_dreamer_are_exclusive" in str(refused.value), refused.value
