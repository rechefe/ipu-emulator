"""Windowed self-attention (Hiera / Swin) on many windows a call:
attn_scores_win -> attn_softmax_tm -> attn_v_win equals torch's windowed
attention (float64), and on SAM 2 Hiera-T's windowed stages it beats
today's per-window path (gemm_tm cm_out K^T / V^T -> attn_scores_hd ->
attn_softmax_tm -> attn_v_hd), counting the token-major K / V projections the
new path reads instead of the cm_out ones.

Q, K and V are token-major in window order (gather_rows' partition), heads
at stride head_dim. The old and new costs are the kernels' pinned header
formulas (each kernel's own test checks them against the emulator); one
window of stages 1 and 2 runs both paths here.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
LANES = 128


def _load(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_win_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load(HERE / "attn_scores_win" / "gen.py", "gen")
HD = _load(HERE / "attn_scores_hd" / "gen.py", "hdgen")
GEMM = _load(HERE.parent / "linear" / "gemm_tm" / "test_gemm_tm.py", "gemm")
SH = _load(HERE / "attn_scores_hd" / "test_attn_scores_hd.py", "sh")
SM = _load(HERE / "attn_softmax_tm" / "test_attn_softmax_tm.py", "sm")
VH = _load(HERE / "attn_v_hd" / "test_attn_v_hd.py", "vh")
SW = _load(HERE / "attn_scores_win" / "test_attn_scores_win.py", "sw")
VW = _load(HERE / "attn_v_win" / "test_attn_v_win.py", "vw")

#: SAM 2 Hiera-T (1024^2) windowed blocks: (heads, head_dim, window tokens,
#: windows, blocks). Stage 3 (14x14 = 196 keys, 4 heads) stays on today's
#: path: past 128 keys the dot orientation costs 1.5x (straddling heads).
HIERA = {
    "stage1": (1, 96, 64, 1024, 1),
    "stage2": (2, 96, 16, 1024, 2),
    "stage4": (8, 96, 49, 25, 2),
}

#: Pinned per-block cycles (old, new) and the new path's parts.
PINNED = {
    "stage1": (27_287_552, 21_965_088),
    "stage2": (21_191_680, 12_591_128),
    "stage4": (13_647_650, 12_918_152),
}


def windowed(q, k, v, heads, d, n):
    """torch float64: softmax(q k^T / sqrt(d)) v inside each window of n tokens."""
    lq = q.shape[0]

    def split(x):
        return torch.from_numpy(x).double().reshape(lq // n, n, heads, d).permute(0, 2, 1, 3)

    s = split(q) @ split(k).transpose(-1, -2) / math.sqrt(d)
    o = torch.softmax(s, -1) @ split(v)
    return o.permute(0, 2, 1, 3).reshape(lq, heads * d).numpy()


def run_new(chain, heads, d, n, nw, q, k, v):  # noqa: PLR0913 -- the shape, then the data
    dims = {"heads": heads, "head_dim": d, "win": n, "windows": nw}
    ct = -(-heads * d // LANES)
    sc = chain.run(
        load_manifest(HERE / "attn_scores_win"),
        dims,
        {"q": GEN.tm_rows(q, ct), "k": GEN.tm_rows(k, ct)},
        check=True,
    )
    assert sc.result.passed, sc.result.describe()
    scale = float(np.float32(math.log2(math.e) / math.sqrt(d)))
    sm = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": n * nw, "lk": n, "exp2_scale": scale},
        {"s": sc.resident["s"]},
        check=True,
    )
    assert sm.result.passed, sm.result.describe()
    pv = chain.run(
        load_manifest(HERE / "attn_v_win"),
        dims,
        {"e": sm.resident["e"], "rv": sm.resident["rv"], "v": GEN.tm_rows(v, ct)},
        check=True,
    )
    assert pv.result.passed, pv.result.describe()
    cycles = (sc.result.cycles, sm.result.cycles, pv.result.cycles)
    return np.asarray(pv.result.outputs["o"], np.float64), cycles


def run_old(chain, heads, d, n, q, k, v):  # noqa: PLR0913 -- the shape, then the data
    """One window by today's kernels (K^T / V^T given)."""
    dims = {"heads": heads, "kv_heads": heads, "head_dim": d, "lq": n, "lk": n}
    tq = -(-heads * d // LANES)
    sc = chain.run(
        load_manifest(HERE / "attn_scores_hd"),
        {**dims, "masked": False},
        {"q": HD.q_rows(q, tq), "k": HD.to_cm(k)},
        check=True,
    )
    assert sc.result.passed, sc.result.describe()
    scale = float(np.float32(math.log2(math.e) / math.sqrt(d)))
    sm = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": n, "lk": n, "exp2_scale": scale},
        {"s": sc.resident["s"]},
        check=True,
    )
    assert sm.result.passed, sm.result.describe()
    pv = chain.run(
        load_manifest(HERE / "attn_v_hd"),
        dims,
        {"e": sm.resident["e"], "rv": sm.resident["rv"], "v": HD.to_cm(v)},
        check=True,
    )
    assert pv.result.passed, pv.result.describe()
    return np.asarray(pv.result.outputs["o"], np.float64)


def _qkv(lq, hd, seed):
    rng = np.random.default_rng(seed)
    q, k = (rng.normal(0, 1, (lq, hd)).astype(np.float32) for _ in range(2))
    return q, k, rng.uniform(-1, 1, (lq, hd)).astype(np.float32)


@pytest.mark.parametrize(
    ("heads", "d", "n", "nw"),
    [(1, 96, 64, 2), (2, 96, 16, 3), (8, 96, 49, 1), (3, 64, 7, 3), (2, 128, 128, 1)],
)
def test_windows_match_torch(heads, d, n, nw):
    """Each window attends only its own keys (one call, many windows)."""
    q, k, v = _qkv(n * nw, heads * d, n + nw)
    got, cycles = run_new(Chain(FP32), heads, d, n, nw, q, k, v)
    np.testing.assert_allclose(got, windowed(q, k, v, heads, d, n), rtol=1e-4, atol=2e-5)
    assert cycles[0] == SW.expected_cycles(heads, d, n, nw)
    assert cycles[2] == VW.expected_cycles(heads, d, n, nw)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_one_real_window_both_paths(stage):
    """One window of the real shape: today's chain and the new one agree."""
    heads, d, n, _, _ = HIERA[stage]
    q, k, v = _qkv(n, heads * d, 3)
    chain = Chain(FP32)
    new, _ = run_new(chain, heads, d, n, 1, q, k, v)
    old = run_old(chain, heads, d, n, q, k, v)
    np.testing.assert_allclose(new, old, rtol=1e-4, atol=2e-5)


def _gemm(**kw):
    return GEMM._params(has_bias=True, **kw)


def old_cycles(heads, d, n, nw):
    """A block's attention today, per window: K^T and V^T (cm_out, bias),
    scores, softmax, P V."""
    dim = heads * d
    cm = GEMM.cm_cycles(_gemm(tokens=n, in_features=dim, out_features=dim, cm_out=True))
    sc = SH.expected_cycles(heads, heads, d, n, n, False)
    return nw * (
        2 * cm + sc + SM.expected_cycles(heads, n, n) + VH.expected_cycles(heads, heads, d, n, n)
    )


def new_cycles(heads, d, n, nw):
    """The same block: token-major K and V (gemm_tm, bias, <= 4096 tokens a
    call), then calls of up to 4096 // n windows: scores, softmax, P V."""
    dim, per, total = heads * d, 4096 // n, 0
    while nw > 0:
        c = min(per, nw)
        lq = c * n
        total += 2 * GEMM.expected_cycles(_gemm(tokens=lq, in_features=dim, out_features=dim))
        total += SW.expected_cycles(heads, d, n, c) + SM.expected_cycles(heads, lq, n)
        total += VW.expected_cycles(heads, d, n, c)
        nw -= c
    return total


def test_sam2_hiera_windowed_stages_old_vs_new():
    saved = 0
    for stage, (heads, d, n, nw, blocks) in HIERA.items():
        old, new = old_cycles(heads, d, n, nw), new_cycles(heads, d, n, nw)
        assert (old, new) == PINNED[stage], (stage, old, new)
        assert new < old
        saved += blocks * (old - new)
        print(f"{stage}: {old:,} -> {new:,} a block ({old / new:.2f}x), x {blocks} blocks")
    assert saved == 23_982_564
    print(f"SAM 2 Hiera-T frame: -{saved:,} cycles")
