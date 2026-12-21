"""Windowed self-attention (Hiera / Swin) on many windows a call:
attn_scores_win -> attn_softmax_tm -> attn_v_win equals torch's windowed
attention (float64), and on SAM 2 Hiera-T's windowed stages it beats
today's per-window path (gemm_tm cm_out K^T / V^T -> attn_scores_hd ->
attn_softmax_tm -> attn_v_hd), counting the token-major K / V projections the
new path reads instead of the cm_out ones.

Q, K and V are token-major in window order (gather_rows' partition), heads
at stride head_dim. The first block of Hiera stages 2 and 3 pools its
queries 2x2 inside each window (q_stride 2: n / 4 queries over n keys); Q's
gemm and max-pool are the same on both paths and not counted. The old and new costs are the kernels' pinned header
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
from ipu_harness.params import check_params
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
GEMM_TM = load_manifest(HERE.parent / "linear" / "gemm_tm")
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

#: The pooled-query blocks (q_stride 2): (heads, head_dim, keys a window,
#: windows, blocks, dim_in). b1 (stage 1 -> 2: 8x8 windows of the 256^2
#: grid, 4x4 queries) and b3 (stage 2 -> 3: 4x4 windows, 2x2 queries). The
#: stage 3 -> 4 one (b10: 14x14 windows, 196 keys) stays on today's path.
HIERA_POOL = {
    "b1": (2, 96, 64, 1024, 1, 96),
    "b3": (4, 96, 16, 1024, 1, 192),
}

#: Pinned per-block cycles (old, new).
PINNED = {
    "stage1": (27_287_552, 21_965_088),
    "stage2": (21_191_680, 12_591_128),
    "stage4": (13_647_650, 12_918_152),
}

PINNED_POOL = {"b1": (33_381_376, 28_320_608), "b3": (31_925_248, 20_194_580)}
SAVED_POOL = 16_791_436


def windowed(q, k, v, heads, d, n):
    """torch float64: softmax(q k^T / sqrt(d)) v inside each window of n
    keys (q: the window's own queries, n or n / 4 pooled ones)."""
    lq, nw = q.shape[0], k.shape[0] // n

    def split(x):
        return torch.from_numpy(x).double().reshape(nw, -1, heads, d).permute(0, 2, 1, 3)

    s = split(q) @ split(k).transpose(-1, -2) / math.sqrt(d)
    o = torch.softmax(s, -1) @ split(v)
    return o.permute(0, 2, 1, 3).reshape(lq, heads * d).numpy()


def run_new(chain, heads, d, n, nw, q, k, v, q_stride=1):  # noqa: PLR0913 -- the shape, then the data
    dims = {"heads": heads, "head_dim": d, "win": n, "windows": nw, "q_stride": q_stride}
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
        {"heads": heads, "lq": q.shape[0], "lk": n, "exp2_scale": scale},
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
    dims = {"heads": heads, "kv_heads": heads, "head_dim": d, "lq": q.shape[0], "lk": n}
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
        {"heads": heads, "lq": q.shape[0], "lk": n, "exp2_scale": scale},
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


def _qkv(lq, hd, seed, lk=None):
    rng = np.random.default_rng(seed)
    lk = lq if lk is None else lk
    q = rng.normal(0, 1, (lq, hd)).astype(np.float32)
    k = rng.normal(0, 1, (lk, hd)).astype(np.float32)
    return q, k, rng.uniform(-1, 1, (lk, hd)).astype(np.float32)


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


@pytest.mark.parametrize(
    ("heads", "d", "n", "nw"), [(2, 96, 64, 2), (4, 96, 16, 3), (3, 64, 4, 5), (2, 128, 128, 1)]
)
def test_pooled_windows_match_torch(heads, d, n, nw):
    """q_stride 2: each window's n / 4 pooled queries attend its n keys."""
    q, k, v = _qkv(n // 4 * nw, heads * d, n + nw, lk=n * nw)
    got, cycles = run_new(Chain(FP32), heads, d, n, nw, q, k, v, q_stride=2)
    np.testing.assert_allclose(got, windowed(q, k, v, heads, d, n), rtol=1e-4, atol=2e-5)
    assert cycles[0] == SW.expected_cycles(heads, d, n, nw, 2)
    assert cycles[2] == VW.expected_cycles(heads, d, n, nw, 2)


@pytest.mark.parametrize("block", ["b1", "b3"])
def test_one_real_pooled_window_both_paths(block):
    """One window of b1 / b3: today's chain (lq = n / 4) and the new one agree."""
    heads, d, n, _, _, _ = HIERA_POOL[block]
    q, k, v = _qkv(n // 4, heads * d, 5, lk=n)
    chain = Chain(FP32)
    new, _ = run_new(chain, heads, d, n, 1, q, k, v, q_stride=2)
    old = run_old(chain, heads, d, n, q, k, v)
    np.testing.assert_allclose(new, old, rtol=1e-4, atol=2e-5)


def _gemm(**kw):
    """gemm_tm's complete parameters (its kernel.toml defaults), with a bias."""
    return dict(check_params(GEMM_TM, {"has_bias": True, **kw}).params)


def old_cycles(heads, d, n, nw, q_stride=1, dim_in=None):  # noqa: PLR0913 -- one argument per shape parameter
    """A block's attention today, per window: K^T and V^T (cm_out, bias),
    scores, softmax, P V (nq = n / q_stride^2 queries over n keys)."""
    dim, nq = heads * d, n // q_stride**2
    din = dim if dim_in is None else dim_in
    cm = GEMM.cm_cycles(_gemm(tokens=n, in_features=din, out_features=dim, cm_out=True))
    sc = SH.expected_cycles(heads, heads, d, nq, n, False)
    return nw * (
        2 * cm + sc + SM.expected_cycles(heads, nq, n) + VH.expected_cycles(heads, heads, d, nq, n)
    )


def new_cycles(heads, d, n, nw, q_stride=1, dim_in=None):  # noqa: PLR0913 -- one argument per shape parameter
    """The same block: token-major K and V (gemm_tm, bias, <= 4096 tokens a
    call), then calls of up to 4096 // n windows: scores, softmax, P V."""
    dim, per, total, nq = heads * d, 4096 // n, 0, n // q_stride**2
    din = dim if dim_in is None else dim_in
    while nw > 0:
        c = min(per, nw)
        lk = c * n
        total += 2 * GEMM.expected_cycles(_gemm(tokens=lk, in_features=din, out_features=dim))
        total += SW.expected_cycles(heads, d, n, c, q_stride) + SM.expected_cycles(heads, c * nq, n)
        total += VW.expected_cycles(heads, d, n, c, q_stride)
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


def test_sam2_hiera_pooled_blocks_old_vs_new():
    saved = 0
    for block, (heads, d, n, nw, blocks, din) in HIERA_POOL.items():
        old = old_cycles(heads, d, n, nw, 2, din)
        new = new_cycles(heads, d, n, nw, 2, din)
        print(f"{block}: {old:,} -> {new:,} a block ({old / new:.2f}x), x {blocks} blocks")
        assert (old, new) == PINNED_POOL[block], (block, old, new)
        assert new < old
        saved += blocks * (old - new)
    print(f"SAM 2 Hiera-T frame, pooled-query blocks: -{saved:,} cycles")
    assert saved == SAVED_POOL
