"""The SmolVLA expert's self-attention through a KV cache, every step on the
emulator, against torch float64 (the cycle totals of the Physical AI page
rely on this path).

Small shapes, SmolVLA's structure: head_dim 64, 1 KV head with 3 query
heads, hidden 128, a 20-key prefix and 10 appended queries / keys (lk 30).

1. gemm_tm cm_out writes the prefix K and V (``(64 g + c) T + kt``, keys in
   lanes) into a channel-major cache with room for 30 keys.
2. gemm_tm cm_out with ``cache_write`` appends the expert's own 10 K / V at
   keys 20 .. 29 (the cache's other keys are stored back bit-unchanged).
3. rope (channel-major, elementwise) rotates K over the WHOLE cache: the
   prefix keys, already rotated in SmolVLA, take cos 1 / sin 0, the appended
   keys their positions 20 .. 29. V is not rotated. Q comes from gemm_tm and
   rope_tm at the same positions.
4. attn_scores_tm -> attn_softmax_tm -> attn_v_tm with a causal mask among
   the appended keys (the expert's "self" mask).

Each step's cycle count is held to its kernel's expected_cycles formula.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
KERNELS = HERE.parent
D, HEADS, KV = 64, 3, 1
HIDDEN, PREFIX, NEW = 128, 20, 10
LK, THETA = PREFIX + NEW, 1e4
EXP2_SCALE = float(np.float32(0.125 * math.log2(math.e)))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_kv_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load(HERE / "attn_scores_tm" / "gen.py", "attn_gen")
ROPE = _load(KERNELS / "elementwise" / "rope" / "gen.py", "rope_gen")
ROPE_TM = _load(KERNELS / "elementwise" / "rope_tm" / "gen.py", "rope_tm_gen")
CYC_GEMM = _load(KERNELS / "linear" / "gemm_tm" / "test_gemm_tm.py", "gemm_test").expected_cycles
CYC_S = _load(HERE / "attn_scores_tm" / "test_attn_scores_tm.py", "s_test").expected_cycles
CYC_P = _load(HERE / "attn_softmax_tm" / "test_attn_softmax_tm.py", "p_test").expected_cycles
CYC_V = _load(HERE / "attn_v_tm" / "test_attn_v_tm.py", "v_test").expected_cycles
EAGER = _load(HERE / "test_attn_tm_chain.py", "tm_chain").eager_attention


def gemm_params(tokens, out, **kw):
    base = dict(
        tokens=tokens, in_features=HIDDEN, out_features=out, has_bias=False,
        has_residual=False, act_out=0, gated=False, gate_act=0, cm_out=False,
        cache_keys=0, key_offset=0, cache_write=False, agg_last=-1,
    )  # fmt: skip
    return {**base, **kw}


def apply_rope(x, positions):
    """x [tokens, heads, 64] float64, half-split rotate_half, theta 1e4."""
    ts = THETA ** ((2.0 / D) * np.arange(D // 2))
    rad = positions[:, None] / ts[None, :]
    cos = np.concatenate([np.cos(rad)] * 2, -1)[:, None, :]
    sin = np.concatenate([np.sin(rad)] * 2, -1)[:, None, :]
    rot = np.concatenate([-x[..., D // 2 :], x[..., : D // 2]], -1)
    return x * cos + rot * sin


def test_kv_cache_chain_matches_the_reference():  # noqa: PLR0915 one linear scenario
    rng = np.random.default_rng(2026)
    bound = 1 / math.sqrt(HIDDEN)

    def f32(*shape, lim=bound):
        return rng.uniform(-lim, lim, shape).astype(np.float32)

    x_pre, x_new = f32(PREFIX, HIDDEN, lim=2), f32(NEW, HIDDEN, lim=2)
    wq, wk, wv = f32(HEADS * D, HIDDEN), f32(KV * D, HIDDEN), f32(KV * D, HIDDEN)
    keep = GEN.allowed("self", NEW, LK, rng)
    # causal among the appended keys, the whole prefix block as the mask kind builds it
    assert (keep[:, PREFIX:] == np.tril(np.ones((NEW, NEW), bool))).all()

    gemm = load_manifest(KERNELS / "linear" / "gemm_tm")
    chain, cycles = Chain(FP32), {}

    def step(label, formula, *args, check=True, **kw):
        s = chain.run(*args, check=check, **kw)
        if check:  # an append's golden does not know the cache's other keys: values checked below
            assert s.result.passed, f"{label}: {s.result.describe()}"
        assert s.result.cycles == formula, (label, s.result.cycles, formula)
        cycles[label] = s.result.cycles
        return s

    # 1 + 2: prefix then append, for K and V
    caches = {}
    for name, w in (("k", wk), ("v", wv)):
        p0 = gemm_params(PREFIX, KV * D, cm_out=True, cache_keys=LK)
        first = step(f"{name} prefix", CYC_GEMM(p0), gemm, p0, {"x": x_pre, "w": w})
        cache = chain.hold(first.resident["yc"])
        p1 = gemm_params(
            NEW, KV * D, cm_out=True, cache_keys=LK, key_offset=PREFIX, cache_write=True
        )
        app = step(
            f"{name} append",
            CYC_GEMM(p1),
            gemm,
            p1,
            {"x": x_new, "w": w},
            check=False,
            at={"yc": cache},
        )
        caches[name] = chain.hold(app.resident["yc"])  # K: rope's input; V: P.V's, steps later
    cm = {n: np.asarray(chain.read(r)).reshape(KV * D, -1)[:, :LK] for n, r in caches.items()}
    k_proj = np.concatenate([x_pre, x_new]).astype(np.float64) @ wk.astype(np.float64).T
    v_proj = np.concatenate([x_pre, x_new]).astype(np.float64) @ wv.astype(np.float64).T
    np.testing.assert_allclose(cm["k"], k_proj.T, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(cm["v"], v_proj.T, rtol=1e-5, atol=1e-6)

    # 3: rope over the whole cache (identity at the prefix); Q: gemm_tm + rope_tm
    pos = np.concatenate([np.zeros(PREFIX), PREFIX + np.arange(NEW)])
    cos, sin = ROPE.rope_tables(D, pos)
    rp = {"heads": KV, "head_dim": D, "tokens": LK}
    rope = step(
        "rope k cache", 4 * KV * (D // 2) * (-(-LK // 128)) + 5, load_manifest(KERNELS / "elementwise" / "rope"), rp,
        {"x": caches["k"], "cos": cos.astype(np.float32), "sin": sin.astype(np.float32)},
    )  # fmt: skip
    chain.hold(rope.resident["y"])  # scores' K, steps later
    k_rot = np.asarray(chain.read(rope.resident["y"])).reshape(KV * D, -1)[:, :LK]
    assert np.array_equal(k_rot[:, :PREFIX], cm["k"][:, :PREFIX]), (
        "an already-rotated prefix key moved"
    )
    k_ref = np.concatenate(
        [k_proj[:PREFIX], apply_rope(k_proj[PREFIX:].reshape(NEW, KV, D), PREFIX + np.arange(NEW)).reshape(NEW, -1)]
    )  # fmt: skip
    np.testing.assert_allclose(k_rot, k_ref.T, rtol=1e-5, atol=2e-6)
    assert not np.allclose(k_rot[:, PREFIX:], cm["k"][:, PREFIX:], atol=1e-3), (
        "appended keys not rotated"
    )

    pq = gemm_params(NEW, HEADS * D)
    q = step("q proj", CYC_GEMM(pq), gemm, pq, {"x": x_new, "w": wq})
    qcos, qsin = ROPE_TM.rope_tables(D, PREFIX + np.arange(NEW))
    qp = {"tokens": NEW, "width": HEADS * D, "features": HEADS * D, "head_dim": D}
    qr = step(
        "rope q", 3 * (-(-HEADS * D // 128)) * NEW + 4, load_manifest(KERNELS / "elementwise" / "rope_tm"), qp,
        {"x": q.resident["y"], "cos": qcos.astype(np.float32), "sin": qsin.astype(np.float32)},
    )  # fmt: skip
    chain.hold(qr.resident["y"])
    q_ref = apply_rope(
        (x_new.astype(np.float64) @ wq.astype(np.float64).T).reshape(NEW, HEADS, D),
        PREFIX + np.arange(NEW),
    )

    # 4: scores -> softmax -> P.V over the cache, causal mask among the appended keys
    dims = {"heads": HEADS, "kv_heads": KV, "lq": NEW, "lk": LK}
    sc = step(
        "scores", CYC_S(HEADS, KV, NEW, LK, True), load_manifest(HERE / "attn_scores_tm"), {**dims, "masked": True},
        {"q": qr.resident["y"], "k": rope.resident["y"], "m": GEN.mask_bias(keep).astype(np.float32)},
    )  # fmt: skip
    so = step(
        "softmax", CYC_P(HEADS, NEW, LK), load_manifest(HERE / "attn_softmax_tm"),
        {"heads": HEADS, "lq": NEW, "lk": LK, "exp2_scale": EXP2_SCALE}, {"s": sc.resident["s"]},
    )  # fmt: skip
    ov = step(
        "p.v", CYC_V(HEADS, KV, NEW, LK), load_manifest(HERE / "attn_v_tm"), dims,
        {"e": so.resident["e"], "rv": so.resident["rv"], "v": caches["v"]},
    )  # fmt: skip

    want = EAGER(
        q_ref.reshape(NEW, -1).astype(np.float32),
        k_ref.astype(np.float32),
        v_proj.astype(np.float32),
        keep,
        HEADS,
        KV,
    )
    got = np.asarray(ov.result.outputs["o"], np.float64)
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=5e-5)
    assert np.abs(got).max() > 1e-2
    # the mask and the rotation both matter
    assert (
        np.abs(
            EAGER(
                q_ref.reshape(NEW, -1).astype(np.float32),
                k_ref.astype(np.float32),
                v_proj.astype(np.float32),
                None,
                HEADS,
                KV,
            )
            - want
        ).max()
        > 1e-3
    )
    print(f"kv-cache chain cycles {cycles}, total {sum(cycles.values())}")
