"""SmolVLA GQA masked attention on one Chain: gqa_scores -> softmax -> gqa_attn_v.

Each of the three SmolVLA attention calls (fewer heads, same group of 3 and
the real lengths): the VLM prefix (241 x 241, bidirectional with padded
language keys and a state token), the action expert's self-attention (50
queries over 241 prefix + 50 causal action keys) and its cross-attention (50
queries over the 241 prefix keys). The steps run on one ``Chain``:

* ``gqa_scores`` (Q channel-major as rope emits it, K key-major, the
  host-precomputed mask bias), held to its golden;
* the softmax over the keys of each score block, unchanged softmax-family
  kernels: ``softmax_columns`` (rows = lk, width >= 65) or
  ``softmax_columns_packed`` (width <= 64), held to their goldens. With head
  packing (lq <= 64) a block holds hpr heads of one KV group side by side
  (width = hpr * lq lanes); the softmax is per lane, so the packed block is
  one column softmax. The block count and the width come from the kernel's
  derived values (``blocks``, ``width``), not from the test;
* ``gqa_attn_v`` on the stacked probabilities, held to its golden;

and the output against torch eager attention (SmolVLA's
``eager_attention_forward``: K/V expanded per query head, ``masked_fill``
with ``finfo(float32).min``, softmax, P @ V) in float64.

The scores and probabilities pass through the host between steps (the
outputs read back, the next step's array inputs), as the MobileViT key-major
chain does: the softmax kernels pin their regions to fixed rows, so a
resident hand-over is refused. A block's softmax runs on its own: the column
softmax reduces down every row, and the blocks are stacked along the rows.
pack_heads = 0 (one head a block) must give the same output.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.params import check_params
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HEAD_DIM = 64
SCALE = 0.125


def _gen():
    path = Path(__file__).with_name("gqa_scores") / "gen.py"
    spec = importlib.util.spec_from_file_location("gqa_scores_gen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: (heads, kv_heads, lq, lk, mask kind)
CALLS = {
    "prefix": (3, 1, 241, 241, "prefix"),
    "expert_self": (6, 2, 50, 291, "self"),
    "expert_cross": (3, 1, 50, 241, "cross"),
    "cross_lq32": (3, 1, 32, 241, "cross"),  # hpr 3: one block of width 96 a group
    "cross_lq20": (3, 1, 20, 121, "cross"),  # width 60: softmax_columns_packed
}
#: heads per packed row each call must get (gqa_scores' derived hpr)
HPR = {"prefix": 1, "expert_self": 2, "expert_cross": 2, "cross_lq32": 3, "cross_lq20": 3}


def eager_attention(q, k, v, keep, heads, kv_heads):
    """SmolVLA's eager attention in float64. q ``[heads * d, lq]``, k
    ``[kv, lk, d]``, v ``[kv * d, lk]``, keep ``[lq, lk]``; returns o
    ``[heads * d, lq]``."""
    group = heads // kv_heads
    d, lq = HEAD_DIM, q.shape[-1]
    qt = torch.from_numpy(q).double().reshape(heads, d, lq).transpose(1, 2)  # [h, lq, d]
    kt = torch.from_numpy(k).double().repeat_interleave(group, dim=0)  # [h, lk, d]
    vt = torch.from_numpy(v).double().reshape(kv_heads, d, -1).transpose(1, 2)
    vt = vt.repeat_interleave(group, dim=0)  # [h, lk, d]
    s = qt @ kt.transpose(1, 2) * SCALE
    s = s.masked_fill(~torch.from_numpy(keep)[None], torch.finfo(torch.float32).min)
    o = torch.softmax(s, dim=-1) @ vt  # [h, lq, d]
    return o.transpose(1, 2).reshape(heads * d, lq).numpy()


def _softmax_step(chain: Chain, block: np.ndarray):
    lk, width = block.shape
    name = "softmax_columns" if width >= 65 else "softmax_columns_packed"
    step = chain.run(name, {"rows": lk, "width": width}, {"x": block}, check=True)
    assert step.result.passed, step.result.describe()
    return np.asarray(step.result.outputs["y"], dtype=np.float32)


def derived(dims):
    """gqa_scores' [derived] values for these dimensions (blocks, width, hpr...)."""
    manifest = load_manifest(Path(__file__).with_name("gqa_scores"))
    return check_params(manifest, dims).derived


def unpack(blocks: np.ndarray, heads, kv_heads, lq, hpr, units):
    """Packed ``[blocks, lk, hpr * lq]`` -> ``[heads, lk, lq]`` (gqa_scores' layout)."""
    group = heads // kv_heads
    out = []
    for h in range(heads):
        g, j = divmod(h, group)
        k, m = divmod(j, hpr)
        out.append(blocks[g * units + k, :, m * lq : (m + 1) * lq])
    return np.stack(out)


def run_attention(tensors, heads, kv_heads, *, pack_heads=1):
    """The three-stage chain; returns (per-head scores, per-head probabilities,
    output, the derived values). ``tensors`` = (q, k, m, v)."""
    q, k, m, v = tensors
    lq, lk = q.shape[-1], k.shape[1]
    dims = {"heads": heads, "kv_heads": kv_heads, "head_dim": HEAD_DIM, "lq": lq, "lk": lk}
    dims["pack_heads"] = pack_heads
    der = derived(dims)
    chain = Chain(FP32)
    scores = chain.run("gqa_scores", {**dims, "scale": SCALE}, {"q": q, "k": k, "m": m}, check=True)
    assert scores.result.passed, scores.result.describe()
    s = np.asarray(scores.result.outputs["s"], dtype=np.float32)  # [blocks, lk, width]
    assert s.shape == (der["blocks"], lk, der["width"])
    p = np.stack([_softmax_step(chain, s[b]) for b in range(der["blocks"])])
    out = chain.run("gqa_attn_v", dims, {"p": p, "v": v}, check=True)
    assert out.result.passed, out.result.describe()
    per_head = (heads, kv_heads, lq, der["hpr"], der["units"])
    o = np.asarray(out.result.outputs["o"], dtype=np.float64)
    return unpack(s, *per_head), unpack(p, *per_head), o, der


@pytest.mark.parametrize("name", CALLS)
def test_gqa_chain_matches_eager_attention(name):
    heads, kv, lq, lk, kind = CALLS[name]
    gen = _gen()
    rng = np.random.default_rng(lq * 1000 + lk)
    keep = gen.allowed(kind, lq, lk, rng)
    q = rng.normal(0, 1, size=(heads * HEAD_DIM, lq)).astype(np.float32)
    k = rng.normal(0, 1, size=(kv, lk, HEAD_DIM)).astype(np.float32)
    v = rng.uniform(-1, 1, size=(kv * HEAD_DIM, lk)).astype(np.float32)
    m = gen.mask_bias(keep).astype(np.float32)

    s, p, o, der = run_attention((q, k, m, v), heads, kv)
    assert der["hpr"] == HPR[name]
    want = eager_attention(q, k, v, keep, heads, kv)
    np.testing.assert_allclose(o, want, rtol=1e-4, atol=2e-5)
    if der["hpr"] > 1:
        *_, o_unpacked, _ = run_attention((q, k, m, v), heads, kv, pack_heads=0)
        np.testing.assert_allclose(o, o_unpacked, rtol=1e-5, atol=1e-6)

    # Not degenerate: the mask is real (some keys of most queries masked),
    # masked keys get probability 0 (a padded query, every key masked,
    # gets 1 / lk on each, as torch's finfo.min fill gives), and attention
    # is not uniform.
    assert 0.05 < 1 - keep.mean() < 0.95
    live = keep.any(axis=1)
    np.testing.assert_array_equal(p[:, ~keep.T & live[None, :]], 0.0)
    np.testing.assert_allclose(p[:, :, ~live], 1.0 / lk, rtol=1e-6)
    assert p.max() > 5.0 / lk, "the probabilities are (near) uniform"
    unmasked = eager_attention(q, k, v, np.ones_like(keep), heads, kv)
    assert np.abs(unmasked - want).max() > 1e-2, "the mask does not change the output"
