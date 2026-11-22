"""SmolVLA GQA masked attention on one Chain: gqa_scores -> softmax -> gqa_attn_v.

Each of the three SmolVLA attention calls (fewer heads, same group of 3 and
the real lengths): the VLM prefix (241 x 241, bidirectional with padded
language keys and a state token), the action expert's self-attention (50
queries over 241 prefix + 50 causal action keys) and its cross-attention (50
queries over the 241 prefix keys). The steps run on one ``Chain``:

* ``gqa_scores`` (Q channel-major as rope emits it, K key-major, the
  host-precomputed mask bias), held to its golden;
* the softmax over the keys of each head, unchanged softmax-family kernels:
  ``softmax_columns`` (rows = lk, width = lq >= 65) or
  ``softmax_columns_packed`` (width <= 64), held to their goldens;
* ``gqa_attn_v`` on the stacked probabilities, held to its golden;

and the output against torch eager attention (SmolVLA's
``eager_attention_forward``: K/V expanded per query head, ``masked_fill``
with ``finfo(float32).min``, softmax, P @ V) in float64.

The scores and probabilities pass through the host between steps (the
outputs read back, the next step's array inputs), as the MobileViT key-major
chain does: the softmax kernels pin their regions to fixed rows, so a
resident hand-over is refused. A head's softmax runs on its own: the column
softmax reduces down every row, and the heads are stacked along the rows.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.chain import Chain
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
}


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


def _softmax_step(chain: Chain, s_head: np.ndarray):
    lk, lq = s_head.shape
    name = "softmax_columns" if lq >= 65 else "softmax_columns_packed"
    step = chain.run(name, {"rows": lk, "width": lq}, {"x": s_head}, check=True)
    assert step.result.passed, step.result.describe()
    return np.asarray(step.result.outputs["y"], dtype=np.float32)


def run_attention(q, k, m, v, heads, kv_heads):
    """The three-stage chain; returns (scores, probabilities, output)."""
    lq, lk = q.shape[-1], k.shape[1]
    dims = {"heads": heads, "kv_heads": kv_heads, "head_dim": HEAD_DIM, "lq": lq, "lk": lk}
    chain = Chain(FP32)
    scores = chain.run("gqa_scores", {**dims, "scale": SCALE}, {"q": q, "k": k, "m": m}, check=True)
    assert scores.result.passed, scores.result.describe()
    s = np.asarray(scores.result.outputs["s"], dtype=np.float32)  # [h, lk, lq]
    p = np.stack([_softmax_step(chain, s[h]) for h in range(heads)])
    out = chain.run("gqa_attn_v", dims, {"p": p, "v": v}, check=True)
    assert out.result.passed, out.result.describe()
    return s, p, np.asarray(out.result.outputs["o"], dtype=np.float64)


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS.keys())
def test_gqa_chain_matches_eager_attention(call):
    heads, kv, lq, lk, kind = call
    gen = _gen()
    rng = np.random.default_rng(lq * 1000 + lk)
    keep = gen.allowed(kind, lq, lk, rng)
    q = rng.normal(0, 1, size=(heads * HEAD_DIM, lq)).astype(np.float32)
    k = rng.normal(0, 1, size=(kv, lk, HEAD_DIM)).astype(np.float32)
    v = rng.uniform(-1, 1, size=(kv * HEAD_DIM, lk)).astype(np.float32)
    m = gen.mask_bias(keep).astype(np.float32)

    s, p, o = run_attention(q, k, m, v, heads, kv)
    want = eager_attention(q, k, v, keep, heads, kv)
    np.testing.assert_allclose(o, want, rtol=1e-4, atol=2e-5)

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
