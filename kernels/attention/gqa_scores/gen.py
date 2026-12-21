"""gqa_scores' case data: Q, K uniform in [-1, 1), a SmolVLA-style mask bias.

The mask follows lerobot's ``make_att_2d_masks``: a token attends to a key
when ``cumsum(att)[key] <= cumsum(att)[query]`` and both are real (not
padding). The prefix is image tokens and language tokens (``att = 0``,
bidirectional; the last third of the language padded) and one state token
(``att = 1``: it sees the whole prefix, no prefix token sees it). The 50
action tokens of the expert have ``att = 1`` each: causal among themselves,
and they see every real prefix token.

``mask_kind`` picks the call: ``prefix`` (lq = lk, the VLM prefix),
``self`` (the expert's self-attention: the last lq of lk tokens are the
actions), ``cross`` (the expert's cross-attention: actions over the lk prefix
keys), ``random`` (each (query, key) kept with probability 0.8, one key per
query at least). The bias is 0 where a query attends and ``NEG`` where it
does not, key-major ``[lk, lq]``.
"""

import numpy as np

NEG = -1e30  # finite: the kernels' arithmetic stays NaN-free


def prefix_tokens(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``(att, pad)`` of an ``n``-token SmolVLA prefix: images, language
    (its last third padded), one state token."""
    att = np.zeros(n, dtype=np.int64)
    pad = np.ones(n, dtype=bool)
    if n >= 3:
        att[-1] = 1  # the state token
        n_img = (n - 1) * 4 // 5
        n_lang = n - 1 - n_img
        pad[n_img + n_lang - n_lang // 3 : n - 1] = False
    return att, pad


def att_2d(att: np.ndarray, pad: np.ndarray) -> np.ndarray:
    """``make_att_2d_masks`` for one sequence: ``[query, key]`` bool."""
    cum = np.cumsum(att)
    return (cum[None, :] <= cum[:, None]) & pad[None, :] & pad[:, None]


def allowed(kind: str, lq: int, lk: int, rng: np.random.Generator) -> np.ndarray:
    """``[lq, lk]`` bool: whether query i attends to key s."""
    if kind == "prefix":
        assert lq == lk, "a prefix mask is square"
        return att_2d(*prefix_tokens(lk))
    if kind == "self":
        assert lk > lq, "the expert's keys are the prefix and the actions"
        att, pad = prefix_tokens(lk - lq)
        att = np.concatenate([att, np.ones(lq, dtype=np.int64)])
        pad = np.concatenate([pad, np.ones(lq, dtype=bool)])
        return att_2d(att, pad)[-lq:]
    if kind == "cross":
        _, pad = prefix_tokens(lk)
        return np.broadcast_to(pad[None, :], (lq, lk)).copy()
    keep = rng.random((lq, lk)) < 0.8
    keep[np.arange(lq), rng.integers(0, lk, size=lq)] = True
    return keep


def mask_bias(keep: np.ndarray) -> np.ndarray:
    """The kernel's additive mask: key-major ``[lk, lq]``, 0 or ``NEG``."""
    return np.where(keep.T, 0.0, NEG)


def qkm(plan, rng):
    p = plan.params
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    q = rng.uniform(-1.0, 1.0, size=(heads * d, lq))
    k = rng.uniform(-1.0, 1.0, size=(kv, lk, d))
    out = {
        "q": q.astype(np.float32).astype(np.float64),
        "k": k.astype(np.float32).astype(np.float64),
    }
    if p["masked"]:
        out["m"] = mask_bias(allowed(p["mask_kind"], lq, lk, rng))
    return out
