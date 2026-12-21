"""rnn_cell_tm's golden, and the host's gate layout.

The cell takes the gate pre-activations the GEMM wrote, tile-interleaved
(``gate_rows``), and the state; the math is PyTorch's ``nn.LSTMCell`` /
``nn.GRUCell`` after their GEMMs, and DreamerV3's RSSM GRU
(github.com/danijar/dreamerv3, ``dreamerv3/nets.py`` RSSM._gru at c64680b,
2023; ``rssm.py`` RSSM._core, 2024)::

    reset, cand, update = split(x)        # x = LayerNorm(W [deter, x]) (2023)
    reset = sigmoid(reset)
    cand = tanh(reset * cand)
    update = sigmoid(update - 1)
    deter = update * cand + (1 - update) * deter
"""

from __future__ import annotations

import numpy as np
import torch

LANES = 128


def ungate(gates: torch.Tensor, hidden: int, ng: int) -> list[torch.Tensor]:
    """The ng gate tensors [batch, hidden] of tile-interleaved gates [batch, 128 ng ht]."""
    batch = gates.shape[0]
    ht = -(-hidden // LANES)
    g = gates.reshape(batch, ht, ng, LANES).permute(0, 2, 1, 3).reshape(batch, ng, ht * LANES)
    return [g[:, q, :hidden] for q in range(ng)]


def gate_rows(blocks, hidden: int):
    """Stack per-gate weight (or bias) blocks [hidden, ...] into the tile-interleaved
    output order: row (ng j + q) 128 + l = blocks[q][128 j + l], zero past hidden.
    The GEMM with this weight writes the cell's gates layout."""
    ng = len(blocks)
    ht = -(-hidden // LANES)
    first = np.asarray(blocks[0])
    out = np.zeros((ht, ng, LANES, *first.shape[1:]), dtype=first.dtype)
    for q, blk in enumerate(blocks):
        blk = np.asarray(blk)
        for j in range(ht):
            part = blk[LANES * j : LANES * (j + 1)]
            out[j, q, : part.shape[0]] = part
    return out.reshape(ht * ng * LANES, *first.shape[1:])


def lstm_cell(i, f, g, o, c):
    c2 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    return torch.sigmoid(o) * torch.tanh(c2), c2


def gru_cell(r, z, nx, nh, h):
    n = torch.tanh(nx + torch.sigmoid(r) * nh)
    return (1 - torch.sigmoid(z)) * n + torch.sigmoid(z) * h


def dreamer_cell(reset, cand, update, h, update_bias=-1.0):
    reset = torch.sigmoid(reset)
    cand = torch.tanh(reset * cand)
    update = torch.sigmoid(update + update_bias)
    return update * cand + (1 - update) * h


def reference(  # noqa: PLR0913 -- one keyword per kernel parameter
    gates: torch.Tensor | None = None,
    gates3: torch.Tensor | None = None,
    c: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    *,
    batch: int,
    hidden: int,
    lstm: bool,
    dreamer: bool,
    update_bias: float,
    **_params: object,
) -> dict[str, torch.Tensor]:
    if lstm and dreamer:
        raise ValueError("lstm and dreamer are exclusive")
    if lstm:
        h2, c2 = lstm_cell(*ungate(gates, hidden, 4), c)
        return {"h_out": h2, "c_out": c2}
    if dreamer:
        return {"h_out": dreamer_cell(*ungate(gates3, hidden, 3), h, update_bias)}
    return {"h_out": gru_cell(*ungate(gates, hidden, 4), h)}
