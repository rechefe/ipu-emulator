"""selective_scan_tm's golden: Mamba's selective scan (mamba_ssm
``selective_scan_ref`` with ``delta_softplus=True``, no z gate, the delta
bias added by dt_proj's GEMM) in float64.

The kernel's layouts: ``a2[n, c] = A[c, n] log2(e)`` (``A = -exp(A_log)``),
the state ``h[n, c]`` state-major, ``bc[t]`` the x_proj output row of token
t with B at ``bc_lane`` and C at ``bc_lane + d_state``.
"""

from __future__ import annotations

import math

import torch

LOG2E = 1.0 / math.log(2.0)


def scan(x, dt, b, c, a2, d, h, act=torch.nn.functional.softplus):  # noqa: PLR0913
    """Run the recurrence over tokens; x, dt [T, C], b, c [T, N], a2, h [N, C], d [C].
    Returns y [T, C] and the final state [N, C]."""
    delta = act(dt)
    ys = []
    for t in range(x.shape[0]):
        h = torch.exp2(delta[t] * a2) * h + b[t][:, None] * (delta[t] * x[t])[None, :]
        ys.append((c[t][:, None] * h).sum(0) + d * x[t])
    return torch.stack(ys), h


def reference(  # noqa: PLR0913 -- one keyword per kernel parameter
    x: torch.Tensor,
    dt: torch.Tensor,
    bc: torch.Tensor,
    a2: torch.Tensor,
    d: torch.Tensor,
    h: torch.Tensor | None = None,
    *,
    channels: int,
    d_state: int,
    bc_lane: int,
    carry_out: bool,
    **_params: object,
) -> dict[str, torch.Tensor]:
    if bc_lane + 2 * d_state > 128:
        raise ValueError("B and C must sit in one 128-lane row of bc")
    b = bc[:, bc_lane : bc_lane + d_state]
    c = bc[:, bc_lane + d_state : bc_lane + 2 * d_state]
    h0 = torch.zeros(d_state, channels, dtype=x.dtype) if h is None else h
    y, h_last = scan(x, dt, b, c, a2, d.reshape(-1), h0)
    out = {"y": y}
    if carry_out:
        out["h_out"] = h_last
    return out
