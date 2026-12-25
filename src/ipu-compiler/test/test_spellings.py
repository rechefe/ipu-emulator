"""Common ways a model spells an op a kernel computes: every op a kernel's,
the kernels named, no hand-over through the host, and torch's result."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from blocks import base
from torch import nn

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")

F = nn.functional


class Fn(nn.Module):
    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        return self.fn(*xs)


class ScalarParameter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.7))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gain


class RepeatKV(nn.Module):
    """Grouped-query attention as Hugging Face writes it: K and V repeated."""

    def __init__(self, eager: bool, d: int = 128, heads: int = 4, kv: int = 2) -> None:
        super().__init__()
        self.eager, self.heads, self.kv, self.dh = eager, heads, kv, d // heads
        self.q, self.o = nn.Linear(d, d), nn.Linear(d, d)
        self.k, self.v = (nn.Linear(d, kv * self.dh) for _ in range(2))

    def split(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, heads, self.dh).transpose(1, 2)

    def repeated(self, x: torch.Tensor) -> torch.Tensor:
        b, kv, n, d = x.shape
        r = self.heads // kv
        return x[:, :, None].expand(b, kv, r, n, d).reshape(b, kv * r, n, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.split(self.q(x), self.heads)
        k, v = (self.repeated(self.split(p(x), self.kv)) for p in (self.k, self.v))
        if self.eager:
            y = torch.softmax(q @ k.transpose(2, 3) / self.dh**0.5, -1) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(b, n, d))


class MHA(nn.Module):
    """``nn.MultiheadAttention`` over a batch: time first before its Linears."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(64, 2, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x, x, x, need_weights=False)[0]


ATTENTION = {"gemm_tm", "attn_scores_hd", "attn_softmax_tm", "attn_v_hd"}
CASES = {
    "x * number": (Fn(lambda x: x * 2.5), [(5, 130)], {"affine_act_rows"}),
    "x / number": (Fn(lambda x: x / 3), [(5, 130)], {"affine_act_rows"}),
    "x * scalar parameter": (ScalarParameter(), [(5, 130)], {"affine_act_rows"}),
    "x - y": (Fn(lambda x, y: x - y), [(5, 130)] * 2, {"gated_residual_rows"}),
    "x + alpha y": (Fn(lambda x, y: torch.add(x, y, alpha=0.5)), [(5, 130)] * 2,
                    {"gated_residual_rows"}),
    "x - alpha y": (Fn(lambda x, y: torch.sub(x, y, alpha=3)), [(5, 130)] * 2,
                    {"gated_residual_rows"}),
    "relu(x + y)": (Fn(lambda x, y: torch.relu(x + y)), [(5, 130)] * 2, {"gated_residual_rows"}),
    "an image sum": (Fn(lambda x, y: torch.relu(x - y)), [(1, 20, 4, 6)] * 2,
                     {"gated_residual_rows"}),
    "nn.RMSNorm": (nn.RMSNorm(130), [(5, 130)], {"rmsnorm_rows"}),
    "nn.RMSNorm, bare": (nn.RMSNorm(64, eps=1e-3, elementwise_affine=False), [(2, 5, 64)],
                         {"rmsnorm_rows"}),
    "an image GroupNorm": (nn.Sequential(nn.GroupNorm(4, 32), nn.SiLU()), [(1, 32, 4, 6)],
                           {"groupnorm_mish_tm"}),
    "repeat_kv": (RepeatKV(eager=False), [(1, 6, 128)], ATTENTION),
    "repeat_kv, a batch": (RepeatKV(eager=False), [(2, 6, 128)], ATTENTION),
    "repeat_kv, eager": (RepeatKV(eager=True), [(1, 6, 128)], ATTENTION),
    # P.V as one batch of 4 heads, its rows then split by batch: 978 + 20 cycles, not 1100
    "MultiheadAttention, a batch": (MHA(), [(2, 6, 64)], ATTENTION | {"regroup_rows"}),
    "a one-token view": (nn.Sequential(nn.Unflatten(0, (1, -1)), nn.Linear(64, 32), nn.Flatten(0)),
                         [(64,)], {"gemm_tm"}),
}  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_the_spelling_runs_on_kernels_and_matches_torch(name):
    model, shapes, kernels = CASES[name]
    torch.manual_seed(0)
    model = model.eval()
    inputs = [torch.randn(*s) for s in shapes]
    covered = plan(capture(model, inputs))
    assert {h.node.op: h.reason for h in covered.host_ops} == {}
    assert [(getattr(u, "kernel", ""), e.tensor, e.kind) for u, e in covered.seams()] == []
    assert {base(s.kernel) for s in covered.steps} == kernels
    run = execute(covered, inputs, check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        want = model.double()(*(x.double() for x in inputs)).numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-3, atol=1e-5)


def test_a_linear_over_more_tokens_than_one_call_takes_stays_token_major():
    """Planned only: 8192 tokens are two of gemm_tm's batches."""
    model = nn.Sequential(nn.Linear(32, 64), nn.LayerNorm(64)).eval()
    covered = plan(capture(model, (torch.randn(8, 1024, 32),)))
    assert [base(s.kernel) for s in covered.steps] == ["gemm_tm", "layernorm_rows"]
    assert covered.host_ops == [] and covered.seams() == []
    assert covered.steps[0].case.params["batch"] == 2
