"""Legalisation (:mod:`ipu_compiler.rewrite`): each rule keeps the graph's
values (the rewritten graph, run on the host, gives the original's outputs),
and applies exactly where it says."""

from __future__ import annotations

import warnings
from collections import Counter
from functools import partial
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler.capture import Graph, capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import host_eval, plan
from ipu_compiler.rewrite import expand_attention, legalize, split_linear
from ipu_compiler.units import Plan
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")

REGISTRY = default_registry()


def _legal(graph: Graph) -> Graph:
    return legalize(graph, REGISTRY, "fp32")


class Fused(nn.Module):
    """ViT's attention: one q|k|v Linear, unbound into q, k and v."""

    def __init__(self, d: int = 128, heads: int = 2) -> None:
        super().__init__()
        self.heads, self.qkv = heads, nn.Linear(d, 3 * d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        return nn.functional.scaled_dot_product_attention(*qkv.unbind(0))


class GQA(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=0.3, enable_gqa=True
        )


class Masked(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        mask = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).triu(1)
        return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class MaskedBy(nn.Module):
    def __init__(self, mask: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mask", mask)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=self.mask)


class Fn(nn.Module):
    def __init__(self, f: Any) -> None:
        super().__init__()
        self.f = f

    def forward(self, *x: torch.Tensor) -> torch.Tensor:
        return self.f(self, *x)


class Film(nn.Module):
    """One token: FiLM's scale | bias halves are ranges of the Linear's output,
    which reads a Mish only it reads (DP3's condition encoder)."""

    def __init__(self) -> None:
        super().__init__()
        self.cond = nn.Linear(16, 256)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        film = self.cond(nn.functional.mish(c)).view(1, 2, 128)
        return x * film[:, 0] + film[:, 1]


class Overlap(nn.Module):
    """Two readers taking overlapping features: no split."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(128, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc(x)
        return y[..., :160].sum(-1) + y[..., 96:].sum(-1)


class Returned(nn.Module):
    """A fused Linear whose blocks are read apart, but which is also returned
    whole: no split."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(128, 384)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.fc(x)
        return y[..., :128] * y[..., 128:256] + y[..., 256:], y


def _run(graph: Graph, inputs: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    values = {n: torch.from_numpy(v.data) for n, v in graph.values.items() if v.data is not None}
    values.update({n: t.double() for n, t in zip(graph.inputs, inputs, strict=True)})
    for node in graph.nodes:
        values[node.out] = host_eval(node, values)
    return [values[o] for o in graph.outputs]


def _ops(graph: Graph) -> Counter[str]:
    return Counter(n.op for n in graph.nodes)


class Patches(nn.Module):
    def __init__(self, k: int = 4, stride: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, k, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Eager(nn.Module):
    """GPT-2's attention and MLP as Hugging Face writes them: one q|k|v
    ``addmm``, split; attention in matrix products; the tanh GELU's formula."""

    def __init__(self, mask: str = "where", d: int = 128, heads: int = 2, n: int = 9) -> None:
        super().__init__()
        self.heads, self.mask = heads, mask
        self.w = nn.ParameterList(nn.Parameter(torch.randn(d, o) / d**0.5) for o in (3 * d, d, d))
        self.b = nn.ParameterList(nn.Parameter(torch.randn(o)) for o in (3 * d, d, d))
        self.register_buffer("kept", torch.ones(n, n, dtype=torch.bool).tril()[None, None])

    def linear(self, i: int, x: torch.Tensor) -> torch.Tensor:
        flat = torch.addmm(self.b[i], x.view(-1, x.shape[-1]), self.w[i])
        return flat.view(*x.shape[:-1], -1)

    def masked(self, s: torch.Tensor) -> torch.Tensor:
        low = torch.finfo(torch.float32).min
        if self.mask == "where":
            return torch.where(self.kept, s, torch.full([], low))
        if self.mask == "add":
            return s + torch.zeros(self.kept.shape).masked_fill(~self.kept, low)
        if self.mask == "window":  # causal, and the last 4 keys only
            return torch.where(self.kept.triu(-3), s, torch.full([], low))
        return s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = (
            p.view(b, n, self.heads, -1).transpose(1, 2) for p in self.linear(0, x).split(d, dim=2)
        )
        s = self.masked(q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5)
        y = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(b, n, d)
        y = self.linear(1, y) + x
        h = self.linear(2, y)
        return 0.5 * h * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (h + 0.044715 * torch.pow(h, 3))))


CASES = {
    "fused": (Fused, ((1, 10, 128),)),
    "gqa": (GQA, ((1, 4, 7, 32), (1, 2, 7, 32), (1, 2, 7, 32))),
    "masked": (Masked, ((1, 2, 5, 16), (1, 2, 5, 16), (1, 2, 5, 16))),
    "film": (Film, ((1, 128), (1, 16))),
    "overlap": (Overlap, ((3, 128),)),
    "patches": (Patches, ((2, 3, 8, 12),)),
    "returned": (Returned, ((3, 128),)),
    "eager": (Eager, ((1, 9, 128),)),
    "eager_added_mask": (partial(Eager, "add"), ((1, 9, 128),)),
    "eager_window": (partial(Eager, "window"), ((1, 9, 128),)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_legal_graph_computes_the_original(name):
    make, shapes = CASES[name]
    torch.manual_seed(0)
    inputs = tuple(torch.randn(*s) for s in shapes)
    graph = capture(make().eval(), inputs)
    want, got = _run(graph, inputs), _run(_legal(graph), inputs)
    for w, g in zip(want, got, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-12, atol=1e-12)


def test_attention_becomes_three_ipu_ops_its_name_kept():
    q, k = torch.randn(1, 4, 7, 32), torch.randn(1, 2, 7, 32)
    graph = capture(GQA(), (q, k, k))
    (sdpa,) = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
    out = expand_attention(graph)
    assert [n.op for n in out.nodes] == [
        "ipu.attn_scores.default", "ipu.attn_softmax.default", "ipu.attn_softmax.default",
        "ipu.attn_v.default",
    ]  # fmt: skip
    scores, e, rv, o = out.nodes
    assert scores.args[2] is True and e.args[1] == 0.3 and (e.item, rv.item) == (0, 1)
    assert o.out == sdpa.out and out.values[rv.out].shape == (1, 4, 7)


def test_an_explicit_mask_is_the_scores_bias():
    """Also of a query that may read no key: torch gives it 0."""
    q = torch.randn(1, 2, 5, 16)
    graph = expand_attention(capture(Masked(), (q, q, q)))
    assert _ops(graph)["aten.scaled_dot_product_attention.default"] == 0
    scores = next(n for n in graph.nodes if n.op == "ipu.attn_scores.default")
    assert graph.values[scores.args[3]].shape == (5, 5)


@pytest.mark.parametrize("shape", [(1, 2, 5, 5), (2, 1, 5, 5)])
def test_a_mask_of_each_heads_or_batchs_own_is_added_to_the_scores(shape):
    """attn_scores_hd takes one mask for all: this one is a step of its own."""
    q, mask = torch.randn(2, 2, 5, 16), torch.ones(shape, dtype=torch.bool)
    mask[0, 0, 0, 1:] = False
    mask[-1, -1, 0, 2:] = False
    given = Fn(lambda s, q, m: nn.functional.scaled_dot_product_attention(q, q, q, m))
    for graph in (capture(given, (q, mask)), capture(MaskedBy(mask), (q,))):
        expanded = expand_attention(graph)
        assert _ops(expanded)["aten.scaled_dot_product_attention.default"] == 0
        scores = next(n for n in expanded.nodes if n.op == "ipu.attn_scores.default")
        assert scores.arguments()["bias"] is None
        (add,) = expanded.users(scores.out)
        assert add.op == "aten.add.Tensor"
        assert {u.op for u in expanded.users(add.out)} == {"ipu.attn_softmax.default"}


_LOWEST = torch.finfo(torch.float32).min


def _sdpa(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return nn.functional.scaled_dot_product_attention(q, q, q, mask)


def _by_hand(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.softmax(q @ q.transpose(-1, -2) / 4 + mask, -1) @ q


#: ``f(q, mask)`` and what the mask holds where a key is hidden (0 elsewhere).
RUN_TIME_MASKS = {
    "infinite": (_sdpa, -torch.inf),
    "lowest": (_sdpa, _LOWEST),
    "by_hand": (_by_hand, -torch.inf),
    "two_layers": (lambda q, m: _sdpa(_sdpa(q, m), m), -torch.inf),
    "and_a_bias": (lambda q, m: _sdpa(q, m + torch.eye(5, dtype=q.dtype)), -torch.inf),
    "a_heads_own": (lambda q, m: _sdpa(q, m.expand(1, 2, 5, 5)), -torch.inf),
    "times_the_lowest": (lambda q, m: _sdpa(q, m * _LOWEST), 1.0),
}


@pytest.mark.parametrize("name", sorted(RUN_TIME_MASKS))
def test_a_run_time_mask_of_numbers_hides_its_keys(name):
    """Every score a kernel reads is finite, and the result is torch's."""
    f, hidden = RUN_TIME_MASKS[name]
    torch.manual_seed(0)
    q = torch.randn(1, 2, 5, 16)
    mask = torch.zeros(5, 5).masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), hidden)
    covered = plan(capture(Fn(lambda _, q, m: f(q, m)), (q, mask)))
    clamps = [h.node.op for h in covered.host_ops]
    assert clamps == ([] if name == "times_the_lowest" else ["aten.clamp.default"])
    run = execute(covered, [q, mask], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = f(q.double(), mask.double()).numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-4, atol=1e-5)


def test_layers_with_one_mask_prepare_it_once():
    """A boolean mask's numbers are the host's work: the same for each layer."""

    def layers(_: Any, q: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        for _i in range(3):
            q = _sdpa(q, m[None, None])
        return q

    torch.manual_seed(0)
    q, mask = torch.randn(1, 2, 5, 16), torch.ones(5, 5, dtype=torch.bool).tril()
    covered = plan(capture(Fn(layers), (q, mask)))
    once = Counter(h.node.op for h in covered.host_ops)
    assert once == {"aten.where.Scalar": 2, "aten.any.dim": 1}
    run = execute(covered, [q, mask], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = layers(None, q.double(), mask).numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-4, atol=1e-5)


def test_random_values_are_not_shared():
    f = Fn(lambda _, x: x + torch.randn(4, 128, dtype=x.dtype) * torch.randn(4, 128, dtype=x.dtype))
    legal = _legal(capture(f, (torch.randn(4, 128),)))
    assert sum("randn" in n.op for n in legal.nodes) == 2


def test_a_residual_before_a_softmax_is_no_mask():
    f = Fn(lambda self, x: torch.softmax(x + self.layer(x), -1))
    f.layer = nn.Linear(128, 128)
    assert plan(capture(f.eval(), (torch.randn(4, 128),))).host_ops == []


def test_a_mask_a_kernel_computes_is_not_clamped_on_the_host():
    layer = nn.Linear(5, 5)
    f = Fn(lambda self, q, x: _sdpa(q, self.layer(x)))
    f.layer = layer
    covered = plan(capture(f.eval(), (torch.randn(1, 2, 5, 16), torch.randn(5, 5))))
    assert covered.host_ops == []


def test_a_fused_qkv_linear_is_split_by_its_readers():
    x = torch.randn(1, 10, 128)
    graph = split_linear(capture(Fused().eval(), (x,)))
    linears = [n for n in graph.nodes if n.op == "aten.linear.default"]
    assert [graph.values[n.out].shape for n in linears] == [(1, 10, 128)] * 3
    assert [graph.values[n.args[1]].target for n in linears] == [
        "qkv.weight[0:128]", "qkv.weight[128:256]", "qkv.weight[256:384]",
    ]  # fmt: skip
    views = [n for n in graph.nodes if n.op == "aten.as_strided.default"]
    assert [v.args[0] for v in views] == [n.out for n in linears]
    assert not any(n.op in ("aten.permute.default", "aten.select.int") for n in graph.nodes)


def test_a_range_block_is_split_too_each_with_the_activation_it_fused():
    """FiLM's bias half would be a table past its buffer's first row: split,
    each half's Linear reads a Mish of its own (so each fuses it)."""
    graph = split_linear(capture(Film().eval(), (torch.randn(1, 128), torch.randn(1, 16))))
    ops = _ops(graph)
    assert ops["aten.linear.default"] == 2 and ops["aten.mish.default"] == 2
    linears = [n for n in graph.nodes if n.op == "aten.linear.default"]
    assert len({n.args[0] for n in linears}) == 2
    assert all(len(graph.users(n.args[0])) == 1 for n in linears)


@pytest.mark.parametrize("make, shapes", [(Overlap, ((3, 128),)), (Returned, ((3, 128),))])
def test_no_split_when_the_blocks_overlap_or_it_is_returned(make, shapes):
    torch.manual_seed(0)
    inputs = tuple(torch.randn(*s) for s in shapes)
    graph = capture(make().eval(), inputs)
    assert _ops(split_linear(graph))["aten.linear.default"] == 1


@pytest.mark.parametrize(
    ("head_dim", "limit"), [(258, "head_dim = 258"), (150, "head_dim / min(head_dim, 128)")]
)
def test_attention_the_kernels_refuse_names_the_limit(head_dim, limit):
    """A head_dim past 256, and one between 128 and 256: the scores and P.V
    steps are host ops that say why."""
    q = torch.randn(1, 2, 8, head_dim)
    covered = plan(capture(GQA(), (q, q, q)))
    reasons = {h.node.op: h.reason for h in covered.host_ops}
    assert set(reasons) == {"ipu.attn_scores.default", "ipu.attn_v.default"}
    assert limit in reasons["ipu.attn_scores.default"]
    assert [s.kernel for s in covered.steps] == ["attn_softmax_tm"]


def test_a_convolution_over_whole_patches_no_kernel_takes_is_a_linear():
    # batch 2: the convolution kernels take batch 1
    graph = _legal(capture(Patches().eval(), (torch.randn(2, 3, 8, 12),)))
    ops = _ops(graph)
    assert ops["aten.convolution.default"] == 0 and ops["aten.linear.default"] == 1
    (linear,) = [n for n in graph.nodes if n.op == "aten.linear.default"]
    assert graph.values[linear.out].shape == (2, 2, 3, 8)  # images, patches, channels
    assert graph.values[linear.args[1]].shape == (8, 48)


def test_an_overlapping_convolution_stays():
    graph = _legal(capture(Patches(4, 2).eval(), (torch.randn(1, 3, 8, 8),)))
    assert _ops(graph)["aten.convolution.default"] == 1


class _Downsample(nn.Module):
    """ConvNeXt / U-Net's 2x2 stride-2 convolution, with BatchNorm and ReLU."""

    def __init__(self) -> None:
        super().__init__()
        self.conv, self.bn = nn.Conv2d(8, 16, 2, 2), nn.BatchNorm2d(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.conv(x)))


def test_a_patch_convolution_a_kernel_takes_stays_fused():
    covered = plan(capture(_Downsample().eval(), (torch.randn(1, 8, 16, 16),)))
    assert covered.host_ops == []
    assert [s.match.op for s in covered.steps] == ["conv2d"]


def _planned(model: nn.Module, x: torch.Tensor) -> Plan:
    return plan(capture(model.eval(), (x,)))


@pytest.mark.parametrize("mask", ["where", "add", "none"])
def test_a_model_that_spells_its_ops_out_runs_on_kernels(mask):
    """Every op a kernel's, every hand-over in place, and torch's result."""
    torch.manual_seed(0)
    model, x = Eager(mask), torch.randn(1, 9, 128)
    covered = _planned(model, x)
    assert covered.host_ops == [] and covered.seams() == []
    kernels = Counter(s.kernel for s in covered.steps)
    assert kernels["attn_scores_hd"] == kernels["attn_softmax_tm"] == kernels["attn_v_hd"] == 1
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = model.double()(x.double()).detach().numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-4, atol=1e-5)


def test_eager_attention_under_another_mask_stays_as_written():
    torch.manual_seed(0)
    legal = _legal(capture(Eager("window").eval(), (torch.randn(1, 9, 128),)))
    ops = Counter(n.op for n in legal.nodes)
    assert ops["aten.bmm.default"] == 2 and not ops["ipu.attn_scores.default"]


class NearGelu(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(0.8 * (x + 0.044715 * torch.pow(x, 3))))


def test_a_formula_with_another_constant_is_no_gelu():
    legal = _legal(capture(NearGelu(), (torch.randn(4, 128),)))
    assert not any(n.op == "aten.gelu.default" for n in legal.nodes)


class Rescaled(nn.Module):
    """``b beta + x W``: no Linear unless ``beta`` is 1."""

    def __init__(self) -> None:
        super().__init__()
        self.w, self.b = nn.Parameter(torch.randn(128, 64)), nn.Parameter(torch.randn(64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.addmm(self.b, x, self.w, beta=2)


def test_a_rescaled_addmm_is_left_to_the_host():
    legal = _legal(capture(Rescaled(), (torch.randn(4, 128),)))
    assert [n.op for n in legal.nodes] == ["aten.addmm.default"]
