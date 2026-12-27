"""Models a rule or an idiom must not take for the one it rewrites: each
legalised graph computes what the model does on the host, and its plan does on
the emulator."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler.capture import Graph, capture
from ipu_compiler.execute import execute
from ipu_compiler.host import host_eval
from ipu_compiler.planner import fold_constants, plan
from ipu_compiler.rewrite import legalize
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")

F = nn.functional


def _legal(model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> Graph:
    return legalize(fold_constants(capture(model.eval(), inputs))[0], default_registry(), "fp32")


def _run(graph: Graph, inputs: tuple[torch.Tensor, ...]) -> list[np.ndarray]:
    values = {n: torch.from_numpy(v.data) for n, v in graph.values.items() if v.data is not None}
    values.update({n: t.double() for n, t in zip(graph.inputs, inputs, strict=True)})
    for node in graph.nodes:
        values[node.out] = host_eval(node, values)
    return [values[o].numpy() for o in graph.outputs]


class Eager(nn.Module):
    """Attention in matrix products, with one thing about it changed."""

    def __init__(self, change: str) -> None:
        super().__init__()
        self.change = change
        self.register_buffer("later", torch.ones(5, 5, dtype=torch.bool).triu(1))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        s = q @ k.transpose(-1, -2)
        if self.change == "whole map":
            return torch.softmax(s.flatten(-2), -1).view_as(s) @ v
        s = s * (-0.3 if self.change == "negative scale" else 0.3)
        if self.change == "over queries":
            return torch.softmax(s, -2) @ v
        if self.change in ("masked_fill", "masked_fill, every other key"):
            hidden = self.later if self.change == "masked_fill" else self.later.roll(1, 1)
            s = s.masked_fill(hidden, -torch.inf)
        return torch.softmax(s, -1) @ v


class Named(nn.Module):
    """Parameters named as a rule might name what it makes of ``w``."""

    def __init__(self) -> None:
        super().__init__()
        self.w, self.w_t = (nn.Parameter(torch.randn(16, 16)) for _ in range(2))
        self.w_0_8 = nn.Parameter(torch.randn(8, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.w)
        halves = y[:, :8] * y[:, 8:]
        return x @ self.w + F.linear(x, self.w_t) + torch.cat([halves, F.linear(x, self.w_0_8)], 1)


class SDPA(nn.Module):
    def __init__(self, **kwargs: object) -> None:
        super().__init__()
        self.kwargs = kwargs

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, **self.kwargs)


class Sorted(nn.Module):
    """A tensor only a keyword argument reads."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        order = torch.sort(-x[0])[1]
        return torch.searchsorted(x[0], x[1], sorter=order) * 1.0


class EmptyCat(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros(0), x], 1) + x


class Fn(nn.Module):
    """A function; ``net``: a module it calls."""

    def __init__(self, fn: Callable[..., torch.Tensor], net: nn.Module | None = None) -> None:
        super().__init__()
        self.fn, self.net = fn, net

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        return self.fn(*xs) if self.net is None else self.fn(self.net, *xs)


def _expanded(kv: torch.Tensor, axis: int) -> torch.Tensor:
    """Two heads as four: ``axis`` 2, each twice in a row (``repeat_kv``);
    1, the pair of them twice."""
    b, h, n, d = kv.shape
    shape = (b, h, 2, n, d) if axis == 2 else (b, 2, h, n, d)
    return kv.unsqueeze(axis).expand(shape).reshape(b, 2 * h, n, d)


def _shared(k_axis: int | None, v_axis: int | None) -> Fn:
    """Attention of four heads, K's and V's pairs of heads expanded so (or
    four of their own)."""

    def fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        k = k if k_axis is None else _expanded(k[:, :2], k_axis)
        v = v if v_axis is None else _expanded(v[:, :2], v_axis)
        return F.scaled_dot_product_attention(q, k, v)

    return Fn(fn)


def _qkv(q: tuple[int, ...], kv: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return q, kv, kv


HEADS = _qkv((1, 4, 5, 16), (1, 4, 6, 16))
ONE = _qkv((1, 5, 16), (1, 5, 16))
CASES = {
    **{c: (Eager(c), ONE) for c in (
        "none", "whole map", "over queries", "negative scale", "masked_fill",
        "masked_fill, every other key")},
    "a clashing name": (Named(), ((3, 16),)),
    "a query broadcast over the batch": (SDPA(), _qkv((1, 4, 5, 16), (2, 4, 6, 16))),
    "a query broadcast over the heads": (SDPA(), _qkv((1, 1, 5, 16), (1, 4, 6, 16))),
    "no head axis": (SDPA(), _qkv((5, 16), (6, 16))),
    "sdpa, negative scale": (SDPA(scale=-0.3, is_causal=True), _qkv((1, 2, 5, 16), (1, 2, 5, 16))),
    "a keyword tensor": (Sorted(), ((2, 9),)),
    "an empty part": (EmptyCat(), ((3, 16),)),
    "heads repeated": (_shared(2, 2), HEADS),
    "heads tiled": (_shared(1, 1), HEADS),
    "K repeated, V tiled": (_shared(2, 1), HEADS),
    "only K repeated": (_shared(2, None), HEADS),
    "a difference that broadcasts": (Fn(lambda x, y: x - y), ((3, 16), (16,))),
    "a number less a tensor": (Fn(lambda x: 1 - x), ((3, 16),)),
    "a tensor less a number": (Fn(lambda x: x - 2), ((3, 16),)),
    "a scaled broadcast difference": (Fn(lambda x, y: torch.sub(x, y, alpha=2)), ((3, 16), (3, 1))),
    "a number over a tensor": (Fn(lambda x: 2 / (x * x + 1)), ((3, 16),)),
    "a quotient by zero": (Fn(lambda x: -(x.abs() + 1) / 0.0), ((3, 16),)),
    "whole quotients": (Fn(lambda x: x * ((x > 0).long() / 3)), ((3, 16),)),
    "whole differences": (Fn(lambda x: x * ((x > 0).long() - (x > 1).long())), ((3, 16),)),
    "a factor with more axes": (Fn(lambda x: x * torch.full((1, 1, 1), 2.0)), ((3, 16),)),
    "relu of a sum read twice": (Fn(lambda x, y: torch.relu(x + y) + (x + y)), ((3, 16),) * 2),
    "times one, returned": (Fn(lambda x: x * 1.0), ((3, 16),)),
    "times one, read twice": (Fn(lambda x: torch.cat([x * 1.0, (x * 1.0) / 1.0], 1) + 1), ((3, 16),)),
    "times one that broadcasts": (Fn(lambda x, y: x * torch.ones(3, 1, 1) + y), ((3, 16), (3, 3, 16))),
    "whole numbers times one": (Fn(lambda x: x * ((x > 0).long() * 1.0)), ((3, 16),)),
    "a difference and back": (Fn(lambda x: x - x * 0.5 + x), ((3, 16),)),
    "tokens regrouped": (
        Fn(lambda n, x: n(x.reshape(12, 16)).reshape(3, 4, 16), nn.Linear(16, 16)), ((4, 3, 16),)),
    "features regrouped": (
        Fn(lambda n, x: n(x.reshape(6, 32)).reshape(2, 3, 2, 16), nn.Linear(32, 32)), ((4, 3, 16),)),
}  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_the_legal_graph_and_the_plan_compute_the_model(name):
    model, shapes = CASES[name]
    torch.manual_seed(0)
    inputs = tuple(torch.randn(*s) for s in shapes)
    with torch.no_grad():
        want = model.double()(*(t.double() for t in inputs)).numpy()
    model.float()
    (got,) = _run(_legal(model, inputs), inputs)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    run = execute(plan(capture(model, inputs)), inputs, check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-4, atol=1e-5)


def test_the_plain_and_the_masked_fill_spelling_are_attention():
    """The controls: without the change, the idiom does apply."""
    for change in ("none", "masked_fill"):
        ops = Counter(
            n.op for n in _legal(Eager(change), tuple(torch.randn(1, 5, 16) for _ in "qkv")).nodes
        )
        assert ops["ipu.attn_scores.default"] == 1 and not ops["aten.bmm.default"], change


class HostMasked(nn.Module):
    """A softmax kernel fed a map the host masked with -inf."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("hidden", torch.arange(64) % 3 == 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(x.masked_fill(self.hidden, -torch.inf), -1)


def test_an_infinite_mask_before_a_softmax_kernel_runs():
    model, x = HostMasked().eval(), torch.randn(4, 64)
    covered = plan(capture(model, (x,)))
    assert any(s.kernel.startswith("softmax") for s in covered.steps)
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    np.testing.assert_allclose(run.outputs[0], model(x).numpy(), atol=1e-5)
