"""The legalised graph computes what the model does, on the host in float64.

The executor holds each step to the legalised graph, so a rewrite that changes
the values passes every one of its checks: only the comparison with torch sees
it. Batches of 1 to 9 images, square shapes (a batch as large as an axis or a
kernel's weights), and the ops a rewrite moves work across.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ipu_compiler.capture import Graph, capture
from ipu_compiler.host import host_eval
from ipu_compiler.planner import fold_constants, plan
from ipu_compiler.rewrite import legalize
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")

R = torch.randn


class Fn(nn.Module):
    """``f(self, *inputs)``, with the modules it uses."""

    def __init__(self, f: Callable[..., Any], **held: nn.Module) -> None:
        super().__init__()
        self.f = f
        for name, module in held.items():
            setattr(self, name, module)

    def forward(self, *x: torch.Tensor) -> Any:
        return self.f(self, *x)


def _layer(layer: nn.Module) -> Fn:
    return Fn(lambda s, x: s.c(x), c=layer)


def _wide(t: torch.Tensor) -> torch.Tensor:
    return t.double() if t.is_floating_point() else t


def _on_host(graph: Graph, inputs: tuple[torch.Tensor, ...]) -> list[np.ndarray]:
    """The graph's outputs computed on the host, node by node."""
    values = {n: _wide(t) for n, t in zip(graph.inputs, inputs, strict=True)}
    for name, value in graph.values.items():
        if value.data is not None:
            values[name] = _wide(torch.from_numpy(value.data))
    for node in graph.nodes:
        values[node.out] = host_eval(node, values)
    return [values[name].numpy() for name in graph.outputs]


def check(model: nn.Module, *inputs: torch.Tensor) -> None:
    """``model``'s legalised graph gives torch's outputs, and it can be planned."""
    graph = capture(model.eval(), inputs)
    legal = legalize(fold_constants(graph)[0], default_registry(), "fp32")
    got = _on_host(legal, inputs)
    plan(graph)
    with torch.no_grad():
        want = model.double()(*map(_wide, inputs))
    for g, w in zip(got, want if isinstance(want, tuple) else (want,), strict=True):
        assert g.shape == tuple(w.shape)
        np.testing.assert_allclose(g, w.numpy(), rtol=1e-6, atol=1e-6)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8, 9])
@pytest.mark.parametrize(
    "layer",
    [
        lambda: nn.Conv2d(4, 4, 3, padding=1),
        lambda: nn.Conv2d(4, 2, 1, bias=False),
        lambda: nn.Conv2d(4, 8, 3, stride=2, padding=1),
        lambda: nn.Conv2d(4, 4, 3, padding=1, groups=4),
        lambda: nn.Conv2d(4, 8, 2, stride=2),
        lambda: nn.ConvTranspose2d(4, 8, 2, stride=2),
        lambda: nn.GroupNorm(2, 4),
        lambda: nn.BatchNorm2d(4),
        lambda: nn.MaxPool2d(2),
        lambda: nn.AvgPool2d(2),
        lambda: nn.Upsample(scale_factor=2),
        lambda: nn.Upsample(scale_factor=2, mode="bilinear"),
    ],
    ids=lambda f: str(f()),
)
def test_a_layer_on_a_batch_of_images(layer, batch):
    check(_layer(layer()), R(batch, 4, 8, 8))


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_a_1d_convolution_on_a_batch(batch):
    check(_layer(nn.Conv1d(4, 8, 3)), R(batch, 4, 16))


@pytest.mark.parametrize("dims", [0, 1, 2, (0, 1), (1, 2), (0, 1, 2)])
@pytest.mark.parametrize("shape", [(4, 4, 16), (2, 2, 16), (8, 8, 8), (4, 5, 16)])
@pytest.mark.parametrize("keep", [False, True])
def test_a_mean_over_any_axes(shape, dims, keep):
    check(Fn(lambda s, x: x.mean(dims, keepdim=keep)), R(*shape))


@pytest.mark.parametrize("dims", [0, (0, 1), (2, 3), (1, 2, 3)])
@pytest.mark.parametrize("batch", [2, 4])
def test_a_mean_of_maps_over_any_axes(batch, dims):
    check(Fn(lambda s, x: x.mean(dims)), R(batch, 4, 4, 4))


@pytest.mark.parametrize("tokens", [(1, 2, 16), (4, 2, 16), (2, 2, 16), (2, 16), (1, 16), (16,)])
def test_pooled_images_added_to_what_has_another_rank(tokens):
    """The images' axis is not axis 0 of a sum with more axes."""
    model = Fn(lambda s, x, e: F.relu(s.c(x)).mean((2, 3)) + e, c=nn.Conv2d(3, 16, 3, padding=1))
    check(model, R(2, 3, 8, 8), R(*tokens))


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("pad", [(1, 1, 1, 1), (0, 1, 0, 1), (2, 2, 1, 1), (1, 1)])
@pytest.mark.parametrize(
    "layer", [lambda: nn.Conv2d(4, 8, 3), lambda: nn.ConvTranspose2d(4, 8, 2, stride=2)],
    ids=["conv", "transposed"],
)  # fmt: skip
def test_a_padding_before_a_2d_convolution(layer, pad, batch):
    check(Fn(lambda s, x: s.c(F.pad(x, pad)), c=layer()), R(batch, 4, 6, 6))


@pytest.mark.parametrize("layer", [nn.Conv1d(4, 8, 2), nn.ConvTranspose1d(4, 8, 2, stride=2)])
def test_a_padding_before_a_1d_convolution(layer):
    check(Fn(lambda s, x: s.c(F.pad(x, (1, 1))), c=layer), R(1, 4, 6))


@pytest.mark.parametrize(
    ("queries", "keys"),
    [((b, h), (1, k)) for b in (1, 2, 3) for h in (1, 2, 4) for k in sorted({1, h})]
    + [((b, h), (b, 1)) for b in (2, 3) for h in (2, 4)],
)
def test_attention_with_keys_expanded_over_batch_and_heads(queries, keys):
    """One batch's keys, or one head's, for every query's."""
    shape = (*queries, 6, 16)
    model = Fn(
        lambda s, q, k, v: F.scaled_dot_product_attention(q, k.expand(shape), v.expand(shape))
    )
    check(model, R(*queries, 5, 16), R(*keys, 6, 16), R(*keys, 6, 16))


@pytest.mark.parametrize("first", [0, 1, 8])
def test_attention_of_a_slice_to_itself(first):
    """Q and K one value, only one of the two reads converted to other rows."""

    def attend(s, x, v):
        q = s.l(x)[first : first + 16].view(1, 16, 4, 32).transpose(1, 2)
        return F.scaled_dot_product_attention(q, q, v)

    check(Fn(attend, l=nn.Linear(128, 128)), R(40, 128), R(1, 4, 16, 32))
