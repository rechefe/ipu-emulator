"""The convolutions the compiler's pattern reaches through the conv2d / dwconv2d
query schemas (``kernels/query_schemas.toml``): the older channel-major
kernels answer the same query as the pixel-major ones, a candidate is bound
only to a kernel that takes its tensors, and the P64 storage variants are
offered. One run on the emulator proves the channel-major stride-2 depthwise
kernel (MobileViT-S's 16x16 downsample) against torch."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
from torch import nn

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import plan
from ipu_compiler.selection import Claim, select
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")


class Without:
    """The default registry, without the kernels ``names`` (to make a variant
    the only one, so the planner must choose it)."""

    def __init__(self, *names: str) -> None:
        self.inner, self.names = default_registry(), set(names)

    def resolve(self, op: str, **query: Any) -> Any:
        return self.inner.resolve(op, **query)

    def accepting(self, op: str, **query: Any) -> tuple[Any, ...]:
        return tuple(
            v for v in self.inner.accepting(op, **query) if v.kernel_name not in self.names
        )


class Downsample(nn.Module):
    """MobileViT-S's stage-5 downsample, narrowed: a 3x3 stride-2 depthwise
    convolution, no bias, with a BatchNorm of identity statistics folded in."""

    def __init__(self, channels: int, bias: bool = False) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, 2, 1, groups=channels, bias=bias)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.dw(x))


def _claims(graph: Any) -> list[Claim]:
    """The claims selection makes of ``graph`` as the planner sees it."""
    return list(select(plan(graph).graph, default_registry(), "fp32").claims.values())


def _variants(graph: Any) -> list[set[str]]:
    return [{v.kernel for v in claim.variants} for claim in _claims(graph)]


def _graph(channels: int = 4, bias: bool = False) -> Any:
    torch.manual_seed(0)
    model = Downsample(channels, bias).eval()
    return model, capture(model, (torch.randn(1, channels, 16, 16),))


def test_the_channel_major_stride2_kernel_is_a_variant_of_the_depthwise_conv():
    _, graph = _graph()
    (names,) = _variants(graph)
    assert {"dwconv2d_tm", "depthwise_conv_stride2_16"} <= names


def test_a_bias_the_kernel_cannot_add_keeps_it_out():
    # The channel-major stride-2 kernels have no bias: a nonzero one is the
    # pixel-major kernel's.
    _, graph = _graph(bias=True)
    (names,) = _variants(graph)
    assert "dwconv2d_tm" in names
    assert "depthwise_conv_stride2_16" not in names


def test_the_stride2_16_kernel_runs_a_depthwise_downsample_on_the_emulator():
    model, graph = _graph(channels=4)
    covered = plan(graph, registry=Without("dwconv2d_tm", "dwconv2d_tm_c64"))  # type: ignore[arg-type]
    assert [s.kernel for s in covered.steps] == ["depthwise_conv_stride2_16"]
    assert not covered.host_ops
    x = torch.randn(1, 4, 16, 16)
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = model.double()(x.double()).detach().numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-5, atol=1e-6)


def test_every_variant_binds_the_tensors_it_has():
    # No kernel is bound a tensor it lacks or at a shape it does not take.
    _, graph = _graph()
    for claim in _claims(graph):
        for variant in claim.variants:
            tensors = variant.case.shapes
            for b in (*variant.match.inputs, *variant.match.outputs):
                assert b.tensor in tensors, (variant.kernel, b.tensor)


class Dense(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(16, 16, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


def test_the_p64_storage_variants_of_a_convolution_are_offered():
    graph = capture(Dense().eval(), (torch.randn(1, 16, 8, 8),))
    (names,) = _variants(graph)
    assert {"conv2d_tm", "conv2d_tm_c64", "conv2d_tm_c64b"} <= names
