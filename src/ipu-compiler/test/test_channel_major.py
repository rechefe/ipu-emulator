"""The channel-major convolutions (pixels in the lanes, a channel's plane with
a zero pad ring): each convolution the conv2d pattern claims also has its
``*_cm`` candidates, and with the pixel-major kernels taken out of the
registry the planner covers a model with them alone, computing the original."""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import Plan, plan
from ipu_harness.registry import default_registry

warnings.filterwarnings("ignore")


class MBConv(nn.Module):
    """MobileNetV2's block: expand, depthwise 3x3, project, the skip."""

    def __init__(self, c: int = 16, e: int = 4) -> None:
        super().__init__()
        self.a = nn.Conv2d(c, c * e, 1)
        self.d = nn.Conv2d(c * e, c * e, 3, padding=1, groups=c * e)
        self.p = nn.Conv2d(c * e, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.p(F.silu(self.d(F.silu(self.a(x)))))


class Depthwise5(nn.Module):
    """A 5x5 depthwise between pointwise convolutions, ReLU: a ring of 2."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.p = nn.Conv2d(8, 24, 1), nn.Conv2d(24, 8, 1)
        self.d = nn.Conv2d(24, 24, 5, padding=2, groups=24)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.p(torch.relu(self.d(torch.relu(self.a(x)))))


class Dense(nn.Module):
    """A 3x3 'same' convolution, then a stride-2 one."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Conv2d(8, 16, 3, padding=1)
        self.b = nn.Conv2d(16, 16, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(F.silu(self.a(x)))


class ReluPair(nn.Module):
    """Two 3x3 convolutions with ReLU: conv2d_cm_cps's column phases."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Conv2d(8, 8, 3, padding=1), nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.b(torch.relu(self.a(x))))


#: Each model: its input shape, the kernels covering it, and its host copies.
CASES = {
    "mbconv": (MBConv, (1, 16, 12, 12), ["pwconv2d_cm", "dwconv2d_cm", "pwconv2d_cm"], 0),
    "depthwise5": (Depthwise5, (1, 8, 10, 10), ["pwconv2d_cm", "dwconv2d_cm", "pwconv2d_cm"], 0),
    # conv2d_cm_s2 reads x split in 2x2 phases, which conv2d_cm_s1 does not write
    "dense": (Dense, (1, 8, 20, 20), ["conv2d_cm_s1", "conv2d_cm_s2"], 1),
    "relu_pair": (ReluPair, (1, 8, 6, 14), ["conv2d_cm_cps", "conv2d_cm_cps"], 0),
}


def _channel_major_only():
    full = default_registry()
    kept = {n: m for n, m in full.manifests.items() if m.op not in ("conv2d", "dwconv2d")}
    return replace(full, manifests=MappingProxyType(kept))


def _plan(name: str) -> tuple[nn.Module, torch.Tensor, Plan]:
    make, shape, _, _ = CASES[name]
    torch.manual_seed(0)
    model = make().eval()
    x = torch.randn(*shape)
    return model, x, plan(capture(model, (x,)), registry=_channel_major_only())


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_channel_major_kernels_cover_the_model(name):
    _, _, covered = _plan(name)
    assert [s.match.op for s in covered.steps] == CASES[name][2]
    assert covered.host_ops == []
    assert len(covered.seams()) == CASES[name][3]


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_channel_major_plan_computes_the_original(name):
    model, x, covered = _plan(name)
    run = execute(covered, [x.clone()], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        want = model.double()(x.double())
    np.testing.assert_allclose(run.outputs[0], want.numpy(), rtol=1e-4, atol=1e-4)
