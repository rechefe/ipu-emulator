"""Concatenation as a kernel step (:mod:`ipu_compiler.patterns.concat`): the
``concat`` kernel copies two tables into a third, in the storage a reader
takes, so a concatenation whose parts a kernel, the host or both write, read
by one claim through several nodes, nested in another, or sharing a part with
another, costs no row through the host."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from torch import nn

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.patterns.concat import OPS
from ipu_compiler.planner import Plan, plan

warnings.filterwarnings("ignore")


class HostPart(nn.Module):
    """A convolution's output and a model input, concatenated along the height."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.c = nn.Conv2d(64, 64, 3, padding=1), nn.Conv2d(64, 64, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.c(torch.cat([self.a(x), y], dim=2))


class RMS(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class TwoNodesRead(nn.Module):
    """RMSNorm reads the concatenation in two nodes (``pow`` and ``mul``) of
    one claim."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.n = nn.Linear(64, 128), nn.Linear(64, 128), RMS()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.n(torch.cat([self.a(x), self.b(y)], dim=1))


class ClassToken(nn.Module):
    """ViT's class token: a parameter expanded (an index op the host runs)
    ahead of the patches."""

    def __init__(self) -> None:
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, 128))
        self.a, self.b = nn.Linear(128, 128), nn.Linear(128, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(torch.cat([self.cls.expand(x.shape[0], -1, -1), self.a(x)], dim=1))


class Nested(nn.Module):
    """``cat(cat(a, b), c)`` along one dimension."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = (nn.Conv2d(64, 64, 3, padding=1) for _ in range(3))
        self.d = nn.Conv2d(64, 64, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        inner = torch.cat([self.a(x), self.b(y)], 2)
        return self.d(torch.cat([inner, self.c(z)], 2))


class SharedPart(nn.Module):
    """One kernel's output in two concatenations: each copies it."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.f, self.g = (nn.Linear(64, 64) for _ in range(3))

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.a(x)
        return self.f(torch.cat([p, y], 0)), self.g(torch.cat([p, z], 0))


class SkipConcat(nn.Module):
    """A 1-d U-Net's skip: channels of time-major rows, the first part's a
    multiple of 128, the second's not."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Conv1d(64, 256, 3, padding=1), nn.Conv1d(64, 160, 3, padding=1)
        self.c = nn.Conv1d(416, 64, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c(torch.cat([self.a(x), self.b(x)], dim=1))


class NarrowChannels(nn.Module):
    """64 + 64 channels of time-major rows: each row holds elements of both."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.c = nn.Conv1d(64, 64, 3, padding=1), nn.Conv1d(128, 64, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.c(torch.cat([self.a(x), y], dim=1))


CASES = {
    "skip_concat": (SkipConcat, [(1, 64, 8)], 1),
    "narrow_channels": (NarrowChannels, [(1, 64, 16)] * 2, 1),
    "host_part": (HostPart, [(1, 64, 8, 8)] * 2, 1),
    "two_nodes_read": (TwoNodesRead, [(1, 8, 64)] * 2, 1),
    "class_token": (ClassToken, [(1, 4, 128)], 1),
    "nested": (Nested, [(1, 64, 8, 8)] * 3, 2),
    "shared_part": (SharedPart, [(8, 64)] * 3, 2),
}


def _run(name: str):
    make, shapes, _ = CASES[name]
    torch.manual_seed(0)
    model = make().eval()
    inputs = [torch.randn(*s) for s in shapes]
    return model, inputs, plan(capture(model, tuple(inputs)))


def _copies(covered: Plan) -> int:
    return sum(s.match.op in OPS for s in covered.steps)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_kernel_does_the_concatenation(name):
    _, _, covered = _run(name)
    assert _copies(covered) == CASES[name][2]
    assert covered.host_ops == [] and covered.seams() == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_concatenation_step_computes_the_original(name):
    model, inputs, covered = _run(name)
    run = execute(covered, [t.clone() for t in inputs], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    with torch.no_grad():
        want = model.double()(*(t.double() for t in inputs))
    for got, w in zip(run.outputs, want if isinstance(want, tuple) else (want,), strict=True):
        np.testing.assert_allclose(got, w.numpy(), rtol=1e-5, atol=1e-5)
