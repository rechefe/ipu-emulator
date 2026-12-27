"""DP3's denoising network: one ``ConditionalUnet1D`` step, as plain torch.

The structure is diffusion_policy's ``ConditionalUnet1D`` with FiLM
conditioning, the UNet 3D Diffusion Policy (DP3) runs once per denoising step:

* a diffusion-step encoder: sinusoidal embedding -> Linear -> Mish -> Linear;
* the global condition: the step embedding concatenated with the observation
  feature (DP3's point-cloud encoder and state MLP, computed once per action);
* down path: per level two ``ConditionalResidualBlock1D`` then a stride-2
  ``Conv1d`` downsample (not after the last level); two mid blocks; up path:
  the skip concatenated on channels, two blocks, a ``ConvTranspose1d``
  upsample; a final ``Conv1d`` block and a 1x1 ``Conv1d`` to the action dim.

A residual block: ``Conv1d -> GroupNorm -> Mish``, FiLM (``scale * h + bias``,
both from ``Linear(Mish(cond))``), ``Conv1d -> GroupNorm -> Mish``, plus the
input (through a 1x1 ``Conv1d`` when the channel count changes).

The real DP3 sizes are :data:`DP3` (``down_dims`` 512 / 1024 / 2048, horizon
16, action dim 26, condition 128 + 256). :data:`SMALL` keeps every structural
feature at a quarter of the channels, for an emulator run in minutes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

__all__ = ["DP3", "SMALL", "Config", "ConditionalUnet1D", "example_inputs"]


@dataclass(frozen=True)
class Config:
    """One network's sizes.

    Attributes:
        action_dim: Channels of the noisy action sequence (and the output).
        horizon: Time steps of the action sequence.
        down_dims: Channels at each UNet level.
        step_embed: The diffusion-step embedding's width.
        global_cond: The observation feature's width.
        kernel: The residual blocks' convolution taps.
        groups: GroupNorm's groups.
    """

    action_dim: int = 26
    horizon: int = 16
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    step_embed: int = 128
    global_cond: int = 256
    kernel: int = 5
    groups: int = 8


#: The real DP3 network (pai_mapping's dp3 model prices the same shapes).
DP3 = Config()

#: The same structure at a quarter of the channels: every op, every seam.
SMALL = Config(down_dims=(128, 256, 512), step_embed=128, global_cond=128)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000) / (half - 1)
        freqs = torch.exp(torch.arange(half, dtype=t.dtype) * -scale)
        args = t[:, None] * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish."""

    def __init__(self, cin: int, cout: int, k: int, groups: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.Mish()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, cin: int, cout: int, cond: int, k: int, groups: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [Conv1dBlock(cin, cout, k, groups), Conv1dBlock(cout, cout, k, groups)]
        )
        self.cout = cout
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond, 2 * cout))
        self.residual_conv = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond).reshape(x.shape[0], 2, self.cout, 1)
        out = embed[:, 0, ...] * out + embed[:, 1, ...]
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """One denoising step: ``(sample [B, T, A], timestep [B], global_cond [B, G]) -> [B, T, A]``."""

    def __init__(self, config: Config = DP3) -> None:
        super().__init__()
        c = config
        dims = (c.action_dim, *c.down_dims)
        in_out = list(zip(dims[:-1], dims[1:], strict=True))
        cond = c.step_embed + c.global_cond
        k, g = c.kernel, c.groups
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(c.step_embed),
            nn.Linear(c.step_embed, 4 * c.step_embed),
            nn.Mish(),
            nn.Linear(4 * c.step_embed, c.step_embed),
        )
        mid = c.down_dims[-1]
        self.mid_modules = nn.ModuleList(
            [ConditionalResidualBlock1D(mid, mid, cond, k, g) for _ in range(2)]
        )
        self.down_modules = nn.ModuleList()
        for i, (a, b) in enumerate(in_out):
            last = i == len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(a, b, cond, k, g),
                        ConditionalResidualBlock1D(b, b, cond, k, g),
                        nn.Identity() if last else nn.Conv1d(b, b, 3, 2, 1),
                    ]
                )
            )
        self.up_modules = nn.ModuleList()
        for a, b in reversed(in_out[1:]):
            self.up_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(2 * b, a, cond, k, g),
                        ConditionalResidualBlock1D(a, a, cond, k, g),
                        nn.ConvTranspose1d(a, a, 4, 2, 1),
                    ]
                )
            )
        start = c.down_dims[0]
        self.final_conv = nn.Sequential(
            Conv1dBlock(start, start, k, g), nn.Conv1d(start, c.action_dim, 1)
        )

    def forward(
        self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor
    ) -> torch.Tensor:
        x = sample.moveaxis(-1, -2)  # [B, A, T]
        feature = torch.cat([self.diffusion_step_encoder(timestep), global_cond], dim=-1)
        skips = []
        for resnet, resnet2, downsample in cast("Iterable[nn.ModuleList]", self.down_modules):
            x = resnet2(resnet(x, feature), feature)
            skips.append(x)
            x = downsample(x)
        for block in self.mid_modules:
            x = block(x, feature)
        for resnet, resnet2, upsample in cast("Iterable[nn.ModuleList]", self.up_modules):
            x = torch.cat((x, skips.pop()), dim=1)
            x = upsample(resnet2(resnet(x, feature), feature))
        return self.final_conv(x).moveaxis(-1, -2)


def example_inputs(
    config: Config, seed: int = 0, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A batch-1 step's inputs: noisy actions, a timestep, an observation feature."""
    gen = torch.Generator().manual_seed(seed)
    sample = torch.randn(1, config.horizon, config.action_dim, generator=gen, dtype=dtype)
    timestep = torch.tensor([37.0], dtype=dtype)
    cond = torch.randn(1, config.global_cond, generator=gen, dtype=dtype)
    return sample, timestep, cond
