import torch


def reference(
    x: torch.Tensor, *, channels: int, frames: int, points: int, **_params: object
) -> dict[str, torch.Tensor]:
    """torch.max over each frame's points, float64: ``x [channels, frames *
    ftiles * 128]`` (frame f in lanes f * ftiles * 128 .., its first
    ``points`` lanes real, the rest padding) -> ``y [frames, channels]``."""
    frame = x.reshape(channels, frames, -1)[:, :, :points]
    return {"y": frame.max(dim=2).values.T}
