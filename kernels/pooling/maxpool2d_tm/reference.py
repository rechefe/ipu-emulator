import torch
import torch.nn.functional as F


def reference(x: torch.Tensor, **_params: object) -> dict[str, torch.Tensor]:
    """torch ``MaxPool2d(3, stride=2, padding=1)`` on one pixel-major image
    ``x [h_in, w_in, channels]`` -> ``y [h_out, w_out, channels]`` (the
    padding never wins: the max is over the in-range taps), float64."""
    y = F.max_pool2d(x.permute(2, 0, 1)[None], 3, stride=2, padding=1)[0]
    return {"y": y.permute(1, 2, 0)}
