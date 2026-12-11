import torch
import torch.nn.functional as F


def reference(x: torch.Tensor, k: int = 3, **_params: object) -> dict[str, torch.Tensor]:
    """torch ``MaxPool2d(3, stride=2, padding=1)`` (k = 3) or ``MaxPool2d(2, stride=2)``
    (k = 2) on one pixel-major image ``x [h_in, w_in, channels]`` ->
    ``y [h_out, w_out, channels]``, float64."""
    t = x.permute(2, 0, 1)[None]
    y = F.max_pool2d(t, 3, stride=2, padding=1) if int(k) == 3 else F.max_pool2d(t, 2, stride=2)
    return {"y": y[0].permute(1, 2, 0)}
