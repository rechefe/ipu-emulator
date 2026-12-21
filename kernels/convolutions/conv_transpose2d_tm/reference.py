import torch
import torch.nn.functional as F


def reference(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, *, k: int, act: int, **_params: object
) -> dict[str, torch.Tensor]:
    """torch ``ConvTranspose2d(cin, cout, k, stride=k)`` (+ ReLU when ``act``) on
    one image, pixel-major: ``x [h, w, cin]`` -> ``y [k h, k w, cout]``, weight
    ``w [cin, cout, k, k]`` as torch holds it. float64."""
    y = F.conv_transpose2d(x.permute(2, 0, 1)[None], w, b, stride=k)[0]
    if act == 1:
        y = torch.relu(y)
    return {"y": y.permute(1, 2, 0)}
