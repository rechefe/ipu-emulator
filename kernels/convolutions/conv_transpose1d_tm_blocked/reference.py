import torch
import torch.nn.functional as F


def reference(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, **_params: object
) -> dict[str, torch.Tensor]:
    """torch ``ConvTranspose1d(cin, cout, 4, stride=2, padding=1)`` (DP3's
    Upsample1d) on one sample, time-major: ``x [t_in, cin]`` -> ``y [2 t_in,
    cout]``, weight ``w [cin, cout, 4]`` as torch holds it. float64."""
    y = F.conv_transpose1d(x.T[None], w, b, stride=2, padding=1)[0]
    return {"y": y.T}
