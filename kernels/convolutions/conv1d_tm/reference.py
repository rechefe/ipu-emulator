import torch
import torch.nn.functional as F


def reference(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    *,
    stride: int,
    pad: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """torch ``Conv1d`` on one sample, time-major: ``x [t_in, cin]`` ->
    ``y [t_out, cout]``, weight ``w [cout, cin, k]`` as torch holds it, zero
    padding ``pad`` on both ends. float64."""
    y = F.conv1d(x.T[None], w, b, stride=stride, padding=pad)[0]
    return {"y": y.T}
