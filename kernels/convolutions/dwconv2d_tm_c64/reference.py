import torch
import torch.nn.functional as F

ACTS = {0: lambda y: y, 1: torch.relu, 2: F.silu}


def reference(x: torch.Tensor, wb: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """torch depthwise ``Conv2d`` (groups = channels) on one image, pixel-major:
    ``x [h_in, w_in, C]`` -> ``y [h_out, w_out, C]``; ``wb [C, kh*kw + 1]`` is
    the [C, 1, kh, kw] weight flattened with the bias last; then the
    activation. float64."""
    c = p["channels"]
    w = wb[:, :-1].reshape(c, 1, p["kh"], p["kw"])
    stride, padding = (p["sh"], p["sw"]), (p["ph"], p["pw"])
    y = F.conv2d(x.permute(2, 0, 1)[None], w, wb[:, -1], stride=stride, padding=padding, groups=c)
    return {"y": ACTS[p["act"]](y[0].permute(1, 2, 0))}
