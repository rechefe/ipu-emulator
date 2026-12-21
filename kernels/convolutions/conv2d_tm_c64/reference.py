import torch
import torch.nn.functional as F

ACTS = {0: lambda y: y, 1: torch.relu, 2: F.silu}


def reference(
    x: torch.Tensor, wb: torch.Tensor, r: torch.Tensor | None = None, **p: int
) -> dict[str, torch.Tensor]:
    """torch ``Conv2d`` on one image, pixel-major (channels last): ``x [h_in,
    w_in, cin]`` -> ``y [h_out, w_out, cout]``; ``wb [cout, cin*kh*kw + 1]`` is
    torch's weight flattened with the bias as the last column; zero padding
    (ph, pw); then ``+ r`` (residual) and the activation. float64."""
    w = wb[:, :-1].reshape(wb.shape[0], p["cin"], p["kh"], p["kw"])
    y = F.conv2d(
        x.permute(2, 0, 1)[None],
        w,
        wb[:, -1],
        stride=(p["sh"], p["sw"]),
        padding=(p["ph"], p["pw"]),
    )[0]
    y = y.permute(1, 2, 0)
    if r is not None:
        y = y + r
    return {"y": ACTS[p["act"]](y)}
