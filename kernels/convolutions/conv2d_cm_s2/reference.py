import torch
import torch.nn.functional as F


def reference(x: torch.Tensor, wb: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """torch's Conv2d (3x3, stride 2, padding 1), then silu (act 1), float64."""
    cin, cout = int(p["cin"]), int(p["cout"])
    y = F.conv2d(x[None], wb[:, :-1].reshape(cout, cin, 3, 3), wb[:, -1], stride=2, padding=1)[0]
    return {"y": F.silu(y) if int(p["act"]) == 1 else y}
