import torch
import torch.nn.functional as F


def reference(x: torch.Tensor, wb: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """torch's Conv2d (3x3, stride 1, padding 1), then ReLU (act 1), float64, on
    the image the column-phase planes x hold; y split the same way."""
    cin, cout = int(p["cin"]), int(p["cout"])
    img = torch.stack([x[:cin], x[cin:]], dim=-1).flatten(-2)  # [cin, h, 2 w]: column 2 m + p
    y = F.conv2d(img[None], wb[:, :-1].reshape(cout, cin, 3, 3), wb[:, -1], padding=1)[0]
    y = F.relu(y) if int(p["act"]) == 1 else y
    return {"y": torch.cat([y[:, :, 0::2], y[:, :, 1::2]], dim=0)}
