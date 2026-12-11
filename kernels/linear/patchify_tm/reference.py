import torch


def reference(img: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """ViT patch rows of an HWC image ``img [H, W * C]``: ``patches [gh gw,
    P P C]``, token t = py gw + px, feature (ky, kx, c). float64."""
    pa, ch = p["patch"], p["channels"]
    gh, gw = p["height"] // pa, p["width"] // pa
    x = img.reshape(p["height"], p["width"], ch)[: gh * pa, : gw * pa]
    x = x.reshape(gh, pa, gw, pa, ch).permute(0, 2, 1, 3, 4)
    return {"patches": x.reshape(gh * gw, pa * pa * ch)}
