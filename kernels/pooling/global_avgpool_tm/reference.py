import torch


def reference(x: torch.Tensor, **_params: object) -> dict[str, torch.Tensor]:
    """Global average pool of a pixel-major ``[pixels, channels]`` map:
    ``x.mean(0)`` as one row (torch's ``adaptive_avg_pool2d(., 1)``), float64."""
    return {"y": x.mean(dim=0, keepdim=True)}
