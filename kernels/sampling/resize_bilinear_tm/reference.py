import torch
import torch.nn.functional as F


def reference(
    x: torch.Tensor, *, h_out: int, w_out: int, align_corners: int, **_p
) -> dict[str, torch.Tensor]:
    """torch ``F.interpolate(mode="bilinear")`` on one HWC image, float64:
    ``x [h_in, w_in, c]`` -> ``y [h_out, w_out, c]`` at the given size."""
    y = F.interpolate(
        x.permute(2, 0, 1)[None],
        size=(h_out, w_out),
        mode="bilinear",
        align_corners=bool(align_corners),
    )
    return {"y": y[0].permute(1, 2, 0)}
