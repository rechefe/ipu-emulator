import torch


def reference(
    x: torch.Tensor, wb: torch.Tensor, gb: torch.Tensor, *, cin: int, eps: float, **_params: object
) -> dict[str, torch.Tensor]:
    """torch Linear -> LayerNorm over the outputs -> ReLU per point, channel-major,
    float64: ``x [cin, points]``, ``wb = [W | b]`` (``[cout, cin + 1]``), ``gb =
    [gamma; beta]`` (``[2, cout]``) -> ``y [cout, points]``.

    ``wb`` arrives as the region holds it (centred over the outputs by the pack);
    LayerNorm cannot tell, so this is the same layer as with torch's weights."""
    w, b = wb[:, :cin], wb[:, cin]
    z = (x.T @ w.T + b).T  # [cout, points]
    ln = torch.nn.functional.layer_norm(z.T, (z.shape[0],), gb[0], gb[1], eps)
    return {"y": torch.relu(ln).T}
