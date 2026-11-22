import torch
import torch.nn.functional as F


def reference(  # noqa: PLR0913 -- one keyword per kernel.toml input and parameter
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    groups: int,
    eps: float,
    film: bool,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """DP3's Conv1dBlock epilogue on one sample, ``x`` time-major as ``[T,
    channels]``: ``mish(GroupNorm(groups)(x))``, then FiLM ``scale * h + bias``
    (not ``1 + scale``) when ``film`` (scale and bias are passed either way and
    ignored without it). torch's own group_norm and mish on ``x.T``, float64."""
    z = F.group_norm(x.T[None], groups, gamma, beta, eps)[0].T
    m = F.mish(z)
    if film:
        m = scale[None, :] * m + bias[None, :]
    return {"y": m}
