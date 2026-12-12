import torch


def reference(
    a: torch.Tensor, w: torch.Tensor, *, m: int, k: int, stride: int, tiles: int
) -> dict[str, torch.Tensor]:
    """y[i * tiles + t] = a[i, :k] @ w[t * stride : t * stride + k] (float64,
    exact on the integer data of ../gen.py); the harness quantizes each row as
    the store does."""
    a64, w64 = a.double()[:, :k], w.double()
    windows = torch.stack([w64[t * stride : t * stride + k] for t in range(tiles)])
    return {"y": torch.einsum("ik,tkn->itn", a64, windows).reshape(m * tiles, -1)}
