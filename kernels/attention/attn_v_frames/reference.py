import torch


def reference(y: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[t P + p] = SUM_s y[t, p, s] v[s P + p]`` over the frames query
    frame t sees (s <= t causal, every frame otherwise)."""
    n, pix = p["frames"], p["pixels"]
    yf = y.reshape(n, pix, 4)
    vf = v.reshape(n, pix, -1)
    o = torch.zeros_like(vf)
    for t in range(n):
        for s in range(t + 1 if p["causal"] else n):
            o[t] += yf[t, :, s : s + 1] * vf[s]
    return {"o": o.reshape(n * pix, -1)}
