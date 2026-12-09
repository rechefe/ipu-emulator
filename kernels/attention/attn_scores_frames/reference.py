import torch

NEG = -1e30


def reference(q: torch.Tensor, k: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``s[t, p, s] = q[t P + p] . k[s P + p]`` where frame t sees frame s
    (s <= t causal, s < frames), else NEG (-1e30); rows of 32 pixels x 4 keys."""
    n, pix = p["frames"], p["pixels"]
    qf = q.reshape(n, pix, -1)
    kf = k.reshape(n, pix, -1)
    s = torch.full((n, pix, 4), float(torch.tensor(NEG, dtype=torch.float32)), dtype=q.dtype)
    for t in range(n):
        for j in range(n):
            if j < n and (j <= t or not p["causal"]):
                s[t, :, j] = (qf[t] * kf[j]).sum(-1)
    return {"s": s.reshape(-1, 128)}
