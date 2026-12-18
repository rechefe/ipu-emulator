import torch


def reference(
    x: torch.Tensor, wb: torch.Tensor, y_in: torch.Tensor | None = None, **p: int
) -> dict[str, torch.Tensor]:
    """The flat correlation the kernel computes, float64: each channel of ``x
    [cin, h, w]`` zero-padded by p = (k - 1) / 2 and flattened with row pitch
    ``w + p + extra``; ``y[o, q] = b[o] (or y_in[o, q]) + SUM_{c, dh, dw}
    w[o, c, dh, dw] xp[c, q + dh pitch + dw]`` for q < nb * 128. At q = i *
    pitch + j, j < w, it is torch's Conv2d (stride 1, padding p)."""
    cin, cout, h, w, k = (int(p[n]) for n in ("cin", "cout", "h", "w", "k"))
    pad = (k - 1) // 2
    pitch = w + pad + int(p["extra"])
    n = -(-h * pitch // 128) * 128
    rows = -(-(n + k * pitch + k) // pitch)
    plane = torch.zeros(cin, max(rows, h + 2 * pad), pitch, dtype=torch.float64)
    plane[:, pad : pad + h, pad : pad + w] = x
    flat = plane.reshape(cin, -1)
    weight = wb[:, :-1].reshape(cout, cin, k, k)
    y = torch.zeros(cout, n, dtype=torch.float64) if y_in is None else y_in.clone()
    if y_in is None:
        y += wb[:, -1:]
    for dh in range(k):
        for dw in range(k):
            start = dh * pitch + dw
            y += weight[:, :, dh, dw] @ flat[:, start : start + n]
    return {"y": y}
