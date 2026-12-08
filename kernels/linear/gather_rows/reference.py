import torch


def reference(**p: object) -> dict[str, torch.Tensor]:
    """Gather ``y [count, D] = table[idx]``, or the scatter ``out [vocab, D]``
    (zero, the fresh region) with ``out[idx[i]] = x[i]`` in order (the last
    duplicate wins) or, with ``accumulate``, ``+= x[i]`` in order, each sum
    rounded to FP32 as the kernel's ACC does. float64."""
    count = int(p["count"])  # type: ignore[call-overload]
    idx = [int(p[f"i{k}"]) for k in range(count)]  # type: ignore[call-overload]
    if not p["scatter"]:
        table = p["table"]
        assert isinstance(table, torch.Tensor)
        return {"y": table[idx]}
    x = p["x"]
    assert isinstance(x, torch.Tensor)
    out = torch.zeros((int(p["vocab"]), x.shape[1]), dtype=torch.float32)  # type: ignore[call-overload]
    for i, v in enumerate(idx):
        if p["accumulate"]:
            out[v] = out[v] + x[i].to(torch.float32)
        else:
            out[v] = x[i].to(torch.float32)
    return {"out": out.to(torch.float64)}
