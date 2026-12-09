import torch


def reference(
    x: torch.Tensor, st: torch.Tensor, wb: torch.Tensor, *, max_points: int, **_params: object
) -> dict[str, torch.Tensor]:
    """PointPillars' PFN (PillarVFE + PFNLayer), float64: per pillar the 9 features
    of its n points (x y z r, minus the point mean, minus the pillar centre),
    zero for the points n .. max_points - 1, then relu(Linear) and the max over
    the max_points points. ``x [4 pillars, 128]`` (u, v, z, r rows, the first
    n lanes real), ``st [pillars, 16]`` (cx in 0, cy in 2, n in 12), ``wb =
    [W | b]`` -> ``y [pillars, cout]``."""
    pillars = st.shape[0]
    pts = x.reshape(pillars, 4, -1)
    cx, cy, n = st[:, 0:1], st[:, 2:3], st[:, 12].round().long()
    lane = torch.arange(max_points)
    real = (lane[None, :] < n[:, None]).to(x.dtype)  # [pillars, max_points]
    u, v, z, r = (pts[:, k, :max_points] for k in range(4))
    xa, ya = u + cx, v + cy
    cnt = n.to(x.dtype)[:, None]
    mx, my, mz = ((t * real).sum(1, keepdim=True) / cnt for t in (xa, ya, z))
    f = torch.stack([xa, ya, z, r, xa - mx, ya - my, z - mz, u, v], dim=2) * real[:, :, None]
    h = torch.relu(f @ wb[:, :9].T + wb[:, 9])  # [pillars, max_points, cout]
    return {"y": h.max(dim=1).values}
