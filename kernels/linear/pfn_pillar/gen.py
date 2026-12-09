"""pfn_pillar's case data, loaded by path (``generator = "gen.py:fn"``).

What the host's voxelization hands the kernel: per pillar its points (KITTI
range: centres x 0 .. 69.12, y -39.68 .. 39.68 m, 0.16 m pillars; z -3 .. 1,
reflectance 0 .. 1) as u = x - cx, v = y - cy, z, r rows, lanes past the
pillar's n holding copies of its points (the max cannot tell), and the
stats row: s = (cx, cx - mx, cy, cy - my, mz), 1, -s, -BIG (1 - pad), n.
The weights are torch's default Linear initialisation over 9 inputs.
"""

import numpy as np

LANES = 128
BIG = 1e30


def stats(pts, n, centre, max_points):
    """The st row of one pillar (float64): ``pts`` its u, v, z rows, ``centre`` (cx, cy)."""
    u, v, z = pts
    cx, cy = centre
    mx, my, mz = u[:n].mean() + cx, v[:n].mean() + cy, z[:n].mean()
    s = np.array([cx, cx - mx, cy, cy - my, mz])
    row = np.zeros(16)
    row[0:5], row[5], row[6:11] = s, 1.0, -s
    row[11] = -BIG if n >= max_points else 0.0
    row[12] = n
    return row


def make(plan, rng, *, full=False, b_shift=0.0):
    pillars, cout, mp = (plan.params[k] for k in ("pillars", "cout", "max_points"))
    x = np.zeros((pillars, 4, LANES))
    st = np.zeros((pillars, 16))
    for p in range(pillars):
        n = mp if full or p % 3 == 0 else int(rng.integers(1, mp + 1))
        cx = (int(rng.integers(0, 432)) + 0.5) * 0.16
        cy = (int(rng.integers(0, 496)) + 0.5) * 0.16 - 39.68
        pts = np.stack(
            [
                rng.uniform(-0.08, 0.08, n),
                rng.uniform(-0.08, 0.08, n),
                rng.uniform(-3.0, 1.0, n),
                rng.uniform(0.0, 1.0, n),
            ]
        ).astype(np.float32)
        x[p] = pts[:, np.arange(LANES) % n]
        st[p] = stats(pts[:3].astype(np.float64), n, (cx, cy), mp)
    bound = 1.0 / 3.0
    w = rng.uniform(-bound, bound, (cout, 9))
    b = rng.uniform(-bound, bound, (cout, 1)) + b_shift
    return {
        "x": x.reshape(4 * pillars, LANES).astype(np.float32),
        "st": st.astype(np.float32),
        "wb": np.concatenate([w, b], axis=1).astype(np.float32),
    }


def pillars(plan, rng):
    """Every third pillar full, the rest 1 .. max_points points."""
    return make(plan, rng)


def full(plan, rng):
    """Every pillar full: no zero point enters any max."""
    return make(plan, rng, full=True)


def floor(plan, rng):
    """b raised by 3: a padded pillar's zero points (relu(b)) win its max, a full one's cannot."""
    return make(plan, rng, b_shift=3.0)
