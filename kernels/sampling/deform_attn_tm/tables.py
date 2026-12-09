"""deform_attn_tm's constant rows (scratch ``cst``) and its cycle count.

Rows of ``cst`` (128 FP32 lanes each):
  0       ones.
  1 + 2l  A_x(l): lane i holds i + 0.5 for i < w_l, BIG past it (tent 0).
  2 + 2l  A_y(l): the same over h_l.
  7..10   Kx, Ky, Dx, Dy over offset elements 0..127; 11..14 over 128..255.
          Element j = 2 e + axis of point e = (h L + l) P + p: Kx = w_l / 2P
          (x elements; 0.5 / points), Ky = h_l / 2P (y), Dx = w_l, Dy = h_l
          (boxes, ref_groups 0).
  15      -1 in lane 127 (element 255 of the coordinate rows: the MAX's -1).
  16..    points (ref_groups g >= 1), a block a half of the offset elements:
          K (1 on the valid elements), then for each ref r = l g + p % g the
          rows Dx_r (w_l on r's x elements) and Dy_r (h_l on its y elements).
"""

import math

import numpy as np

LANES = 128
BIG = 1048576.0


def levels(p):
    lv = [(p["h0"], p["w0"]), (p["h1"], p["w1"]), (p["h2"], p["w2"])]
    return lv[: p.get("levels", 3)]


def _shape(p):
    return p.get("levels", 3), p.get("points", 4), p.get("ref_groups", 0)


def constants(plan):
    """The ``cst`` region's bytes."""
    p = plan.params
    nl, npt, g = _shape(p)
    lv = levels(p)
    nr = nl * g
    rows = np.zeros((16 + (2 + 4 * nr if g else 0), LANES), dtype="<f4")
    rows[0] = 1.0
    lane = np.arange(LANES, dtype=np.float64)
    for lvl, (h, w) in enumerate(lv):
        rows[1 + 2 * lvl] = np.where(lane < w, lane + 0.5, BIG)
        rows[2 + 2 * lvl] = np.where(lane < h, lane + 0.5, BIG)
    j = np.arange(2 * LANES)
    e, axis = j // 2, j % 2
    lvl = (e // npt) % nl
    valid = e < p["heads"] * nl * npt
    wl = np.array([w for _, w in lv], dtype=np.float64)[lvl]
    hl = np.array([h for h, _ in lv], dtype=np.float64)[lvl]
    if g == 0:
        kx = np.where(valid & (axis == 0), wl / (2 * npt), 0.0)
        ky = np.where(valid & (axis == 1), hl / (2 * npt), 0.0)
        dx = np.where(valid & (axis == 0), wl, 0.0)
        dy = np.where(valid & (axis == 1), hl, 0.0)
        for half in range(2):
            s = slice(half * LANES, (half + 1) * LANES)
            rows[7 + 4 * half : 11 + 4 * half] = np.stack([kx[s], ky[s], dx[s], dy[s]])
    else:
        r = lvl * g + (e % npt) % g
        for half in range(2):
            s = slice(half * LANES, (half + 1) * LANES)
            base = 16 + half * (1 + 2 * nr)
            rows[base] = np.where(valid, 1.0, 0.0)[s]
            for k in range(nr):
                rows[base + 1 + 2 * k] = np.where(valid & (axis == 0) & (r == k), wl, 0.0)[s]
                rows[base + 2 + 2 * k] = np.where(valid & (axis == 1) & (r == k), hl, 0.0)[s]
    rows[15, 127] = -1.0
    return rows.tobytes()


def tile_words(h, w):
    """The tile phase of one (head, level): setup, a word a row, a word a tile."""
    t = math.ceil(h * w / 128)
    n = math.ceil(128 * t / w)  # rows read, the zero pad rows included
    return 4 + n + t + (1 if (n - 1) % 2 else 0)


def row_words(h, npt):
    """The C rows of one (head, level): points 0..3 (a word a point a row,
    padded to even), then points 4.. added in place (one more term a row)."""
    m0, m1 = min(npt, 4), npt - min(npt, 4)
    n0 = m0 + m0 % 2
    words = max(m0, 3) + (2 if m0 > 1 else 1) + n0 * h
    if m1:
        n1 = m1 + 1 + (m1 + 1) % 2
        words += m1 + 2 + n1 * h
    return words


def level_words(h, w, npt):
    """One (head, level): tents (12 words a point), C rows, tiles."""
    return 10 + 12 * npt + row_words(h, npt) + tile_words(h, w)


def coord_words(p):
    """A query's pixel-coordinate rows P."""
    nl, npt, g = _shape(p)
    if g == 0:
        return 17
    halves = 1 if 16 * nl * npt <= 128 else 2
    nr = nl * g
    return 3 + (2 + 2 * nr) + (3 + 2 * nr if halves == 2 else 0)


def cycles(p):
    """Words the program executes (one a cycle)."""
    nl, npt, g = _shape(p)
    lv = levels(p)
    tt = sum(math.ceil(h * w / 128) for h, w in lv)
    level = sum(level_words(h, w, npt) for h, w in lv) + 2
    quad = 2 + 4 * level + 4 + 4 * (33 * tt + 2) + 2
    once = 4 if g and 16 * nl * npt <= 128 else 0
    return 4 + once + p["queries"] * (coord_words(p) + 2 * quad + 2) + 1
