"""deform_attn_tm's constant rows (scratch ``cst``) and its cycle count.

Rows of ``cst`` (128 FP32 lanes each):
  0       ones.
  1 + 2l  A_x(l): lane i holds i + 0.5 for i < w_l, BIG past it (tent 0).
  2 + 2l  A_y(l): the same over h_l.
  7..10   Kx, Ky, Dx, Dy over offset elements 0..127; 11..14 over 128..255.
          Element j = 2 e + axis of point e = (h 3 + l) 4 + p: Kx = w_l / 8
          (x elements; 0.5 / points), Ky = h_l / 8 (y), Dx = w_l, Dy = h_l.
  15      -1 in lane 127 (element 255 of the coordinate rows: the MAX's -1).
"""

import math

import numpy as np

LANES = 128
BIG = 1048576.0
POINTS = 4
LEVELS = 3


def levels(p):
    return [(p["h0"], p["w0"]), (p["h1"], p["w1"]), (p["h2"], p["w2"])]


def constants(plan):
    """The ``cst`` region's bytes."""
    lv = levels(plan.params)
    rows = np.zeros((16, LANES), dtype="<f4")
    rows[0] = 1.0
    lane = np.arange(LANES, dtype=np.float64)
    for lvl, (h, w) in enumerate(lv):
        rows[1 + 2 * lvl] = np.where(lane < w, lane + 0.5, BIG)
        rows[2 + 2 * lvl] = np.where(lane < h, lane + 0.5, BIG)
    j = np.arange(2 * LANES)
    e, axis = j // 2, j % 2
    lvl = (e // POINTS) % LEVELS
    valid = e < plan.params["heads"] * LEVELS * POINTS
    wl = np.array([w for _, w in lv], dtype=np.float64)[lvl]
    hl = np.array([h for h, _ in lv], dtype=np.float64)[lvl]
    kx = np.where(valid & (axis == 0), wl / 8, 0.0)
    ky = np.where(valid & (axis == 1), hl / 8, 0.0)
    dx = np.where(valid & (axis == 0), wl, 0.0)
    dy = np.where(valid & (axis == 1), hl, 0.0)
    for half in range(2):
        s = slice(half * LANES, (half + 1) * LANES)
        rows[7 + 4 * half : 11 + 4 * half] = np.stack([kx[s], ky[s], dx[s], dy[s]])
    rows[15, 127] = -1.0
    return rows.tobytes()


def tile_words(h, w):
    """The tile phase of one (head, level): setup, a word a row, a word a tile."""
    t = math.ceil(h * w / 128)
    n = math.ceil(128 * t / w)  # rows read, the zero pad rows included
    return 4 + n + t + (1 if (n - 1) % 2 else 0)


def cycles(p):
    """Words the program executes (one a cycle)."""
    lv = levels(p)
    tt = sum(math.ceil(h * w / 128) for h, w in lv)
    level = sum(58 + 6 + 4 * h + tile_words(h, w) for h, w in lv)
    quad = 2 + 4 * (level + 2) + 4 + 4 * (33 * tt + 2) + 2
    return 4 + p["queries"] * (17 + 2 * quad + 2) + 1
