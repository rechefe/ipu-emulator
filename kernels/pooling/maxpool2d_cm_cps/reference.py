import numpy as np
import torch
import torch.nn.functional as F

# x's layout (pack.py): LANES lanes a row, SUB sub-images of the image. The
# reference unpacks x itself, with numpy alone: the golden action loads this
# file and the shared references only (kernels/test_golden_actions.py), not
# pack.py's ipu_kernels.pack imports.
LANES = 128
SUB = 8


def _from_sub(x: np.ndarray, p: dict[str, int]) -> np.ndarray:
    """pack.py's from_sub: the image [c, 2 h, 4 w] from x [c, 8 nbx, 128]."""
    h, w = int(p["h"]), int(p["w"])
    n = -(-(h + 1) * (w + 1) // LANES)  # pack.nbx
    c = x.shape[0]
    sub = x.reshape(c, n, SUB, LANES).transpose(0, 2, 1, 3).reshape(c, SUB, -1)
    out = np.zeros((c, 2 * h, 4 * w), dtype=x.dtype)
    # cm_plane.pixel_index at pad 1: pixel (i, j) at element (i + 1)(w + 1) + 1 + j.
    e = (np.arange(h)[:, None] + 1) * (w + 1) + 1 + np.arange(w)[None, :]
    for k in range(SUB):
        out[:, 1 - k // 4 :: 2, k % 4 :: 4] = sub[:, k][:, e]
    return out


def reference(x: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """torch ``MaxPool2d(3, stride=2, padding=1)`` on the image x holds
    (pack.py from_sub: [c, 2 h, 4 w]), the result [c, h, 2 w] split by
    column phase (conv2d_cm_cps's x), float64."""
    img = torch.from_numpy(_from_sub(x.numpy(), p))
    y = F.max_pool2d(img[None], 3, stride=2, padding=1)[0]
    return {"y": torch.cat([y[:, :, 0::2], y[:, :, 1::2]], dim=0)}
