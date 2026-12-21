import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "maxpool2d_cm_cps_ref_pack", Path(__file__).parent / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)


def reference(x: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """torch ``MaxPool2d(3, stride=2, padding=1)`` on the image x holds
    (pack.py from_sub: [c, 2 h, 4 w]), the result [c, h, 2 w] split by
    column phase (conv2d_cm_cps's x), float64."""
    img = torch.from_numpy(_PACK.from_sub(x.numpy(), p))
    y = F.max_pool2d(img[None], 3, stride=2, padding=1)[0]
    return {"y": torch.cat([y[:, :, 0::2], y[:, :, 1::2]], dim=0)}
