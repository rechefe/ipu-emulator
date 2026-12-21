"""DP3's PointNetEncoderXYZ on one Chain at 100 points a frame (a part tile a
frame): pointnet_layer x 3, maxpool_points, gemv_act (pointnet_chain.py),
against torch in float64. About 30 s in the emulator; the full 2 x 512
chain (about 351k cycles, over 2 minutes) is test_full_pointnet_chain.py, the
heavy tier."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "linear_pointnet_chain", Path(__file__).with_name("pointnet_chain.py")
)
CHAIN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHAIN)


def test_the_encoder_matches_torch():
    CHAIN.check_the_encoder(100)
