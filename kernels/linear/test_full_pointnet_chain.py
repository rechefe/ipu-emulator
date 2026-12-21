"""DP3's PointNetEncoderXYZ on one Chain at its real 512 points a frame (4
full tiles a frame): pointnet_layer x 3, maxpool_points, gemv_act
(pointnet_chain.py), against torch in float64. About 351k cycles, over 2
minutes in the emulator: the heavy tier (:tests_nightly); the default tier
runs the 100-point chain (test_pointnet_chain.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "linear_pointnet_chain_full", Path(__file__).with_name("pointnet_chain.py")
)
CHAIN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHAIN)


def test_the_encoder_matches_torch_at_512_points():
    CHAIN.check_the_encoder(512)
