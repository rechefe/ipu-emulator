"""Collected into a kernel target's pytest run by test_kernel_target_no_torch.py:
the target's own interpreter cannot import PyTorch."""

from __future__ import annotations

import importlib.util


def test_torch_is_not_importable():
    assert importlib.util.find_spec("torch") is None
