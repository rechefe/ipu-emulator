"""Case data for softmax_groups_tm: logits ~ N(0, spread), zero past features
(and, G not dividing 128, zero in each tile's lanes past n G)."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _reference():
    spec = importlib.util.spec_from_file_location(
        "softmax_groups_tm_reference", Path(__file__).with_name("reference.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def logits(plan, rng):
    p = plan.params
    x = rng.normal(0.0, p["spread"], size=(p["rows"], p["features"]))
    return {"x": _reference().pack(x, p["group"])}
