"""Case data for softmax_groups_tm: logits ~ N(0, spread), [rows, features]
(xt when tile_packed: pack.py lays them out in tiles of whole groups)."""

from __future__ import annotations


def logits(plan, rng):
    p = plan.params
    x = rng.normal(0.0, p["spread"], size=(p["rows"], p["features"]))
    return {"xt" if p["tile_packed"] else "x": x}
