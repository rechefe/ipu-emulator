"""Case data for softmax_groups_tm: logits ~ N(0, spread), zero past features."""


def logits(plan, rng):
    p = plan.params
    return {"x": rng.normal(0.0, p["spread"], size=(p["rows"], p["features"]))}
