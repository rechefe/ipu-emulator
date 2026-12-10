"""The mapped models by id. To add a model: write ``models/<id>.py`` and list it here."""

from __future__ import annotations

from types import ModuleType

from pai_mapping.core import Model
from pai_mapping.models import (
    bevformer_tiny,
    cosmos_cv8x8x8,
    depth_anything_v2,
    dreamerv3,
    pointpillars,
    rtdetr_r18,
    sam2,
    yolov8n,
)

MODULES: tuple[ModuleType, ...] = (
    bevformer_tiny,
    cosmos_cv8x8x8,
    depth_anything_v2,
    dreamerv3,
    pointpillars,
    rtdetr_r18,
    sam2,
    yolov8n,
)
MODELS: dict[str, ModuleType] = {module.ID: module for module in MODULES}


def variants(model_id: str) -> list[str]:
    """The named variants of a model (the default ``build`` is not listed)."""
    return list(getattr(MODELS[model_id], "VARIANTS", {}))


def build(model_id: str, variant: str | None = None) -> Model:
    """The model's ``Model``: its default ``build()`` or the named variant's function."""
    module = MODELS[model_id]
    if variant is None:
        return module.build()
    if variant not in variants(model_id):
        raise KeyError(f"{model_id} has no variant {variant!r}; known: {variants(model_id)}")
    return getattr(module, variant)()
