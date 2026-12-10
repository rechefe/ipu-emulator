"""Pins every mapped model's cycles exactly, and checks they round to the docs figure.

The totals are kernel formulas at the model's shapes (not emulator runs). A change that moves
one is a model change: update the pin and the docs row together. ``PORTED_M`` is the figure the
mapping gives; ``DOCS_M`` the figure the docs carried, with ``DOCS_NOTE`` saying why they differ.
"""

from __future__ import annotations

import pytest
from pai_mapping.registry import MODELS, build, variants

PINNED = {
    ("bevformer_tiny", None): 1_834_589_664,
    ("cosmos_cv8x8x8", None): 2_255_182_620,
    ("depth_anything_v2", None): 478_160_070,
    ("depth_anything_v2", "px266"): 98_230_470,
    ("dreamerv3", None): 5_572_435,
    ("dreamerv3", "acting_strided"): 1_744_386,
    ("dreamerv3", "acting_2023"): 1_510_762,
    ("dreamerv3", "imagination"): 10_165_286_040,
    ("dreamerv3", "decoder"): 14_871_879,
    ("dreamerv3", "decoder_convt"): 2_794_803,
    ("pointpillars", None): 288_790_355,
    ("rtdetr_r18", None): 363_359_671,
    ("sam2", None): 2_959_092_712,
    ("sam2", "hiera_s"): 3_232_374_616,
    ("sam2", "mem3"): 2_259_467_448,
    ("sam2", "mem1"): 1_909_643_716,
    ("yolov8n", None): 38_552_021,
}


def test_every_model_and_variant_is_pinned():
    wanted = {(i, None) for i in MODELS} | {(i, v) for i in MODELS for v in variants(i)}
    assert wanted == set(PINNED)


@pytest.mark.parametrize(("model_id", "variant"), sorted(PINNED, key=str))
def test_total_cycles_are_pinned(model_id, variant):
    assert build(model_id, variant).cycles() == PINNED[model_id, variant]


@pytest.mark.parametrize("model_id", sorted(MODELS))
def test_default_total_rounds_to_the_ported_figure(model_id):
    module = MODELS[model_id]
    text = str(module.PORTED_M)
    digits = len(text.split(".")[1]) if "." in text else 0
    assert round(PINNED[model_id, None] / 1e6, digits) == module.PORTED_M


@pytest.mark.parametrize("model_id", sorted(MODELS))
def test_a_figure_that_moved_from_the_docs_says_why(model_id):
    module = MODELS[model_id]
    assert module.DOCS_M == module.PORTED_M or module.DOCS_NOTE
