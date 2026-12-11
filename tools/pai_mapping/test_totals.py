"""Pins every mapped model's cycles exactly, and checks they round to the docs figure.

The totals are kernel formulas at the model's shapes (not emulator runs). A change that moves
one is a model change: update the pin and the docs row together. ``PORTED_M`` is the figure the
mapping gives; ``DOCS_M`` the figure the docs carried, with ``DOCS_NOTE`` saying why they differ.
"""

from __future__ import annotations

import pytest
from pai_mapping.registry import MODELS, build, variants

PINNED = {
    ("act", None): 584_992_775,
    ("act", "dec7"): 644_925_341,
    ("baku", None): 9_881_029,
    ("baku", "metaworld84"): 5_244_653,
    ("bevformer_tiny", None): 1_834_589_664,
    ("cosmos_cv8x8x8", None): 2_255_182_620,
    ("depth_anything_v2", None): 478_160_070,
    ("depth_anything_v2", "px266"): 98_230_470,
    ("diffuser_actor_3d", None): 110_293_242,
    ("diffusion_policy", None): 716_602_240,
    ("diffusion_policy", "ddim10"): 77_799_070,
    ("diffusion_policy", "pusht"): 710_494_896,
    ("diffusion_policy", "pusht_ddim10"): 74_835_966,
    ("dino_wm", None): 5_929_677_799_840,
    ("dino_wm", "noskip"): 6_527_217_769_840,
    ("dino_wm", "encode"): 51_154_880,
    ("dp3", None): 71_342_367,
    ("dreamerv3", None): 5_572_435,
    ("dreamerv3", "acting_strided"): 1_744_386,
    ("dreamerv3", "acting_2023"): 1_510_762,
    ("dreamerv3", "imagination"): 10_165_286_040,
    ("dreamerv3", "decoder"): 14_871_879,
    ("dreamerv3", "decoder_convt"): 2_794_803,
    ("gato", None): 33_616_534,
    ("gato", "a12"): 37_520_879,
    ("gato", "prefill"): 570_223_962,
    ("gato", "prefill4"): 528_950_850,
    ("gr00t", None): 2_241_034_595,
    ("hpt", None): 42_897_251,
    ("locomotion", None): 20_384,
    ("locomotion", "mlp_rough"): 2_322,
    ("locomotion", "mlp_flat"): 1_570,
    ("locomotion", "gru"): 2_801,
    ("mamba_policy", None): 5_158_885,
    ("mdt", None): 41_947_718,
    ("nomad", None): 8_618_475,
    ("octo", None): 518_075_732,
    ("octo", "naive"): 556_886_052,
    ("octo", "cached_kv"): 272_519_768,
    ("openvla", None): 16_612_957_686,
    ("openvla", "oft_1img"): 19_144_996_703,
    ("openvla", "oft_2img"): 34_345_158_561,
    ("peract", None): 4_550_635_588,
    ("pi0", None): 17_316_138_672,
    ("pi0", "pi05"): 19_846_586_518,
    ("pointpillars", None): 288_790_355,
    ("rdt1b", None): 15_592_499_825,
    ("rt1", None): 137_229_370,
    ("rt1", "cached"): 29_702_740,
    ("rtdetr_r18", None): 363_359_671,
    ("rvt2", None): 507_397_319,
    ("rvt2", "with_gaps"): 507_640_127,
    ("sam2", None): 2_959_092_712,
    ("sam2", "hiera_s"): 3_232_374_616,
    ("sam2", "mem3"): 2_259_467_448,
    ("sam2", "mem1"): 1_909_643_716,
    ("smolvla", None): 3_299_151_598,
    ("tdmpc2", None): 192_686_433,
    ("tdmpc2", "size19"): 632_413_525,
    ("tdmpc2", "size48"): 1_505_852_007,
    ("tdmpc2", "pixel5"): 193_090_001,
    ("tdmpc2", "decode5"): 192_856_983,
    ("vjepa2_ac", None): 5_347_484_171_284,
    ("vjepa2_ac", "ctx2"): 11_095_186_105_984,
    ("vqbet", None): 4_434_640,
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
