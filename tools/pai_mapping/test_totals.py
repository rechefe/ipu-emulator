"""Pins every mapped model's cycles exactly: a regression pin of the tool's own output.

The totals are kernel formulas at the model's shapes (not emulator runs), and this file pins what
the tool computes today, so it catches a change but cannot tell a wrong mapping from a right one:
correctness is each layer's kernel formula (``core.py``, the kernels' own tests) and
``test_docs_totals.py``, which holds every figure the docs show to these totals. A change that
moves a pin is a model change: update the pin and the docs together.
"""

from __future__ import annotations

from functools import cache

import pytest
from pai_mapping.core import LANES, Att, Model, attention_parts, rope_tm_cycles
from pai_mapping.registry import MODELS, build, variants

PINNED = {
    ("act", None): 584_992_775,
    ("act", "dec7"): 644_925_341,
    ("baku", None): 9_881_029,
    ("baku", "metaworld84"): 5_244_653,
    ("bevformer_tiny", None): 1_834_589_124,
    ("cosmos_cv8x8x8", None): 1_470_250_966,
    ("depth_anything_v2", None): 478_160_070,
    ("depth_anything_v2", "px266"): 98_230_470,
    ("diffuser_actor_3d", None): 2_183_848_182,
    ("diffusion_policy", None): 716_602_240,
    ("diffusion_policy", "ddim10"): 77_799_070,
    ("diffusion_policy", "pusht"): 710_494_896,
    ("diffusion_policy", "pusht_ddim10"): 74_835_966,
    ("dino_wm", None): 5_929_677_799_840,
    ("dino_wm", "noskip"): 6_527_217_769_840,
    ("dino_wm", "encode"): 51_154_880,
    ("dp3", None): 71_328_687,
    ("dreamerv3", None): 5_572_435,
    ("dreamerv3", "acting_strided"): 1_744_386,
    ("dreamerv3", "acting_2023"): 1_720_570,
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
    ("mamba_policy", None): 5_146_025,
    ("mdt", None): 41_575_478,
    ("nomad", None): 8_618_475,
    ("octo", None): 518_075_732,
    ("octo", "naive"): 556_886_052,
    ("octo", "cached_kv"): 272_519_768,
    ("openvla", None): 16_613_253_366,
    ("openvla", "oft_1img"): 19_145_342_783,
    ("openvla", "oft_2img"): 34_345_766_785,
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
    ("sam2", None): 2_959_092_003,
    ("sam2", "hiera_s"): 3_232_373_603,
    ("sam2", "mem3"): 2_259_466_739,
    ("sam2", "mem1"): 1_909_643_007,
    ("smolvla", None): 3_311_046_784,
    ("tdmpc2", None): 192_686_433,
    ("tdmpc2", "size19"): 632_413_525,
    ("tdmpc2", "size48"): 1_505_852_007,
    ("tdmpc2", "pixel5"): 193_090_001,
    ("tdmpc2", "decode5"): 192_856_983,
    ("vjepa2_ac", None): 5_348_286_853_764,
    ("vjepa2_ac", "ctx2"): 11_096_791_271_664,
    ("vqbet", None): 5_634_554,
    ("yolov8n", None): 38_552_021,
}


@cache
def _model(model_id: str, variant: str | None) -> Model:
    return build(model_id, variant)


def test_every_model_and_variant_is_pinned():
    wanted = {(i, None) for i in MODELS} | {(i, v) for i in MODELS for v in variants(i)}
    assert wanted == set(PINNED)


@pytest.mark.parametrize(("model_id", "variant"), sorted(PINNED, key=str))
def test_no_row_exceeds_the_speed_of_light(model_id, variant):
    """A row's MACs over 128 lanes a cycle: a padded shape or a padding tap counted as a MAC fails."""
    over = [r.name for r in _model(model_id, variant).rows if r.macs > LANES * r.cycles]
    assert over == []


def test_a_head_dim_no_kernel_takes_is_refused():
    with pytest.raises(ValueError, match="head_dim"):
        attention_parts(Att(8, 192, 4, 820))
    with pytest.raises(ValueError, match="head_dim"):
        rope_tm_cycles(4, 192, 24)


@pytest.mark.parametrize(("model_id", "variant"), sorted(PINNED, key=str))
def test_total_cycles_are_pinned(model_id, variant):
    assert _model(model_id, variant).cycles() == PINNED[model_id, variant]
