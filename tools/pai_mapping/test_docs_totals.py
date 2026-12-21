"""Every model total the physical-AI docs show equals the mapping's computed total.

The docs print totals in three places: the overview table of ``index.md``, the bullet that opens
each model on the ``models/*.md`` pages, and the exact cycle counts quoted in the two guides.
Each is checked against ``build(model, variant).cycles()`` rounded as displayed (the decimals the
page prints, in M, G or T), and the overview table's "% of SOL" against ``utilization()``. A model change that moves a total fails here until the docs follow.
"""

from __future__ import annotations

import re
from functools import cache

import pytest
from pai_mapping.core import REPO, Model
from pai_mapping.registry import MODELS, build, variants

DOCS = REPO / "docs/content/kernels/physical-ai"
UNITS = {"M": 1e6, "G": 1e9, "T": 1e12}
FIGURE = re.compile(r"(\d[\d,]*(?:\.\d+)?) ?([MGT])\b")
# "(was 619.1 M)" and "was 41.1 M; prefill 570 M, was 697 M": earlier figures, not totals.
WAS = re.compile(r"\bwas [\d,.]+ ?[MGT]\b")

#: (page, start of the line / table row, [(index of the figure in the cell, model, variant)]).
SHOWN = [
    ("index.md", "| SmolVLA (action chunk", [(0, "smolvla", None)]),
    ("index.md", "| pi0 |", [(0, "pi0", None)]),
    ("index.md", "| pi0.5 |", [(0, "pi0", "pi05")]),
    (
        "index.md",
        "| OpenVLA-7B",
        [(0, "openvla", None), (1, "openvla", "oft_1img"), (2, "openvla", "oft_2img")],
    ),
    ("index.md", "| GR00T N1.5", [(0, "gr00t", None)]),
    ("index.md", "| ACT (", [(0, "act", None)]),
    (
        "index.md",
        "| Diffusion Policy (",
        [(0, "diffusion_policy", None), (1, "diffusion_policy", "ddim10")],
    ),
    ("index.md", "| DP3 |", [(0, "dp3", None)]),
    ("index.md", "| Octo-Base", [(0, "octo", None), (1, "octo", "cached_kv")]),
    ("index.md", "| RT-1 (", [(0, "rt1", None), (1, "rt1", "cached")]),
    (
        "index.md",
        "| TD-MPC2 5M",
        [(0, "tdmpc2", None), (1, "tdmpc2", "size19"), (2, "tdmpc2", "size48")],
    ),
    ("index.md", "| HPT-Large", [(0, "hpt", None)]),
    ("index.md", "| DreamerV3-L", [(0, "dreamerv3", None)]),
    ("index.md", "| Gato-79M", [(0, "gato", None), (1, "gato", "prefill")]),
    ("index.md", "| PerAct", [(0, "peract", None)]),
    ("index.md", "| DINO-WM", [(0, "dino_wm", "encode"), (2, "dino_wm", None)]),
    ("index.md", "| MDT |", [(0, "mdt", None)]),
    ("index.md", "| Mamba Policy", [(0, "mamba_policy", None)]),
    ("index.md", "| RVT-2", [(0, "rvt2", None)]),
    ("index.md", "| NoMaD", [(0, "nomad", None)]),
    ("index.md", "| VQ-BeT", [(0, "vqbet", None)]),
    ("index.md", "| RDT-1B", [(0, "rdt1b", None)]),
    ("index.md", "| Depth Anything V2-S", [(0, "depth_anything_v2", None)]),
    ("index.md", "| 3D Diffuser Actor", [(0, "diffuser_actor_3d", None)]),
    ("index.md", "| V-JEPA 2-AC", [(0, "vjepa2_ac", None)]),
    ("index.md", "| SAM 2 Hiera-T", [(0, "sam2", None)]),
    ("index.md", "| YOLOv8n", [(0, "yolov8n", None)]),
    ("index.md", "| RT-DETR-R18", [(0, "rtdetr_r18", None)]),
    ("index.md", "| BEVFormer-tiny", [(0, "bevformer_tiny", None)]),
    ("index.md", "| PointPillars", [(0, "pointpillars", None)]),
    ("index.md", "| Cosmos Tokenizer", [(0, "cosmos_cv8x8x8", None)]),
    ("index.md", "| BAKU", [(0, "baku", None)]),
    ("models/vla.md", "- **SmolVLA", [(0, "smolvla", None)]),
    ("models/vla.md", "- **pi0**", [(0, "pi0", None)]),
    ("models/vla.md", "- **pi0.5**", [(0, "pi0", "pi05")]),
    (
        "models/vla.md",
        "- **OpenVLA-7B**",
        [(0, "openvla", None), (1, "openvla", "oft_1img"), (2, "openvla", "oft_2img")],
    ),
    ("models/vla.md", "- **RDT-1B", [(0, "rdt1b", None)]),
    ("models/vla.md", "- **GR00T N1.5", [(0, "gr00t", None)]),
    ("models/vla.md", "- **Octo-Base", [(0, "octo", None), (1, "octo", "cached_kv")]),
    ("models/vla.md", "- **HPT-Large", [(0, "hpt", None)]),
    ("models/policies.md", "- **DP3**", [(0, "dp3", None)]),
    (
        "models/policies.md",
        "- **Diffusion Policy (robomimic",
        [(0, "diffusion_policy", None), (1, "diffusion_policy", "ddim10")],
    ),
    ("models/policies.md", "- **ACT", [(0, "act", None)]),
    ("models/policies.md", "- **BAKU", [(0, "baku", None)]),
    ("models/policies.md", "- **MDT**", [(0, "mdt", None)]),
    ("models/policies.md", "- **VQ-BeT", [(0, "vqbet", None)]),
    ("models/policies.md", "- **Mamba Policy", [(0, "mamba_policy", None)]),
    ("models/policies.md", "- **NoMaD", [(0, "nomad", None)]),
    ("models/policies.md", "- **RT-1 (6 images", [(0, "rt1", None), (1, "rt1", "cached")]),
    ("models/policies.md", "- **Gato-79M", [(0, "gato", None), (1, "gato", "prefill")]),
    ("models/world-models.md", "- **DreamerV3-L, acting**", [(0, "dreamerv3", None)]),
    (
        "models/world-models.md",
        "- **TD-MPC2 5M",
        [(0, "tdmpc2", None), (1, "tdmpc2", "size19"), (2, "tdmpc2", "size48")],
    ),
    ("models/world-models.md", "- **DINO-WM**", [(0, "dino_wm", "encode"), (2, "dino_wm", None)]),
    ("models/world-models.md", "- **V-JEPA 2-AC", [(0, "vjepa2_ac", None)]),
    ("models/world-models.md", "- **Cosmos Tokenizer", [(0, "cosmos_cv8x8x8", None)]),
    ("models/perception.md", "- **Depth Anything V2-S", [(0, "depth_anything_v2", None)]),
    ("models/perception.md", "- **SAM 2", [(0, "sam2", None)]),
    ("models/perception.md", "- **YOLOv8n", [(0, "yolov8n", None)]),
    ("models/perception.md", "- **RT-DETR-R18", [(0, "rtdetr_r18", None)]),
    ("models/3d-driving.md", "- **BEVFormer-tiny", [(0, "bevformer_tiny", None)]),
    ("models/3d-driving.md", "- **PointPillars", [(0, "pointpillars", None)]),
    ("models/3d-driving.md", "- **PerAct", [(0, "peract", None)]),
    ("models/3d-driving.md", "- **RVT-2", [(0, "rvt2", None)]),
    ("models/3d-driving.md", "- **3D Diffuser Actor", [(0, "diffuser_actor_3d", None)]),
]

#: Guides that quote a model's exact cycle count.
EXACT = [("guides/dp3.md", "dp3", None), ("guides/smolvla.md", "smolvla", None)]


@cache
def _model(model_id: str, variant: str | None) -> Model:
    return build(model_id, variant)


def _cycles(model_id: str, variant: str | None) -> int:
    return _model(model_id, variant).cycles()


def _figures(page: str, start: str) -> list[tuple[float, int, str]]:
    """(value, decimals, unit) of the figures in the cell or bullet that starts with ``start``."""
    (line,) = [ln for ln in (DOCS / page).read_text(encoding="utf-8").splitlines()
               if ln.startswith(start)]  # fmt: skip
    text = line.split("|")[2] if line.startswith("|") else line.split("**:", 1)[1]
    text = WAS.sub("", text)
    out = []
    for number, unit in FIGURE.findall(text):
        decimals = len(number.split(".")[1]) if "." in number else 0
        out.append((float(number.replace(",", "")), decimals, unit))
    return out


@pytest.mark.parametrize(("page", "start", "wanted"), SHOWN, ids=lambda v: str(v)[:40])
def test_the_figures_a_page_shows_are_the_computed_totals(page, start, wanted):
    figures = _figures(page, start)
    for index, model_id, variant in wanted:
        shown, decimals, unit = figures[index]
        cycles = _cycles(model_id, variant)
        assert round(cycles / UNITS[unit], decimals) == shown, (
            page, model_id, variant, f"{cycles:,} cycles is {cycles / UNITS[unit]:,.4f} {unit}",
            f"the page shows {shown:,} {unit}",
        )  # fmt: skip


def _utilization_cells() -> list[tuple[str, str, str | None, float]]:
    """(row start, model, variant, first figure of the "% of SOL" cell) of the overview table."""
    lines = (DOCS / "index.md").read_text(encoding="utf-8").splitlines()
    out = []
    for page, start, wanted in SHOWN:
        if page == "index.md":
            (line,) = [ln for ln in lines if ln.startswith(start)]
            shown = re.match(r"\s*(\d+\.\d)", line.split("|")[3])
            out.append((start, wanted[0][1], wanted[0][2], float(shown.group(1))))
    return out


@pytest.mark.parametrize(("start", "model_id", "variant", "shown"), _utilization_cells())
def test_the_utilization_a_row_shows_is_the_computed_one(start, model_id, variant, shown):
    assert round(100 * _model(model_id, variant).utilization(), 1) == shown, start


@pytest.mark.parametrize(("page", "model_id", "variant"), EXACT)
def test_the_guides_quote_the_exact_cycles(page, model_id, variant):
    text = (DOCS / page).read_text(encoding="utf-8")
    assert f"{_cycles(model_id, variant):,}" in text


def test_every_model_is_shown_in_the_overview_table():
    index = (DOCS / "index.md").read_text(encoding="utf-8")
    shown = {
        model_id for page, _, wanted in SHOWN if page == "index.md" for _, model_id, _ in wanted
    }
    assert shown | {"locomotion"} == set(MODELS), set(MODELS) - shown
    assert "locomotion" in index.lower()


@pytest.mark.parametrize("model_id", sorted(MODELS))
def test_utilization_never_exceeds_the_speed_of_light(model_id):
    for variant in [None, *variants(model_id)]:
        assert _model(model_id, variant).utilization() <= 1.0, (model_id, variant)
