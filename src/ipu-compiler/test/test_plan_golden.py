"""Plans pinned as text: an MLP with a residual, a pre-norm attention block and
a small CNN block, each as :func:`~ipu_compiler.plan_text.plan_text` under
``test/golden/``. A change to what the passes decide shows as a diff here.

To accept an intended change, regenerate and review the diff::

    IPU_UPDATE_GOLDENS=1 python -m pytest test/test_plan_golden.py

(from ``src/ipu-compiler``; Bazel runs the check only, in a read-only tree).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest
import torch
from blocks import CASES

from ipu_compiler.capture import capture
from ipu_compiler.plan_text import plan_text
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")

GOLDEN = Path(os.environ.get("IPU_GOLDEN_DIR", Path(__file__).parent / "golden"))
#: The goldens' models, by the name of their case in test_blocks_run.
MODELS = {"mlp_residual": "mlp", "attention_block": "attention", "cnn_block": "cnn"}


def text_of(case: str) -> str:
    make, shape, _ = CASES[case]
    torch.manual_seed(0)
    model = make().eval()
    return plan_text(plan(capture(model, (torch.randn(*shape),))))


@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_plan_is_the_golden_one(name):
    got = text_of(MODELS[name])
    path = GOLDEN / f"{name}.plan.txt"
    if os.environ.get("IPU_UPDATE_GOLDENS"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(got, newline="\n")
    assert path.read_text() == got, (
        f"{path.name} differs: if intended, regenerate with IPU_UPDATE_GOLDENS=1"
    )


def test_the_text_is_the_same_twice():
    assert text_of("mlp") == text_of("mlp")
