"""deform_attn_tm: the cycle count pinned to tables.cycles (word by word) and,
at the model level shapes, to literal emulator counts; one program a
(levels, points, ref_groups) form (a template kernel); the limits refused at
plan time; and a sampled output that is neither zero nor the one without the
zero padding (grid_sample's "border")."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location("deform_attn_tm_tables", HERE / "tables.py")
TABLES = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TABLES)

_ref_spec = importlib.util.spec_from_file_location("deform_attn_tm_ref", HERE / "reference.py")
REFERENCE = importlib.util.module_from_spec(_ref_spec)
_ref_spec.loader.exec_module(REFERENCE)


def test_cycles_follow_the_count(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == TABLES.cycles(p), (case.name, result.cycles)


#: Emulator counts of one query at the model level shapes: RT-DETR-R18's
#: decoder (80 / 40 / 20, 3 levels x 4 points, boxes), BEVFormer-tiny's TSA
#: (2 BEV frames 50 x 50 x 4 points) and SCA (a camera 15 x 25, 8 points,
#: 4 z-anchors).
MEASURED = {"rtdetr": 25_616, "bevformer_tsa": 16_084, "bevformer_sca": 3_200}


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_model_shapes_at_their_measured_cycles(cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    assert result.cycles == MEASURED[name], (name, result.cycles)


def test_one_program_a_form(kernel, cases):
    """A template kernel: levels, points and ref_groups are Jinja parameters,
    so each (levels, points, ref_groups) form is its own program; the level
    shapes and the query count are CRs, so a form's shapes share it."""
    cache = AssemblyCache()
    forms = set()
    for case in cases:
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        forms.add(tuple(plan.params[k] for k in ("levels", "points", "ref_groups")))
        assemble(plan, cache)
    assert cache.assembled == len(forms), f"{cache.assembled} programs, {len(forms)} forms"


SHAPE = {"queries": 1, "h0": 4, "w0": 16, "h1": 4, "w1": 16, "h2": 4, "w2": 16}


@pytest.mark.parametrize(
    ("params", "key"),
    [
        ({"levels": 4, "points": 4}, "params.levels"),  # stock Deformable DETR
        ({"levels": 1, "points": 9, "ref_groups": 1}, "params.points"),
        ({"levels": 2, "points": 8, "ref_groups": 1}, "derived.lp_ok"),
        ({"levels": 3, "points": 6, "ref_groups": 1}, "derived.lp_ok"),
        ({"levels": 2, "points": 4, "ref_groups": 0}, "derived.box_ok"),
        ({"heads": 4}, "params.heads"),
        ({"w0": 15}, "params.w0"),
        ({"h0": 129}, "params.h0"),
    ],
)
def test_forms_past_the_limits_are_refused(kernel, params, key):
    with pytest.raises(PlanError) as error:
        plan_case(kernel, {"heads": 8, **SHAPE, **params}, FP32)
    assert error.value.key == key, error.value


@pytest.mark.parametrize(
    "params",
    [
        {"levels": 3, "points": 5, "ref_groups": 1},
        {"levels": 3, "points": 3, "ref_groups": 0},
        {"levels": 1, "points": 8, "ref_groups": 4},
    ],
)
def test_forms_at_the_limits_plan(kernel, params):
    plan_case(kernel, {"heads": 8, **SHAPE, **params}, FP32)


def test_output_is_a_real_sample(kernel, cases, run_case):
    """The default case's offsets reach past the levels: the output is the
    zero-padded sample, measurably not the border-padded one."""
    (case,) = [c for c in cases if c.name == "default"]
    result = run_case(case, FP32)
    out = np.asarray(result.outputs["out"], dtype=np.float64)
    assert result.passed, result.describe()
    assert np.all(np.isfinite(out))
    assert np.abs(out).max() > 0.05
    assert len(np.unique(np.round(out, 6))) > out.size // 2
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    tensors = {
        k: torch.from_numpy(np.asarray(v, dtype=np.float64))
        for k, v in inputs_for(case, plan).tensors.items()
    }
    params = {k: v for k, v in plan.params.items() if k != "heads"}
    zeros = REFERENCE.reference(**tensors, heads=8, **params)["out"].numpy()
    border = REFERENCE.reference(**tensors, heads=8, padding_mode="border", **params)["out"]
    np.testing.assert_allclose(out, zeros, rtol=1e-4, atol=1e-4)
    assert np.abs(out - border.numpy()).max() > 0.05, "the zero padding was not applied"
