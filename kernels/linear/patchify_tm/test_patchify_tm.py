"""patchify_tm: its cycle model, the ViT cost next to the patch GEMM, and the
one-binary rule (the golden comparison checks every patches row EXACT)."""

from __future__ import annotations

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(p):
    """The header's count: 4 + tokens (3 P + 4) + gh (2 + cl)."""
    pa, seg = p["patch"], p["patch"] * p.get("channels", 3)
    gh, gw = p["height"] // pa, p["width"] // pa
    cl = int((gw - 1) * seg % LANES + seg >= LANES)
    return 4 + gh * gw * (3 * pa + 4) + gh * (2 + cl)


def gemm_tm_cycles(tokens, in_features, out_features, bias):
    """gemm_tm's header formula, VE tiles only (out % 128 == 0), no act."""
    ct_in, ct_out = -(-in_features // LANES), out_features // LANES
    return 9 + tokens * (2 + ct_out * (in_features + ct_in + bias) + 1)


@pytest.mark.parametrize("name", ["default", "vit16", "remainders", "patches", "strip"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)


def test_the_vit_formula():
    """224 px: patch 14 (SigLIP 768, DINOv2-S 384 / -L 1024 out) and 16. The
    on-chip im2col costs 1.3% of SigLIP's patch GEMM (4.9% of DINOv2-S's); a
    direct strided-A GEMM would pay 2 P - ct_in + 1 = 24 a-row loads per
    token and output tile instead (36,864 for SigLIP: 3.1x this kernel)."""
    p14 = expected_cycles(dict(patch=14, height=224, width=224))
    p16 = expected_cycles(dict(patch=16, height=224, width=224))
    assert (p14, p16) == (11_828, 10_238)
    siglip = gemm_tm_cycles(256, 588, 768, 1)
    assert siglip == 913_161
    assert p14 / siglip < 0.013
    assert p14 / gemm_tm_cycles(256, 588, 384, 1) < 0.05
    assert 256 * 6 * 24 > 3 * p14


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
