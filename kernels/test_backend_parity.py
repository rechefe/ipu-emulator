"""Every kernel's default case on both backends, compared at every step (#352).

Each kernel and template of the tree, and each registry entry, runs its
default case (the first point, should it sweep) in every format the case runs
in, through the harness, on a ``LockstepModel``: the Python and the Rust
backend side by side, every commit record, host read, observer report and the
state after each run compared bit for bit (D11). The run must also pass the
kernel's own check against the reference, evaluated in-process.

Both backends run the faithful model (D8: the Rust backend has no
prototyping), so the target sets ``IPU_EMU_PROTOTYPING=0``.

The kernels whose default case runs long are :data:`NIGHTLY`: the heavy-tier
target runs them, the default-tier target the rest. ``BACKEND_PARITY_TIER``
(``default``, ``nightly`` or ``all``, the default) picks the kernels a run
compares.
"""

from __future__ import annotations

import os
import warnings

import pytest
from parity_lockstep import LockstepModel

from ipu_harness.assembly import AssemblyCache
from ipu_harness.cases import Case, expand
from ipu_harness.manifest import KernelManifest
from ipu_harness.registry import Registry, kernel_tree
from ipu_harness.runner import RunOptions, run_kernel
from ipu_harness.tables import declares_tables
from ipu_harness.variants import Variant

#: Kernels whose default case takes 10 s or more side by side (measured on a
#: 4-core host, four shards at once): the heavy tier compares them, the
#: default tier the rest (about 170 s of the 2,340 s the whole tree takes).
#: The big matmuls and projections, and the attention and convolution kernels
#: with the longest programs.
NIGHTLY: frozenset[str] = frozenset(
    (
        "attn_scores_tm",
        "attn_v_256x36",
        "attn_v_64x48",
        "attn_v_bcast_36",
        "attn_v_bcast_48",
        "attn_v_tm",
        "conv1d_tm",
        "conv_first_layer",
        "conv_transpose1d_tm",
        "gqa_attn_v",
        "gqa_scores",
        "matmul_144x144_x128",
        "matmul_144x288_x128",
        "matmul_192x192_x128",
        "matmul_192x384_x128",
        "matmul_240x240_x128",
        "matmul_240x480_x128",
        "matmul_288x144_x128",
        "matmul_384x192_x128",
        "matmul_432x144_x128",
        "matmul_480x240_x128",
        "matmul_576x192_x128",
        "matmul_720x240_x128",
        "matmul_x128_2tg_c2",
        "matmul_x128_2tg_c3",
        "matmul_x128_c2",
        "matmul_x128_c2_qkv",
        "matmul_x128_c3",
        "matmul_x128_c4",
        "pointnet_layer",
        "proj_ffn1_144_p4",
        "proj_ffn1_192_p4",
        "proj_ffn1_240_p4",
        "proj_ffn2_144_p4",
        "proj_ffn2_192_p4",
        "proj_ffn2_240_p4",
        "proj_outproj_144_p4",
        "proj_outproj_192_p4",
        "proj_outproj_240_p4",
        "proj_qkv_144_p4",
        "proj_qkv_192_p4",
        "proj_qkv_240_p4",
        "qk_scores_64x48",
    )
)

TIER_ENV = "BACKEND_PARITY_TIER"


#: The kernel tree; a kernel whose files do not load is in ``REGISTRY.invalid``
#: (checked below), so it cannot drop out of the comparison unseen.
REGISTRY = Registry.load(kernel_tree())


def _kernels() -> list[KernelManifest]:
    return sorted([*REGISTRY.manifests.values(), *REGISTRY.templates.values()], key=_name)


def _name(manifest: KernelManifest) -> str:
    return manifest.name


def _default_case(manifest: KernelManifest) -> Case:
    return next(c for c in expand(manifest) if c.decl is manifest.cases["default"])


def _selected(name: str) -> bool:
    tier = os.environ.get(TIER_ENV, "all")
    return tier == "all" or (name in NIGHTLY) == (tier == "nightly")


def _runs() -> list[tuple[KernelManifest, Case, Variant]]:
    runs = []
    for manifest in _kernels():
        if _selected(manifest.name):
            case = _default_case(manifest)
            runs.extend((manifest, case, fmt) for fmt in case.formats)
    return runs


RUNS = _runs()
_CACHE = AssemblyCache()


def test_every_kernel_of_the_tree_loads():
    assert not REGISTRY.invalid, REGISTRY.invalid


def test_the_nightly_kernels_are_kernels_of_the_tree():
    assert NIGHTLY <= {manifest.name for manifest in _kernels()}


@pytest.mark.parametrize(
    ("manifest", "case", "fmt"), RUNS, ids=[f"{m.name}-{f.value}" for m, _, f in RUNS]
)
def test_the_default_case_runs_alike_on_both_backends(manifest, case, fmt):
    options = RunOptions(model_factory=LockstepModel, tables=declares_tables(manifest))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*-only .* slot")
        result = run_kernel(manifest, case, fmt, options, cache=_CACHE)
    assert result.passed, result.describe()
    if result.tables is not None:
        assert not result.tables.errors, [error.describe() for error in result.tables.errors]
