"""The real DP3 denoising step, covered (no emulator run): what runs where.

Pins the coverage the kernel library gives DP3 today, so a change that loses a
fusion, adds a seam or breaks a bank budget fails here by name.
"""

from __future__ import annotations

import warnings
from collections import Counter

import pytest
import torch

from ipu_compiler.capture import Graph, capture
from ipu_compiler.findings import map_tables
from ipu_compiler.memory import Hardware
from ipu_compiler.models import dp3
from ipu_compiler.planner import Elided, Plan, plan


@pytest.fixture(scope="module")
def graph() -> Graph:
    warnings.filterwarnings("ignore")
    torch.manual_seed(0)
    model = dp3.ConditionalUnet1D(dp3.DP3)
    return capture(model, dp3.example_inputs(dp3.DP3))


@pytest.fixture(scope="module")
def covered(graph) -> Plan:
    return plan(graph)


def test_every_op_is_a_kernel_an_alias_or_named_host_work(covered):
    kernels = Counter(s.kernel for s in covered.steps)
    assert kernels == {
        "conv1d_tm": 11,  # with the next: 2 a block x 12, 5 residual 1x1, 2 downsamples, final 2
        "conv1d_tm_blocked": 22,  # where reading the weights once saves time or DRAM rows
        "groupnorm_mish_tm": 25,
        "gemv_act": 25,  # each FiLM encoder split in scale and bias; the step encoder's first
        "gemm_tm": 1,  # the step encoder's second Linear (528 cycles, gemv_act's 533)
        "gated_residual_rows": 12,
        "conv_transpose1d_tm": 1,
        "conv_transpose1d_tm_blocked": 1,
        "concat_rows": 1,  # [step embedding | observation feature]
        "concat_groups": 2,  # the up path's skip concats
        "splice_lanes": 1,  # sinusoidal embedding: sin | cos, 64 features each
    }
    host = sorted(op.node.op for op in covered.host_ops)
    assert host == [
        "aten.cos.default",  # sinusoidal embedding
        "aten.mul.Tensor",  # timestep x frequencies
        "aten.sin.default",
    ]


def test_film_and_every_activation_are_fused(covered):
    labels = [s.match.label for s in covered.steps]
    assert sum("+FiLM" in label for label in labels) == 12
    assert sum(label.startswith("Mish -> Linear") for label in labels) == 24  # cond encoders
    assert "Linear 128->512 -> Mish" in labels  # step encoder
    assert not any(n.node.op == "aten.mish.default" for n in covered.host_ops)


def test_index_only_ops_need_no_kernel(covered):
    elided = Counter(u.node.op for u in covered.units if isinstance(u, Elided))
    assert elided == {
        "aten.as_strided.default": 24,  # FiLM scale / bias: each its own encoder's output
        "aten.permute.default": 2,  # moveaxis in (host writes it) and out (rows of the last step)
        "aten.unsqueeze.default": 1,
    }


def test_the_seams_are_the_timestep_embedding(covered):
    seams = covered.seams()
    readers = Counter((u.kernel if hasattr(u, "kernel") else "host", e.kind) for u, e in seams)
    assert readers == {("splice_lanes", "host_compute"): 2}  # sin and cos


def test_bank_budget_and_ids(covered):
    tables = map_tables(covered, Hardware())
    assert max(t.banks for t in tables) <= 16
    assert max(len(t.tables) for t in tables) <= 16
    assert max(t.words for t in tables) <= 1024


def test_mid_level_weights_do_not_fit_and_are_read_once(graph, covered):
    """2048 x 2048 x 5 weights are 163840 rows, more than the banks: conv1d_tm,
    the choice by cycles alone, walks them once per output step, so reads them
    T times; with DRAM counted conv1d_tm_blocked reads them once."""
    for chosen, kernel, reads in (
        (covered, "conv1d_tm_blocked", 1),
        (plan(graph, dram=False), "conv1d_tm", 4),
    ):
        tables = map_tables(chosen, Hardware())
        mid = [t for t in tables if t.step.match.label == "Conv1d 2048->2048 k5 s1 @T4"]
        assert mid
        for st in mid:
            w = next(t for t in st.tables if t.tensor == "w")
            assert st.step.kernel == kernel
            assert w.rows == 163840 and not w.whole and w.dram_reads == reads * w.rows


def test_without_handover_every_activation_round_trips(covered):
    """With hand-over, DRAM is written only for what leaves the IPU's programs
    (the graph's output and what the host reads back) and for the few small
    hand-overs spilled so that a table re-read many times gets their banks."""
    on = map_tables(covered, Hardware(handover=True))
    off = map_tables(covered, Hardware(handover=False))
    leaves = {covered.placed[o].buffer for o in covered.graph.outputs}
    leaves |= {covered.placed[e.value].buffer for op in covered.host_ops for e in op.inputs}
    spilled = [t for st in on for t in st.tables if t.dram_writes and t.buffer not in leaves]
    moved = sum(t.dram_reads + t.dram_writes for st in on for t in st.tables)
    assert sum(t.dram_writes for t in spilled) * 1000 < moved
    assert not any(t.dram_writes for st in on for t in st.tables if t.resident)
    assert sum(t.dram_writes for t in off) > 0
    # The activations' reads: the weights', all in all, may fall (the banks no
    # hand-over holds keep weights).
    handed = [[t for st in x for t in st.tables if t.source == "resident"] for x in (on, off)]
    assert sum(t.dram_reads for t in handed[1]) > sum(t.dram_reads for t in handed[0])
