"""Small blocks of the zoo's op families run on the emulator, each step held
to its kernel's golden and the output to torch in float64: a CNN block
(BatchNorm folded, a residual, depthwise, pooling) and a transformer MLP block
(LayerNorm, GELU and the residual fused into gemm_tm), a MobileViT block
(timm's ``MobileVitBlock`` in plain torch: the patch unfold and fold as row
orders), attention: a ViT block (its q|k|v Linear split) and LLaMA's
grouped-query causal attention, Q, K and V handed over in place; a whole
LLaMA decoder layer (RMSNorm, RoPE with Q token-major and K channel-major,
SwiGLU); ViT's patch embedding (a stride-16 convolution as a Linear); and
attention over stacked batches, handed over in place too."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from blocks import CASES, HOST, STACKED, base
from torch import nn

from ipu_compiler.capture import capture
from ipu_compiler.execute import execute
from ipu_compiler.planner import plan

warnings.filterwarnings("ignore")


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_block_runs_on_kernels_and_matches_torch(name):
    make, shape, kernels = CASES[name]
    torch.manual_seed(0)
    model = make().eval()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):  # running statistics a trained net has
            module.running_mean.uniform_(-0.2, 0.2)
            module.running_var.uniform_(0.5, 1.5)
    x = torch.randn(*shape)
    covered = plan(capture(model, (x,)))
    assert [base(s.kernel) for s in covered.steps] == kernels
    assert len(covered.host_ops) == HOST.get(name, 0), [h.node.op for h in covered.host_ops]
    run = execute(covered, [x], check=True)
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    want = model.double()(x.double()).detach().numpy()
    np.testing.assert_allclose(run.outputs[0], want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["attention", "gqa_causal", *sorted(STACKED)])
def test_attention_hands_every_tensor_over_in_place(name):
    """No op runs on the host and no rows go through it between two steps,
    whatever the batch: Q, K, V and O are stored as the Linears write and
    read them."""
    make, shape, _ = CASES[name]
    torch.manual_seed(0)
    covered = plan(capture(make().eval(), (torch.randn(*shape),)))
    assert covered.host_ops == []
    assert [(u.kernel, e.tensor, e.kind) for u, e in covered.seams()] == []
