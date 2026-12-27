"""The decode-step models of :mod:`decode` in torch alone: a sequence decoded
through the caches equals the same model over the whole sequence without one,
and each exports with its cache writes as mutations."""

from __future__ import annotations

import warnings

import pytest
import torch
from decode import MODELS, D, build

warnings.filterwarnings("ignore")

MAX_LENS = (100, 200)  # neither a multiple of 128; one above it


def _decode(model, x, calls):
    """``x`` through ``model`` in ``calls`` (tokens a call); the outputs and caches."""
    caches = [c.double() for c in model.initial_caches()]
    given = [] if model.buffered else caches
    out, start = [], 0
    for n in calls:
        out.append(model(x[:, start : start + n], model.position(start, n), *given))
        start += n
    if model.buffered:
        caches = [model.get_buffer(name) for name in model.cache_names]
    return torch.cat(out, dim=1), caches


@pytest.mark.parametrize("max_len", MAX_LENS)
@pytest.mark.parametrize("name", MODELS)
def test_decoding_step_by_step_is_the_whole_sequence(name, max_len):
    model = build(name, max_len).double()
    torch.manual_seed(2)
    x = torch.randn(1, max_len, D, dtype=torch.float64)
    with torch.no_grad():
        got, _ = _decode(model, x, [1] * max_len)
        want = model.full(x)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", [n for n in MODELS if n != "gpt2"])  # its position is a scalar
def test_a_prefill_then_one_token_at_a_time_is_the_whole_sequence(name):
    model = build(name, 100).double()
    torch.manual_seed(2)
    x = torch.randn(1, 12, D, dtype=torch.float64)
    with torch.no_grad():
        got, caches = _decode(model, x, [8, 1, 1, 1, 1])
        step, stepped = _decode(build(name, 100).double(), x, [1] * 12)
        want = model.full(x)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(step, want, rtol=1e-6, atol=1e-6)
    for a, b in zip(caches, stepped, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_it_exports_with_each_cache_write_as_a_mutation(name):
    model = build(name, 100)
    given = [] if model.buffered else model.initial_caches()
    x, pos = torch.zeros(1, 1, D), model.position(0)
    program = torch.export.export(model, (x, pos, *given))
    write = "index_put_" if name == "llama_index_put" else "index_copy_"
    targets = [str(n.target) for n in program.graph.nodes if n.op == "call_function"]
    assert targets.count(f"aten.{write}.default") == len(model.cache_names)
    signature = program.run_decompositions().graph_signature
    kind = "BUFFER_MUTATION" if model.buffered else "USER_INPUT_MUTATION"
    written = [s.target for s in signature.output_specs if s.kind.name == kind]
    assert written == list(model.cache_names)
    buffers = set(signature.buffers_to_mutate.values())
    assert buffers == (set(model.cache_names) if model.buffered else set())
