"""The VLA of :mod:`vla` in torch alone: split into its vision, prefix and
expert parts with KV caches it gives, over the whole flow loop, what it gives
in one piece; and each part exports."""

from __future__ import annotations

import warnings

import pytest
import torch
from vla import CACHES, CAMERAS, SMALL, STEPS, build, time_embedding

warnings.filterwarnings("ignore")


def _double(value):
    if isinstance(value, list):
        return [_double(v) for v in value]
    return value.double() if value.is_floating_point() else value


def test_the_sizes_cross_a_128_boundary_unevenly():
    keys = SMALL.prefix + SMALL.actions
    assert keys > 128
    assert keys % 128
    assert SMALL.prefix % 128


def test_the_split_parts_with_caches_are_the_whole_model():
    model = build().double()
    given = {name: _double(value) for name, value in model.inputs().items()}
    with torch.no_grad():
        want = model.whole(**given)
        tokens = [model.vision(image) for image in given["images"]]
        caches = [c.double() for c in model.initial_caches()]
        fixed = [given[n] for n in ("text", "state", "valid", "prefix_pos")]
        model.prefix(*tokens, *fixed, *caches)
        written = [c.clone() for c in caches]
        x = given["noise"]
        for step in range(STEPS):
            time = time_embedding(1 - step / STEPS, SMALL.expert_width).double()
            velocity = model.expert(x, time, given["valid"], given["action_pos"], *caches)
            x = x - velocity / STEPS
    torch.testing.assert_close(x, want, rtol=1e-9, atol=1e-9)
    for name, cache, prefix in zip(CACHES, caches, written, strict=True):
        assert torch.equal(cache[:, :, : SMALL.prefix], prefix[:, :, : SMALL.prefix]), name


def test_the_padding_does_not_reach_the_actions():
    model = build().double()
    given = {name: _double(value) for name, value in model.inputs().items()}
    with torch.no_grad():
        want = model.whole(**given)
        padded = ~given["valid"][0, SMALL.prefix - 1 - SMALL.text : SMALL.prefix - 1]
        given["text"][0, padded] += 5.0
        torch.testing.assert_close(model.whole(**given), want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("part", ["vision", "prefix", "expert"])
def test_each_part_exports(part):
    model = build()
    given = model.inputs()
    caches = model.initial_caches()
    tokens = [torch.zeros(1, SMALL.camera_tokens, SMALL.width) for _ in range(CAMERAS)]
    example = {
        "vision": (given["images"][0],),
        "prefix": (*tokens, given["text"], given["state"], given["valid"], given["prefix_pos"],
                   *caches),
        "expert": (given["noise"], time_embedding(1.0, SMALL.expert_width), given["valid"],
                   given["action_pos"], *caches),
    }[part]  # fmt: skip
    program = torch.export.export(getattr(model, part), example).run_decompositions()
    written = {
        s.target
        for s in program.graph_signature.output_specs
        if s.kind.name == "USER_INPUT_MUTATION"
    }
    expected = {"vision": set(), "prefix": set(CACHES), "expert": {"k0", "v0"}}[part]
    assert written == expected
