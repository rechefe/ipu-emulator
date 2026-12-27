"""SmolVLA's structure (:mod:`vla`) on the emulator: a vision plan called for
each camera, a prefix plan that writes the KV caches, and an expert plan run
once a flow step through ``Session(expert_plan, caches=prefix_session)``, which
takes over the prefix session's caches by name, where they are (no host copy).

Every call is held to its kernels' goldens and the actions to torch's in
float64 (:func:`test_vla_models` proves the split against the whole model), the
prefix's keys keep their bits, and the host only prepares what the masks and
positions alone decide.
"""

from __future__ import annotations

import copy
import functools
import warnings

import numpy as np
import pytest
import torch
from vla import CACHES, CAMERAS, REAL, SMALL, STEPS, VLA, Sizes, build, time_embedding

from ipu_compiler import execute as execute_module
from ipu_compiler.allocate import allocate
from ipu_compiler.capture import capture
from ipu_compiler.planner import Plan, plan

warnings.filterwarnings("ignore")

#: The inputs the host may compute on: they say which keys and where, not what.
PREPARED = {"valid", "pos"}


@functools.cache
def model(sizes: Sizes = SMALL) -> VLA:
    return build(sizes)


@functools.cache
def planned(part: str, sizes: Sizes = SMALL) -> Plan:
    """The plan of ``part`` of the model: ``vision``, ``prefix`` or ``expert``,
    the expert's made for the prefix's caches."""
    given = model(sizes).inputs()
    caches = model(sizes).initial_caches()
    # A tensor each: torch.export takes one tensor given twice for one input.
    tokens = [torch.zeros(1, sizes.camera_tokens, sizes.width) for _ in range(CAMERAS)]
    example = {
        "vision": lambda: (given["images"][0],),
        "prefix": lambda: (*tokens, given["text"], given["state"], given["valid"],
                           given["prefix_pos"], *caches),
        "expert": lambda: (given["noise"], time_embedding(1.0, sizes.expert_width),
                           given["valid"], given["action_pos"], *caches),
    }[part]()  # fmt: skip
    beside = planned("prefix", sizes) if part == "expert" else None
    return plan(capture(getattr(model(sizes), part), example), caches=beside)


def close(got, want, tol: float = 1e-5) -> None:
    got, want = np.asarray(got, np.float64), np.asarray(want.detach(), np.float64)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol * max(1.0, abs(want).max()))


def passed(run):
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    return run.outputs


class Robot:
    """The three sessions, beside torch's parts in float64."""

    def __init__(self) -> None:
        self.ref = copy.deepcopy(model()).double()
        self.caches = [c.double() for c in model().initial_caches()]
        self.vision = execute_module.Session(planned("vision"))
        self.prefix = execute_module.Session(planned("prefix"))
        self.expert = None

    def observe(self, seed: int, padding: int) -> dict:
        """One observation through the vision and prefix plans."""
        given = model().inputs(seed, padding)
        tokens, want_tokens = [], []
        for image in given["images"]:
            (out,) = passed(self.vision.run([image]))
            with torch.no_grad():
                want_tokens.append(self.ref.vision(image.double()))
            close(out, want_tokens[-1])
            tokens.append(torch.from_numpy(np.asarray(out, np.float32)))
        fixed = [given[n] for n in ("text", "state", "valid", "prefix_pos")]
        first = self.expert is None
        held = [c.clone() for c in model().initial_caches()] if first else [None] * len(CACHES)
        (hidden,) = passed(self.prefix.run([*tokens, *fixed, *held]))
        with torch.no_grad():
            want = self.ref.prefix(
                *want_tokens, *(t.double() if t.is_floating_point() else t for t in fixed),
                *self.caches,
            )  # fmt: skip
        close(hidden, want)
        if first:
            self.expert = execute_module.Session(planned("expert"), caches=self.prefix)
        return given

    def act(self, given: dict, steps: int = STEPS) -> None:
        """``steps`` of the flow loop, the loop itself on the host."""
        width = SMALL.expert_width
        x, want_x = given["noise"], given["noise"].double()
        for step in range(steps):
            time = time_embedding(1 - step / STEPS, width)
            none = [None] * len(CACHES)
            (velocity,) = passed(
                self.expert.run([x, time, given["valid"], given["action_pos"], *none])
            )
            with torch.no_grad():
                want = self.ref.expert(
                    want_x, time.double(), given["valid"], given["action_pos"], *self.caches
                )
            close(velocity, want, tol=1e-4)
            x = x - torch.from_numpy(np.asarray(velocity, np.float32)) / STEPS
            want_x = want_x - want / STEPS
        close(x, want_x, tol=1e-4)

    def prefix_keys(self) -> dict[str, torch.Tensor]:
        return {n: self.expert.state(n)[:, :, : SMALL.prefix].float().clone() for n in CACHES}


def chunk(robot: Robot, *, seed: int, padding: int, steps: int = STEPS) -> None:
    """One observation and ``steps`` of its flow loop, the caches checked after."""
    given = robot.observe(seed, padding)
    written = robot.prefix_keys()
    robot.act(given, steps)
    for name, want in zip(CACHES, robot.caches, strict=True):
        assert torch.equal(robot.prefix_keys()[name], written[name]), name
        close(robot.expert.state(name), want, tol=1e-4)
        # one cache in two sessions, not a copy of it
        assert torch.equal(robot.expert.state(name), robot.prefix.state(name)), name


def test_one_action_chunk():
    chunk(Robot(), seed=2, padding=20)


def test_a_second_observation_in_the_same_sessions():
    robot = Robot()
    chunk(robot, seed=2, padding=20, steps=1)  # the expert has appended its keys
    # Other text padding, so other positions.
    chunk(robot, seed=3, padding=5, steps=2)


def _tainted(covered: Plan) -> set[str]:
    """The values that depend on an input other than a mask or a position."""
    graph = covered.graph
    tainted = set(graph.inputs) - PREPARED
    for node in graph.nodes:
        if tainted & set(node.reads):
            tainted.add(node.out)
    return tainted


def _only_preparation_on_the_host(covered: Plan) -> None:
    tainted = _tainted(covered)
    assert PREPARED & set(covered.graph.inputs) or not covered.host_ops
    assert not [(u.node.op, u.node.scope) for u in covered.host_ops if u.node.out in tainted]
    # no activation and no cache passes through the host either
    assert not [e.value for _, e in covered.seams() if e.value in tainted]


@pytest.mark.parametrize("part", ["vision", "prefix", "expert"])
def test_the_host_only_prepares_inputs(part):
    _only_preparation_on_the_host(planned(part))
    assert set(planned(part).persistent.values()) == set(() if part == "vision" else CACHES)


@pytest.mark.parametrize("part", ["prefix", "expert"])
def test_smolvla_s_real_sizes_plan_and_fit(part):
    """960 and 720 wide, 241 prefix keys and 50 actions, one self-attention and
    one cross-attention layer: planned, not run."""
    assert (REAL.prefix, REAL.actions) == (241, 50)
    covered = planned(part, REAL)
    allocate(covered)
    assert set(covered.persistent.values()) == set(CACHES)  # none kept on the host
    _only_preparation_on_the_host(covered)
