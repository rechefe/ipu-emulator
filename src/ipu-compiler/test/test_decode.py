"""KV-cache decode steps on the emulator (:class:`~ipu_compiler.execute.Session`)
against torch: the models of :mod:`decode`, and a Hugging Face LLaMA step from
its graph file (``graphs/decode/llama_decode.pt2``).

Every call is held to its kernels' goldens, its output and caches to torch's
(float64; the graph file's to its float32 module), and the keys outside the
window it writes must keep their bits. One plan and one memory map serve every
position, the host only prepares what depends on the position alone (the mask,
the rotary and position rows), and a position past the end is refused. Where a
cache's rows are (in the banks, or streamed from DRAM where they do not fit) is
the compiler's choice: nothing here asserts it.
"""

from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from decode import MODELS, D, build, cache_rows

from ipu_compiler import archive, cost
from ipu_compiler import execute as execute_module
from ipu_compiler.allocate import allocate
from ipu_compiler.capture import capture, from_program
from ipu_compiler.planner import Plan, plan

warnings.filterwarnings("ignore")

HF_GRAPH = Path(__file__).parent.parent / "graphs" / "decode" / "llama_decode.pt2"

#: The positions stepped through, by max_len: the first ones, across the second
#: 128 where there is one, and the last.
POSITIONS = {100: (0, 1, 2, 3, 57, 99), 200: (0, 1, 127, 128, 129, 199)}

#: Each model and max_len stepped on the emulator.
STEPPED = [(name, 100) for name in MODELS] + [
    (name, 200) for name in ("llama", "llama_buffers", "llama_block")
]


@dataclass
class Case:
    """A decode step to run: its plan, and torch's own of it."""

    plan: Plan
    max_len: int
    cache_names: tuple[str, ...]
    #: The caches are module buffers: never passed to the session.
    buffered: bool
    position_name: str
    position: Callable[..., torch.Tensor]
    #: The caches before the first call, float32.
    initial: list[torch.Tensor]
    #: A fresh torch reference: ``(call, state)``.
    reference: Callable[[], tuple[Callable, Callable[[str], torch.Tensor]]]


def _torch_reference(model):
    def fresh():
        ref = copy.deepcopy(model).double()
        caches = [] if ref.buffered else [c.double() for c in ref.initial_caches()]

        def call(x, pos):
            with torch.no_grad():
                return ref(x.double(), pos, *caches)

        def state(name):
            return ref.get_buffer(name) if ref.buffered else caches[ref.cache_names.index(name)]

        return call, state

    return fresh


@functools.cache
def case(name: str, max_len: int, n: int = 1) -> Case:
    """``name`` of :data:`decode.MODELS` for calls of ``n`` tokens."""
    model = build(name, max_len)
    initial = model.initial_caches()
    given = [] if model.buffered else [c.clone() for c in initial]
    example = (torch.zeros(1, n, D), model.position(0, n), *given)
    return Case(
        plan(capture(model, example)),
        max_len,
        model.cache_names,
        model.buffered,
        "pos",
        model.position,
        initial,
        _torch_reference(model),
    )


@functools.cache
def hf_case() -> Case:
    """The Hugging Face LLaMA step (its caches buffers), from its graph file."""
    names = ("k_cache", "v_cache")

    def fresh():
        module = archive.load(HF_GRAPH).program.module()  # float32: its ops say so

        def call(x, pos):
            with torch.no_grad():
                return module(x, pos)

        return call, lambda name: getattr(module, name)

    loaded = archive.load(HF_GRAPH)
    return Case(
        plan(from_program(loaded.program)),
        100,
        names,
        True,
        "position",
        lambda start, n=1: torch.arange(start, start + n),
        [loaded.program.state_dict[name].clone() for name in names],
        fresh,
    )


def tokens(start: int, n: int = 1) -> torch.Tensor:
    """The ``n`` tokens at ``start``: the same whenever asked for."""
    gen = torch.Generator().manual_seed(1000 + start)
    return torch.randn(1, n, D, generator=gen)


def close(got, want) -> None:
    got, want = np.asarray(got, np.float64), np.asarray(want.detach(), np.float64)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * max(1.0, abs(want).max()))


class Decoder:
    """A session on ``c``, beside torch's reference of it."""

    def __init__(self, c: Case, **kwargs) -> None:
        self.case = c
        self.session = execute_module.Session(c.plan, **kwargs)
        self.restart()

    def restart(self) -> None:
        """Before the first call: torch's reference fresh, the caches initial."""
        self.call, self.state = self.case.reference()
        self.before = [t.clone() for t in self.case.initial]
        self.passed_caches = False

    def run(self, start: int, n: int = 1, *, give: list[torch.Tensor] | None = None):
        c = self.case
        x, pos = tokens(start, n), c.position(start, n)
        caches: list = []
        if not c.buffered:
            caches = [None] * len(c.cache_names)
            if not self.passed_caches:
                caches = [t.clone() for t in (c.initial if give is None else give)]
        run = self.session.run([x, pos, *caches])
        self.passed_caches = True
        assert run.passed, [s.detail for s in run.steps if not s.passed]
        return run, self.call(x, pos)

    def step(self, start: int, n: int = 1, **kwargs):
        """One call, its output and every cache against torch's."""
        run, want = self.run(start, n, **kwargs)
        close(run.outputs[0], want)
        outside = torch.ones(self.case.max_len, dtype=torch.bool)
        outside[start : start + n] = False
        for i, name in enumerate(self.case.cache_names):
            state = self.session.state(name)
            close(state, self.state(name))
            assert torch.equal(state.float()[:, :, outside], self.before[i][:, :, outside]), (
                f"{name}: keys outside [{start}, {start + n}) changed"
            )
            self.before[i] = state.float().clone()
        return run


# --- step by step ---------------------------------------------------------------------


@pytest.mark.parametrize(("name", "max_len"), STEPPED)
def test_decode_steps_match_torch(name, max_len):
    decoder = Decoder(case(name, max_len))
    for position in POSITIONS[max_len]:
        decoder.step(position)


@pytest.mark.parametrize(("name", "n"), [("llama", 1), ("gpt2", 1), ("llama", 5)])
def test_a_cache_appends_predicted_cycles_are_the_runs(name, n):
    """To the cycle at each position; the plan's figure is the slowest one's."""
    decoder = Decoder(case(name, 200, n))
    appends = [s for s in decoder.case.plan.steps if s.match.params.get("cache_write")]
    assert appends
    for position in (0, 126, 128, 200 - n):
        run = decoder.step(position, n)
        ran = {s.index: s.cycles for s in run.steps}
        for step in appends:
            at = {**step.case.params, "key_offset": position}
            assert cost.predicted(step.kernel, at) == ran[step.index]
            assert step.predicted >= ran[step.index]


def test_the_hugging_face_step_matches_torch():
    decoder = Decoder(hf_case())
    for position in POSITIONS[100]:
        decoder.step(position)


@pytest.mark.parametrize("name", ["llama", "llama_buffers", "gpt2"])
@pytest.mark.parametrize("max_len", POSITIONS)
def test_a_session_can_start_at_the_last_position(name, max_len):
    Decoder(case(name, max_len)).step(max_len - 1)


# --- prefill --------------------------------------------------------------------------


@pytest.mark.parametrize("max_len", [100, 200])
@pytest.mark.parametrize("name", ["llama", "llama_buffers", "llama_block", "two_layers"])
def test_prefill_then_one_token_at_a_time(name, max_len):
    """Two calls of 8 tokens on one plan, then single tokens on another, its
    session on the first one's caches where they are."""
    prefill = Decoder(case(name, max_len, 8))
    prefill.step(0, 8)
    prefill.step(8, 8)
    decode = Decoder(case(name, max_len), caches=prefill.session)
    decode.call, decode.state = prefill.call, prefill.state  # torch goes on
    decode.before, decode.passed_caches = prefill.before, True
    decode.step(16)
    decode.step(17)


# --- caches larger than the banks -----------------------------------------------------

#: 32,768 rows of caches, twice what the 16 banks of 1024 rows hold.
LONG = 8192


def test_caches_larger_than_the_banks_plan_with_one_memory_map():
    assert cache_rows(build("four_layers", LONG)) > 16 * 1024
    c = case("four_layers", LONG)
    allocate(c.plan)  # it fits: the caches stream where the banks do not hold them
    tainted, _ = _from_more_than_the_position(c)
    assert not [u.node.op for u in c.plan.host_ops if u.node.out in tainted]


def test_caches_larger_than_the_banks_decode():
    decoder = Decoder(case("four_layers", LONG))
    for position in (0, 1, 4000, LONG - 1):
        decoder.step(position)


# --- one plan, the host, reset, refusals ----------------------------------------------


def test_one_plan_and_one_memory_map_serve_every_position():
    c = case("llama", 200)
    memory = allocate(c.plan)
    regions = copy.deepcopy(memory.regions)
    params = [(s.kernel, dict(s.case.params)) for s in c.plan.steps]
    decoder = Decoder(c, memory=memory)
    ran = [[s.kernel for s in decoder.step(p).steps] for p in (0, 130, 1)]
    assert ran[0] == ran[1] == ran[2] == [kernel for kernel, _ in params]
    assert memory.regions == regions
    assert [(s.kernel, dict(s.case.params)) for s in c.plan.steps] == params


def _from_more_than_the_position(c: Case) -> tuple[set[str], set[str]]:
    """The values that depend on more than the position and the weights, and
    the caches' own (before and after the call)."""
    graph = c.plan.graph
    caches = {
        v.name
        for v in graph.values.values()
        if v.name in c.cache_names or v.target in c.cache_names
    }
    assert c.position_name in graph.inputs
    tainted = {*graph.inputs, *caches} - {c.position_name}
    for node in graph.nodes:
        if tainted & set(node.reads):
            tainted.add(node.out)
    return tainted, caches | {new for old, new in graph.mutated.items() if old in caches}


@pytest.mark.parametrize(
    "make",
    [functools.partial(case, name, 100) for name in MODELS]
    + [functools.partial(case, "llama_block", 100, 8), hf_case],
    ids=[*MODELS, "prefill", "hugging_face"],
)
def test_the_host_only_prepares_what_the_position_alone_decides(make):
    c = make()
    tainted, caches = _from_more_than_the_position(c)
    assert not [u.node.op for u in c.plan.host_ops if u.node.out in tainted]
    assert not [e.value for _, e in c.plan.seams() if e.value in caches]


@pytest.mark.parametrize("name", ["llama", "llama_buffers", "two_layers"])
def test_reset_returns_the_caches_to_their_initial_contents(name):
    decoder = Decoder(case(name, 100))
    for position in (0, 1, 2):
        decoder.step(position)
    decoder.session.reset()
    for cache, want in zip(decoder.case.cache_names, decoder.case.initial, strict=True):
        assert torch.equal(decoder.session.state(cache).float(), want)
    # The caches are where they were: none is passed again.
    passed = decoder.passed_caches
    decoder.restart()
    decoder.passed_caches = passed
    for position in (0, 1):
        decoder.step(position)


@pytest.mark.parametrize(
    ("name", "n", "start"),
    [("llama", 1, 100), ("llama", 1, -1), ("llama_buffers", 1, 100), ("gpt2", 1, 100),
     ("llama", 8, 96)],
)  # fmt: skip
def test_a_position_past_the_end_is_refused(name, n, start):
    decoder = Decoder(case(name, 100, n))
    decoder.step(0, n)
    held = [decoder.session.state(c).clone() for c in decoder.case.cache_names]
    caches = [] if decoder.case.buffered else [None] * len(held)
    position = decoder.case.position(start, n)
    with pytest.raises((ValueError, IndexError, RuntimeError), match="(?i)position|bounds|range"):
        decoder.session.run([tokens(0, n), position, *caches])
    for cache, before in zip(decoder.case.cache_names, held, strict=True):
        assert torch.equal(decoder.session.state(cache), before)
    decoder.step(1, n)


@pytest.mark.parametrize("name", ["llama", "llama_buffers"])
def test_execute_is_one_call_of_a_new_session(name):
    c = case(name, 100)
    call, state = c.reference()
    x, pos = tokens(0), c.position(0)
    given = [] if c.buffered else [t.clone() for t in c.initial]
    run = execute_module.execute(c.plan, [x, pos, *given])
    assert run.passed, [s.detail for s in run.steps if not s.passed]
    close(run.outputs[0], call(x, pos))
    for cache, mine, was in zip(c.cache_names, given, c.initial, strict=False):
        close(run.mutated[cache], state(cache))
        assert torch.equal(mine, was)  # the caller's tensor is its own
