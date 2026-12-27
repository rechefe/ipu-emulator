"""Decoding through a :class:`~ipu_compiler.execute.Session`: a KV cache that
stays in XMEM from call to call, written at a position given at run time.

The end of it is a small grouped-query attention layer with RoPE, a buffer
for each of K and V: ten positions, one at a time, on the emulator, against
torch float64 and against the same layer without a cache over all the tokens.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ipu_compiler import execute as execute_module
from ipu_compiler.capture import capture
from ipu_compiler.execute import Session, execute
from ipu_compiler.planner import plan

HIDDEN, HEADS, KV, D = 96, 4, 2, 32


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def heads(x: torch.Tensor) -> torch.Tensor:
    return x.view(1, x.shape[1], KV, D).transpose(1, 2)


class Decoder(nn.Module):
    """A LLaMA-style attention layer: Q, K and V, RoPE, ``KV`` heads for
    ``HEADS`` of Q's, residual add. With ``length`` its caches are buffers and
    a call is given the positions of its tokens; without, it is the layer
    over all of them."""

    def __init__(self, length: int, *, bias: bool = False, cached: bool = True) -> None:
        super().__init__()
        self.length, self.cached = length, cached
        self.q = nn.Linear(HIDDEN, HEADS * D, bias=bias)
        self.k = nn.Linear(HIDDEN, KV * D, bias=bias)
        self.v = nn.Linear(HIDDEN, KV * D, bias=bias)
        self.o = nn.Linear(HEADS * D, HIDDEN, bias=False)
        angles = torch.arange(length)[:, None] / 1e4 ** (torch.arange(0, D, 2) / D)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())
        if cached:
            self.register_buffer("keys", torch.zeros(1, KV, length, D))
            self.register_buffer("values", torch.zeros(1, KV, length, D))

    def forward(self, x: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q(x).view(b, n, HEADS, D).transpose(1, 2)
        k = self.k(x).view(b, n, KV, D).transpose(1, 2)
        v = self.v(x).view(b, n, KV, D).transpose(1, 2)
        cos, sin = self.cos[position], self.sin[position]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        places = position
        if self.cached:
            self.keys.index_copy_(2, position, k)
            self.values[:, :, position] = v
            k, v, places = self.keys, self.values, torch.arange(self.length)
        mask = places[None, :] <= position[:, None]
        k, v = (t.repeat_interleave(HEADS // KV, dim=1) for t in (k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.o(a.transpose(1, 2).reshape(b, n, HEADS * D))


def decoder(length: int, **options: bool) -> Decoder:
    torch.manual_seed(5)
    return Decoder(length, **options).eval()


def whole(model: Decoder, x: torch.Tensor) -> torch.Tensor:
    """The same layer without a cache, float64, over all the tokens of ``x``."""
    plain = Decoder(model.length, bias=model.q.bias is not None, cached=False)
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if k in plain.state_dict()})
    with torch.no_grad():
        return plain.double().eval()(x.double(), torch.arange(x.shape[1]))


@pytest.mark.parametrize(("length", "tokens", "calls"), [(12, 1, 10), (150, 3, 2)])
def test_a_decode_is_torchs_and_the_layers_without_a_cache(length, tokens, calls):
    model = decoder(length)
    x = torch.randn(1, tokens * calls, HIDDEN)
    graph = capture(model, (x[:, :tokens], torch.arange(tokens)))
    covered = plan(graph)
    assert len(covered.persistent) == 2
    assert {u.kind for u in covered.host_ops} == {"position"}
    session = Session(covered)
    whole_layer, reference = whole(model, x), decoder(length).double()
    programs = None
    for call in range(calls):
        at = torch.arange(call * tokens, (call + 1) * tokens)
        now = x[:, at]
        run = session.run([now, at])
        assert run.passed, [(s.kernel, s.detail) for s in run.steps if not s.passed]
        with torch.no_grad():
            want = reference(now.double(), at)
        np.testing.assert_allclose(run.outputs[0], want.numpy(), atol=2e-5)
        np.testing.assert_allclose(run.outputs[0], whole_layer[:, at].numpy(), atol=2e-5)
        for name in ("keys", "values"):
            np.testing.assert_allclose(
                session.state(name).numpy(), getattr(reference, name).numpy(), atol=1e-5
            )
        ran = [(s.kernel, s.index) for s in run.steps]
        assert programs in (None, ran)
        programs = ran


def _refused(session: Session, inputs: list, match: str) -> None:
    before = {n: session.state(n) for n in ("keys", "values")}
    with pytest.raises(ValueError, match=match):
        session.run(inputs)
    for name, held in before.items():
        assert torch.equal(session.state(name), held)


def test_a_position_the_cache_has_not_is_refused_and_nothing_changes():
    covered = plan(capture(decoder(12), (torch.randn(1, 2, HIDDEN), torch.arange(2))))
    session = Session(covered)
    x = torch.randn(1, 2, HIDDEN)
    session.run([x, torch.arange(2)])
    _refused(session, [x, torch.tensor([11, 12])], "position")
    _refused(session, [x, torch.tensor([-1, 0])], "position")
    _refused(session, [x, torch.tensor([3, 5])], "position")  # not one after the other
    _refused(session, [x[:, :1], torch.arange(1)], "shape")
    _refused(session, [None, torch.arange(2)], "is None")
    assert session.run([x, torch.tensor([10, 11])]).passed


@pytest.mark.parametrize("place", [3.7, -0.5])
def test_a_floating_position_is_refused_and_nothing_is_written(place):
    """``int(3.7)`` is a place the cache has: torch refuses such an index."""

    class Put(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = nn.Linear(HIDDEN, KV * D, bias=False)

        def forward(self, x: torch.Tensor, at: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
            keys.index_copy_(2, at, heads(self.k(x)))
            return keys * 2.0

    x, keys = torch.randn(1, 1, HIDDEN), torch.randn(1, KV, 12, D)
    session = Session(plan(capture(Put().eval(), (x, torch.arange(1), keys))))
    assert session.run([x, torch.tensor([1]), keys.clone()]).passed
    before = session.state("keys").clone()
    with pytest.raises(ValueError, match="input at is torch.float32"):
        session.run([x, torch.tensor([place]), None])
    assert torch.equal(session.state("keys"), before)


def test_a_position_read_as_a_number_is_refused_at_capture():
    class Number(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("keys", torch.zeros(1, 1, 12, 8))

        def forward(self, k: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
            start = at.item()
            torch._check(start >= 0)
            torch._check(start < 12)
            self.keys.narrow(2, start, 1).copy_(k)
            return self.keys * 2.0

    with pytest.raises(ValueError, match="integer tensor that indexes"):
        capture(Number(), (torch.randn(1, 1, 1, 8), torch.tensor(3)))


class Kept(nn.Module):
    """A cache no kernel can write in place: its old contents are read
    (``"read"``), or it is written twice in a call (``"twice"``)."""

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how
        self.k = nn.Linear(HIDDEN, KV * D, bias=False)
        self.register_buffer("keys", torch.ones(1, KV, 12, D))

    def forward(self, x: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        old = self.keys * 3.0
        self.keys.index_copy_(2, at, heads(self.k(x)))
        if self.how == "twice":
            self.keys[:, :, 11:] = heads(self.k(x))
            return self.keys * 2.0
        return self.keys * 2.0 + old


@pytest.mark.parametrize("how", ["read", "twice"])
def test_a_cache_no_kernel_writes_in_place_is_right_on_the_host(how):
    model = Kept(how).eval()
    covered = plan(capture(model, (torch.randn(1, 1, HIDDEN), torch.arange(1))))
    assert not covered.persistent
    session, reference = Session(covered), Kept(how).double()
    reference.load_state_dict(model.state_dict())
    for place in (0, 4):
        x, at = torch.randn(1, 1, HIDDEN), torch.tensor([place])
        run = session.run([x, at])
        assert run.passed
        with torch.no_grad():
            want = reference(x.double(), at)
        np.testing.assert_allclose(run.outputs[0], want.numpy(), atol=1e-5)
        np.testing.assert_allclose(session.state("keys").numpy(), reference.keys.numpy(), atol=1e-5)


def test_one_tensor_given_as_two_examples_is_two_inputs():
    class Two(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a - 2 * b

    same = torch.zeros(2, 8)
    graph = capture(Two(), (same, same))
    assert all(graph.users(name) for name in graph.inputs)


def test_a_cache_written_whole_and_then_read_stays_in_place():
    """An input cache: the exported ``copy`` into it is what the module reads."""

    class Whole(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = nn.Linear(HIDDEN, KV * D, bias=False)

        def forward(self, x: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
            keys[:, :, : x.shape[1]] = heads(self.k(x))
            return keys * 2.0

    example = (torch.randn(1, 12, HIDDEN), torch.zeros(1, KV, 12, D))
    covered = plan(capture(Whole().eval(), example))
    assert list(covered.persistent.values()) == ["keys"]
    assert not covered.host_ops


# --- two plans on one state -----------------------------------------------------------

PREFIX, NEW = 130, 5


class Writer(nn.Module):
    """A prefix: writes its K and V whole, and counts its calls."""

    def __init__(self, length: int = PREFIX) -> None:
        super().__init__()
        self.k, self.v = (nn.Linear(HIDDEN, KV * D) for _ in range(2))
        self.register_buffer("keys", torch.zeros(1, KV, length, D))
        self.register_buffer("values", torch.zeros(1, KV, length, D))
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.keys.copy_(heads(self.k(x)))
        self.values[:, :, : x.shape[1]] = heads(self.v(x))
        self.calls += 1
        return x * 2.0


class Reader(nn.Module):
    """Attends over the prefix's K and V and its own after them; it writes
    neither (``cat``), and takes them as buffers or (``inputs``) as arguments."""

    def __init__(self, *, inputs: bool, length: int = PREFIX) -> None:
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(HIDDEN, KV * D) for _ in range(3))
        if not inputs:
            self.register_buffer("keys", torch.ones(1, KV, length, D))
            self.register_buffer("values", torch.ones(1, KV, length, D))
            self.register_buffer("calls", torch.zeros((), dtype=torch.int64))

    def forward(self, x, keys=None, values=None, calls=None):
        keys, values, calls = (
            getattr(self, n, given)
            for n, given in (("keys", keys), ("values", values), ("calls", calls))
        )
        k = torch.cat((keys, heads(self.k(x))), dim=2)
        v = torch.cat((values, heads(self.v(x))), dim=2)
        a = F.scaled_dot_product_attention(heads(self.q(x)), k, v)
        return a.transpose(1, 2).reshape(1, -1, KV * D) + calls


def pair(*, inputs: bool) -> tuple[Writer, Reader]:
    torch.manual_seed(3)
    return Writer().eval(), Reader(inputs=inputs).eval()


@pytest.mark.parametrize("inputs", [False, True], ids=["buffers", "inputs"])
def test_a_plan_reads_another_plans_caches_in_place(inputs):
    writer, reader = pair(inputs=inputs)
    x = torch.randn(1, PREFIX, HIDDEN)
    theirs = plan(capture(writer, (x,)))
    held = (writer.keys, writer.values, writer.calls) if inputs else ()
    example = (torch.randn(1, NEW, HIDDEN), *held)
    mine = plan(capture(reader, example), caches=theirs)
    assert len(theirs.persistent) == len(mine.persistent) == 2
    assert not mine.graph.mutated  # it writes none of them
    assert not [e for _, e in mine.seams() if e.value in mine.persistent.values()]
    assert not [s for s in mine.steps if s.match.label.startswith("Cache append")]
    prefix = Session(theirs)
    expert = Session(mine, caches=prefix)
    writer, reader = writer.double(), reader.double()
    for chunk in range(2):  # a new prefix in the same sessions
        x = torch.randn(1, PREFIX, HIDDEN)
        assert prefix.run([x]).passed
        with torch.no_grad():
            writer(x.double())
        keys = prefix.state("keys")
        for _ in range(5):
            y = torch.randn(1, NEW, HIDDEN)
            run = expert.run([y, *(None,) * len(held)])
            assert run.passed, [(s.kernel, s.detail) for s in run.steps if not s.passed]
            if inputs:
                caches = (writer.keys, writer.values, writer.calls)
            else:
                caches = ()
                for name in ("keys", "values", "calls"):
                    reader.get_buffer(name).copy_(writer.get_buffer(name))
            with torch.no_grad():
                want = reader(y.double(), *caches)
            np.testing.assert_allclose(run.outputs[0], want.numpy(), atol=2e-5)
        assert torch.equal(prefix.state("keys"), keys)
        assert torch.equal(expert.state("keys"), keys)
        assert int(expert.state("calls")) == chunk + 1


def test_a_plan_not_made_for_the_caches_it_reads_is_refused():
    writer, reader = pair(inputs=False)
    theirs = plan(capture(writer, (torch.randn(1, PREFIX, HIDDEN),)))
    graph = capture(reader, (torch.randn(1, NEW, HIDDEN),))
    with pytest.raises(ValueError, match=r"plan\(graph, caches="):
        Session(plan(graph), caches=Session(theirs))
    short = capture(Reader(inputs=False, length=64).eval(), (torch.randn(1, NEW, HIDDEN),))
    with pytest.raises(ValueError, match=r"keys is \[1, 2, 130, 32\] in the other plan"):
        plan(short, caches=theirs)
    apart = capture(nn.Linear(HIDDEN, 8).eval(), (torch.randn(2, HIDDEN),))
    with pytest.raises(ValueError, match="no input and no buffer"):
        plan(apart, caches=theirs)
    with pytest.raises(ValueError, match="share nothing"):
        Session(plan(apart), caches=Session(theirs))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("how", ["slice", "copy"])
def test_a_cache_written_whole_stays_off_the_host(how):
    """Every place written at once: exported as a ``copy`` into the cache, or
    as the new value itself."""

    class Whole(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = nn.Linear(HIDDEN, KV * D)

        def forward(self, x: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
            new = heads(self.k(x))
            if how == "slice":
                cache[:, :, : x.shape[1]] = new
            else:
                cache.copy_(new)
            return x * 2.0

    torch.manual_seed(0)
    model, x, cache = Whole().eval(), torch.randn(1, 9, HIDDEN), torch.zeros(1, KV, 9, D)
    covered = plan(capture(model, (x, cache)))
    assert covered.host_ops == []
    session = Session(covered)
    assert session.run([x, cache]).passed
    with torch.no_grad():
        want = heads(model.double().k(x.double()))
    np.testing.assert_allclose(session.state("cache").double(), want, rtol=1e-4, atol=1e-5)


# --- more than two sessions, and what a session refuses -------------------------------


class Keeper(nn.Module):
    """Reads the prefix's keys and keeps a cache of its own, ``extra``."""

    def __init__(self) -> None:
        super().__init__()
        self.k = nn.Linear(HIDDEN, KV * D)
        self.register_buffer("keys", torch.ones(1, KV, PREFIX, D))
        self.register_buffer("extra", torch.zeros(1, KV, NEW, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.extra[:, :, : x.shape[1]] = heads(self.k(x))
        return self.extra * 1.0 + self.keys[:, :, :NEW]


class Unwritten(nn.Module):
    """Has a buffer of the same name, ``extra``, which it takes as its own."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("keys", torch.ones(1, KV, PREFIX, D))
        self.register_buffer("extra", torch.zeros(1, KV, NEW, D))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return y + self.keys[:, :, :NEW] + self.extra


@pytest.mark.parametrize("first", ["writer", "reader"])
def test_a_plan_is_refused_beside_a_cache_it_reads_as_its_own(first):
    """Both plans were made for the prefix's caches, neither for the other's:
    one would go on reading its constant while the other writes the cache."""
    prefix = plan(capture(Writer().eval(), (torch.randn(1, PREFIX, HIDDEN),)))
    keeper = plan(capture(Keeper().eval(), (torch.randn(1, NEW, HIDDEN),)), caches=prefix)
    reader = plan(capture(Unwritten().eval(), (torch.randn(1, KV, NEW, D),)), caches=prefix)
    one, two = (keeper, reader) if first == "writer" else (reader, keeper)
    session = Session(one, caches=Session(prefix))
    with pytest.raises(ValueError, match=r"\['extra'\] as its own.*plan\(graph, caches="):
        Session(two, caches=session)


class Expert(nn.Module):
    """Attends over the prefix's K and V; keeps its own K under ``own``."""

    def __init__(self, own: str) -> None:
        super().__init__()
        self.own = own
        self.q, self.k = (nn.Linear(HIDDEN, KV * D) for _ in range(2))
        self.register_buffer("keys", torch.ones(1, KV, PREFIX, D))
        self.register_buffer("values", torch.ones(1, KV, PREFIX, D))
        self.register_buffer(own, torch.zeros(1, KV, NEW, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.get_buffer(self.own)[:, :, : x.shape[1]] = heads(self.k(x))
        a = F.scaled_dot_product_attention(heads(self.q(x)), self.keys, self.values)
        return a.transpose(1, 2).reshape(1, -1, KV * D)


def _expert(own: str, seed: int, beside) -> tuple[Expert, object]:
    torch.manual_seed(seed)
    model = Expert(own).eval()
    return model, plan(capture(model, (torch.randn(1, NEW, HIDDEN),)), caches=beside)


def _check_expert(session: Session, model: Expert, writer: Writer) -> None:
    """One call against torch, with the prefix's caches as ``writer`` has them."""
    y = torch.randn(1, NEW, HIDDEN)
    run = session.run([y])
    assert run.passed, [(s.kernel, s.detail) for s in run.steps if not s.passed]
    model = model.double()
    for name in ("keys", "values"):
        model.get_buffer(name).copy_(writer.get_buffer(name))
    with torch.no_grad():
        want = model(y.double())
    np.testing.assert_allclose(run.outputs[0], want.numpy(), atol=2e-5)
    np.testing.assert_allclose(
        session.state(model.own).numpy(), model.get_buffer(model.own).numpy(), atol=2e-5
    )


def test_two_experts_on_one_prefix():
    torch.manual_seed(3)
    writer = Writer().eval()
    prefix_plan = plan(capture(writer, (torch.randn(1, PREFIX, HIDDEN),)))
    one, first = _expert("own_one", 4, prefix_plan)
    two, apart = _expert("own_two", 5, prefix_plan)
    prefix = Session(prefix_plan)
    a = Session(first, caches=prefix)
    # both own caches would be in the rows below the prefix's: refused
    with pytest.raises(ValueError, match="take the same rows"):
        Session(apart, caches=a)
    two, second = _expert("own_two", 5, first)
    b = Session(second, caches=a)
    writer = writer.double()
    for _ in range(2):  # a new prefix, then each expert in turn
        x = torch.randn(1, PREFIX, HIDDEN)
        assert prefix.run([x]).passed
        with torch.no_grad():
            writer(x.double())
        kept = a.state("keys")
        for session, model in ((a, one), (b, two), (a, one)):
            _check_expert(session, model, writer)
        assert torch.equal(b.state("keys"), kept)


@pytest.mark.parametrize("how", ["does not halt", "raises"])
def test_reset_after_a_call_that_failed_partway(how, monkeypatch):
    """The sessions share the state: all are refused, and all start again."""
    torch.manual_seed(3)
    writer = Writer().eval()
    prefix_plan = plan(capture(writer, (torch.randn(1, PREFIX, HIDDEN),)))
    model, expert_plan = _expert("own_one", 4, prefix_plan)
    prefix = Session(prefix_plan)
    expert = Session(expert_plan, caches=prefix)
    x = torch.randn(1, PREFIX, HIDDEN)
    assert prefix.run([x]).passed
    with monkeypatch.context() as broken:
        if how == "does not halt":
            broken.setattr(execute_module, "cycle_limit", lambda step: 1)
            assert not expert.run([torch.randn(1, NEW, HIDDEN)]).passed
        else:

            def stop(executor, step):
                if executor.wrote_cache:
                    raise RuntimeError("stopped")
                return []

            broken.setattr(execute_module._Executor, "moved", stop)
            with pytest.raises(RuntimeError, match="stopped"):
                expert.run([torch.randn(1, NEW, HIDDEN)])
    for session, given in ((expert, torch.randn(1, NEW, HIDDEN)), (prefix, x)):
        with pytest.raises(ValueError, match="ended before its last step"):
            session.run([given])
    prefix.reset()
    assert not expert.state("keys").any()
    assert not expert.state("own_one").any()
    # the expert first: the prefix's caches are as capture had them
    _check_expert(expert, model, Writer().double())
    assert prefix.run([x]).passed
    writer = writer.double()
    with torch.no_grad():
        writer(x.double())
    _check_expert(expert, model, writer)


def test_a_call_refused_before_a_cache_is_written_changes_nothing():
    """A NaN the first step refuses: the prefix stays, and the next call is
    as if that one had not been made."""
    model = decoder(12)
    x = torch.randn(1, 3, HIDDEN)
    session = Session(plan(capture(model, (x[:, :1], torch.arange(1)))))
    outputs = [session.run([x[:, :1], torch.tensor([0])]).outputs[0]]
    held = session.state("keys")
    nan = torch.full((1, 1, HIDDEN), float("nan"))
    for _ in range(2):
        with pytest.raises(ValueError, match="not finite"):
            session.run([nan, torch.tensor([1])])
        assert torch.equal(session.state("keys"), held)
    for i in (1, 2):
        run = session.run([x[:, i : i + 1], torch.tensor([i])])
        assert run.passed, [s.detail for s in run.steps if not s.passed]
        outputs.append(run.outputs[0])
    np.testing.assert_allclose(np.concatenate(outputs, axis=1), whole(model, x), atol=2e-5)


class Given(nn.Module):
    """A cache the caller gives, read by an attention."""

    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(64, 64)

    def forward(self, x, keys, at):
        q = self.q(x).view(1, 1, 2, 32).transpose(1, 2)
        keys.index_copy_(2, at, q)
        return F.scaled_dot_product_attention(q, keys, keys)


def test_a_refused_cache_is_not_what_reset_returns_to():
    torch.manual_seed(0)
    x, at = torch.randn(1, 1, 64), torch.tensor([0])
    keys = torch.randn(1, 2, 8, 32)
    bad = keys.clone()
    bad[0, 0, 3, 3] = float("nan")
    session = Session(plan(capture(Given().eval(), (x, keys, at))))
    with pytest.raises(ValueError, match="finite"):
        session.run([x, bad, at])
    with pytest.raises(ValueError, match="no call has given it yet"):
        session.run([x, None, at])
    assert session.run([x, keys, at]).passed
    held = session.state("keys")
    for given, cache in ((x, bad), (x * float("nan"), 2 * keys)):  # a replacement, refused
        with pytest.raises(ValueError, match="finite"):
            session.run([given, cache, at])
        assert torch.equal(session.state("keys"), held)
    assert session.run([x, None, at]).passed
    session.reset()
    assert torch.equal(session.state("keys"), keys.double().to(keys.dtype))


class ReturnsWhatItHolds(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.ones(4))
        self.a = nn.Linear(8, 8)

    def forward(self, x):
        return self.a(x.float()), self.w, x.view(8, 4)


def test_an_output_is_the_callers_own():
    """Neither the plan's constant nor the caller's input changes with it."""
    x = torch.randn(4, 8, dtype=torch.float64)
    given = x.clone()
    covered = plan(capture(ReturnsWhatItHolds().eval(), (x,)))
    for output in execute(covered, [x]).outputs:
        output[:] = 9
    assert torch.equal(x, given)
    np.testing.assert_array_equal(execute(covered, [x]).outputs[1], np.ones(4))


class Masked(nn.Module):
    """A bool mask and an integer position, each of which a session checks."""

    def forward(self, x, mask, at, keys):
        keys.index_copy_(2, at, x)
        return keys * (mask & mask)


@pytest.mark.parametrize(
    ("name", "given"),
    [("mask", torch.tensor([2])), ("at", torch.tensor([True])), ("x", torch.tensor([True]))],
    ids=["int-for-mask", "bool-for-position", "bool-for-float"],
)
def test_a_bool_and_a_number_are_not_given_for_each_other(name, given):
    example = {
        "x": torch.randn(1, KV, 1, D),
        "mask": torch.ones(12, 1, dtype=torch.bool).view(1, 1, 12, 1),
        "at": torch.arange(1),
        "keys": torch.randn(1, KV, 12, D),
    }
    session = Session(plan(capture(Masked().eval(), tuple(example.values()))))
    assert session.run(list(example.values())).passed
    before = session.state("keys")
    wrong = given.expand(example[name].shape).clone()
    with pytest.raises(ValueError, match=f"input {name} is"):
        session.run(list((example | {name: wrong, "keys": None}).values()))
    assert torch.equal(session.state("keys"), before)
