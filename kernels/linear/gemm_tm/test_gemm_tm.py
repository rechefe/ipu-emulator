"""gemm_tm outputs a broken kernel could not produce, its cycle model, the
one-binary rule, the VE / AGG split and the host packing helpers.

The golden comparison alone would pass a kernel whose output matches a
reference that is trivial on the data; the guard fails an output that is
constant, the seed alone, missing the activation, the residual, the gate or a
part of the sum (the first / the last input feature). The cycle test pins
every case's count to the header's formula, so a pipeline regression (a bubble
per MAC, a lost prefetch) fails even when the values are right; the table test
holds every SmolVLA linear at its real token count to a utilisation floor.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"gemm_tm_{name}", Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pack = _load("pack")


def _tiles(n):
    return -(-n // LANES)


def _silu(v):
    return v / (1.0 + np.exp(-v))


def _gelu_tanh(v):
    return 0.5 * v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * v**3)))


def _gelu(v):
    from math import erf

    return 0.5 * v * (1.0 + np.vectorize(erf)(v / np.sqrt(2.0)))


ACTS = {
    0: lambda v: v,
    1: _silu,
    2: _gelu_tanh,
    3: lambda v: np.maximum(v, 0.0),
    4: _gelu,
    5: lambda v: np.clip(v, 0.0, 6.0),
    6: lambda v: np.where(v > 0.0, v, np.expm1(np.minimum(v, 0.0))),
    7: np.tanh,
}
GATES = {0: _silu, 1: _gelu_tanh, 2: _gelu, 3: ACTS[3]}


# --- the cycle model ----------------------------------------------------------------------


def agg_of(inp, out, agg_last=-1):
    """The kernel's derived agg: the last output tile by AGG when that is cheaper."""
    if agg_last >= 0:
        return agg_last
    r = out - LANES * (_tiles(out) - 1)
    return int(inp + 1 - _tiles(inp) * r > 0)


def expected_cycles(p):
    """The header's count (gemm_tm.asm, CYCLES)."""
    tokens = p.get("batch", 1) * p["tokens"]
    inp, out = p["in_features"], p["out_features"]
    ct_in, ct_out = _tiles(inp), _tiles(out)
    rows = tokens * ct_in
    pre = 3 * (rows + 1) if p["gated"] else 0
    if p["gated"] and p.get("gate_act", 0):
        pre += 4 + p["gate_act"]  # the silu copy's first word, gsel, B dispatch
    if p["cm_out"]:
        return pre + cm_cycles(p)
    agg = agg_of(inp, out, p["agg_last"])
    n_ve = ct_out - agg
    r = out - LANES * n_ve
    s = int(p["has_bias"]) + int(p["has_residual"])
    aw = 2 if s == 2 else 1
    token = 2 + n_ve * (inp + ct_in + s) + (aw + ct_in * (r + 1) if agg else 1)
    return 9 + pre + p["act_out"] + tokens * token


def cmr_of(p):
    """The derived cmr: cm_out at one token by the token-major row when it is
    cheaper (or cm_row forces it), T <= 255 key tiles."""
    if p.get("batch", 1) * p["tokens"] != 1 or _tiles(p.get("cache_keys") or p["tokens"]) > 255:
        return 0
    if p.get("cm_row", -1) >= 0:
        return p["cm_row"]
    inp, out = p["in_features"], p["out_features"]
    ct_in, ct_out = _tiles(inp), _tiles(out)
    return int(out * (2 * ct_in - 1) + 2 - ct_out * (inp + ct_in + 1) > 0)


def cm_cycles(p):
    """cm_out without the gated pass: start, dispatch, per key tile the window
    touches 6 + [first] + [last] + out (ct_in (nt + 1) + 1 + c0) words (c0 =
    the seed row's load: bias or cache), the end. cmr (one token by the row):
    15 + c0 + ct_out (in + ct_in + 1) + 2 out: per output tile the VE walk,
    TE and the tail, two words an output, one clamp word. batch > 1: 9 +
    sel once and the walk a batch, one word less a tile (no window's first
    tile to branch on), [first] + [last] (2) and 2 to step to the next."""
    out, ct_in = p["out_features"], _tiles(p["in_features"])
    tokens, s = p["tokens"], p.get("key_offset", 0) % LANES
    sel = 1 if p["has_bias"] else (2 if p.get("cache_write") else 0)
    c0 = int(sel > 0)
    if cmr_of(p):
        return 15 + c0 + _tiles(out) * (p["in_features"] + ct_in + 1) + 2 * out
    n_kw = _tiles(s + tokens)
    body, t = 0, 0
    for w in range(n_kw):
        nt = min(LANES - (s if w == 0 else 0), tokens - t)
        t += nt
        body += 6 + out * (ct_in * (nt + 1) + 1 + c0)
    batch = p.get("batch", 1)
    return 11 + sel + body if batch == 1 else 9 + sel + batch * (body - n_kw + 4)


def floor_cycles(p):
    """MACs / 128: the speed of light."""
    return p["tokens"] * p["in_features"] * p["out_features"] / LANES


def _params(**kw):
    base = dict(has_bias=False, has_residual=False, act_out=0, gated=False, cm_out=False)
    base.update(cache_write=False, cache_keys=0, key_offset=0, gate_act=0)
    base.update(agg_last=-1, cm_row=-1, pitched=False, out_pitch=0)
    base.update(kw)
    return base


#: Every SmolVLA linear (LAYERS.md) at its real token count: (name, calls per
#: action chunk, params). Prefix linears run once a chunk (SigLIP and the
#: connector x 3 cameras), the expert's 10 times (one per flow step), the
#: cross-attn K/V projections hoisted out of the step loop (once a chunk).
SMOLVLA = [
    (
        "SigLIP q/k/v_proj 768->768 +b",
        3 * 12 * 3,
        _params(tokens=1024, in_features=768, out_features=768, has_bias=True),
    ),
    (
        "SigLIP out_proj 768->768 +b+res",
        3 * 12,
        _params(tokens=1024, in_features=768, out_features=768, has_bias=True, has_residual=True),
    ),
    (
        "SigLIP fc1 768->3072 +b gelu_tanh",
        3 * 12,
        _params(tokens=1024, in_features=768, out_features=3072, has_bias=True, act_out=2),
    ),
    (
        "SigLIP fc2 3072->768 +b+res",
        3 * 12,
        _params(tokens=1024, in_features=3072, out_features=768, has_bias=True, has_residual=True),
    ),
    ("connector 12288->960", 3, _params(tokens=64, in_features=12288, out_features=960)),
    ("VLM q_proj 960->960", 16, _params(tokens=241, in_features=960, out_features=960)),
    ("VLM k/v_proj 960->320", 32, _params(tokens=241, in_features=960, out_features=320)),
    ("VLM q|k|v fused 960->1600", 16, _params(tokens=241, in_features=960, out_features=1600)),
    (
        "VLM o_proj 960->960 +res",
        16,
        _params(tokens=241, in_features=960, out_features=960, has_residual=True),
    ),
    ("VLM gate|up fused 960->5120", 16, _params(tokens=241, in_features=960, out_features=5120)),
    (
        "VLM down_proj 2560->960 gated +res",
        16,
        _params(tokens=241, in_features=2560, out_features=960, gated=True, has_residual=True),
    ),
    (
        "state_proj 32->960 +b",
        1,
        _params(tokens=1, in_features=32, out_features=960, has_bias=True),
    ),
    (
        "action_in_proj 32->720 +b",
        10,
        _params(tokens=50, in_features=32, out_features=720, has_bias=True),
    ),
    (
        "action_time_mlp_in 1440->720 +b silu",
        10,
        _params(tokens=50, in_features=1440, out_features=720, has_bias=True, act_out=1),
    ),
    (
        "action_time_mlp_out 720->720 +b",
        10,
        _params(tokens=50, in_features=720, out_features=720, has_bias=True),
    ),
    ("expert q_proj 720->960", 160, _params(tokens=50, in_features=720, out_features=960)),
    ("expert self k/v_proj 720->320", 160, _params(tokens=50, in_features=720, out_features=320)),
    (
        "expert self q|k|v fused 720->1600",
        80,
        _params(tokens=50, in_features=720, out_features=1600),
    ),
    (
        "expert cross k/v_proj 320->320 (hoisted)",
        16,
        _params(tokens=241, in_features=320, out_features=320),
    ),
    (
        "expert o_proj 960->720 +res",
        160,
        _params(tokens=50, in_features=960, out_features=720, has_residual=True),
    ),
    ("expert gate|up fused 720->4096", 160, _params(tokens=50, in_features=720, out_features=4096)),
    (
        "expert down_proj 2048->720 gated +res",
        160,
        _params(tokens=50, in_features=2048, out_features=720, gated=True, has_residual=True),
    ),
    (
        "action_out_proj 720->32 +b",
        10,
        _params(tokens=50, in_features=720, out_features=32, has_bias=True),
    ),
    (
        "VLM k/v_proj 960->320 cm_out",
        32,
        _params(tokens=241, in_features=960, out_features=320, cm_out=True),
    ),
    (
        "expert self k/v 720->320 cm_out",
        160,
        _params(tokens=50, in_features=720, out_features=320, cm_out=True),
    ),
    (
        "expert cross k/v 320->320 cm_out",
        16,
        _params(tokens=241, in_features=320, out_features=320, cm_out=True),
    ),
]


#: One SmolVLA action chunk's projections as the model mapping routes them
#: (tools/pai_mapping smolvla.py): one entry a projection, no alternatives.
#: SigLIP and the connector per camera (3), the prefix per layer (16), the
#: cross K / V over the prefix once a cross layer (8, hoisted), the expert
#: per layer and flow step (16 x 10), its self K / V appended to the prefix
#: cache at keys 241 .. 290 (8 x 10 self layers), the action MLPs per step.
SMOLVLA_CHUNK = [
    (
        "SigLIP patch embed +b +pos",
        3,
        _params(tokens=1024, in_features=768, out_features=768, has_bias=True, has_residual=True),
    ),
    (
        "SigLIP q_proj +b",
        36,
        _params(tokens=1024, in_features=768, out_features=768, has_bias=True),
    ),
    (
        # no bias on purpose: pack.fold_kv_bias moves V's into out_proj, K's cancels in the softmax
        "SigLIP k_proj, v_proj K^T / V^T (bias folded)",
        72,
        _params(tokens=1024, in_features=768, out_features=768, cm_out=True),
    ),
    (
        "SigLIP out_proj +b +res",
        36,
        _params(tokens=1024, in_features=768, out_features=768, has_bias=True, has_residual=True),
    ),
    (
        "SigLIP fc1 +b gelu_tanh",
        36,
        _params(tokens=1024, in_features=768, out_features=3072, has_bias=True, act_out=2),
    ),
    (
        "SigLIP fc2 +b +res",
        36,
        _params(tokens=1024, in_features=3072, out_features=768, has_bias=True, has_residual=True),
    ),
    ("connector", 3, _params(tokens=64, in_features=12288, out_features=960)),
    ("VLM q_proj", 16, _params(tokens=241, in_features=960, out_features=960)),
    (
        "VLM k_proj, v_proj K^T / V^T",
        32,
        _params(tokens=241, in_features=960, out_features=320, cm_out=True),
    ),
    (
        "VLM o_proj +res",
        16,
        _params(tokens=241, in_features=960, out_features=960, has_residual=True),
    ),
    ("VLM gate|up", 16, _params(tokens=241, in_features=960, out_features=5120)),
    (
        "VLM down gated +res",
        16,
        _params(tokens=241, in_features=2560, out_features=960, gated=True, has_residual=True),
    ),
    (
        "expert cross k, v K^T / V^T",
        16,
        _params(tokens=241, in_features=320, out_features=320, cm_out=True),
    ),
    ("expert q_proj", 160, _params(tokens=50, in_features=720, out_features=960)),
    (
        "expert self k, v into the cache",
        160,
        _params(
            tokens=50,
            in_features=720,
            out_features=320,
            cm_out=True,
            cache_write=True,
            cache_keys=291,
            key_offset=241,
        ),
    ),
    (
        "expert o_proj +res",
        160,
        _params(tokens=50, in_features=960, out_features=720, has_residual=True),
    ),
    ("expert gate|up", 160, _params(tokens=50, in_features=720, out_features=4096)),
    (
        "expert down gated +res",
        160,
        _params(tokens=50, in_features=2048, out_features=720, gated=True, has_residual=True),
    ),
    ("action_in_proj +b", 10, _params(tokens=50, in_features=32, out_features=720, has_bias=True)),
    (
        "action_time_mlp_in +b silu",
        10,
        _params(tokens=50, in_features=1440, out_features=720, has_bias=True, act_out=1),
    ),
    (
        "action_time_mlp_out +b",
        10,
        _params(tokens=50, in_features=720, out_features=720, has_bias=True),
    ),
    ("action_out_proj +b", 10, _params(tokens=50, in_features=720, out_features=32, has_bias=True)),
]


#: Gemma-2B (pi0 / pi0.5 / PaliGemma, GeGLU hidden 2048, intermediate 16384)
#: past the old 16384-out bound, one call each, at the prefix (816) and the
#: expert-suffix (51) token counts, and OpenVLA's Llama-2-7B gate|up:
#: (name, params, the formula's exact cycles). The emulator runs the shapes
#: reduced (cases wide_out, gemma_down_wide_gu); these come from the formula.
WIDE = [
    (
        "Gemma-2B gate|up 2048->32768, 816 tokens",
        _params(tokens=816, in_features=2048, out_features=32768),
        431_163_801,
    ),
    (
        "Gemma-2B gate|up 2048->32768, 51 tokens",
        _params(tokens=51, in_features=2048, out_features=32768),
        26_947_746,
    ),
    (
        "Gemma-2B down 16384->2048 gated gelu_tanh +res, 816 tokens",
        _params(
            tokens=816,
            in_features=16384,
            out_features=2048,
            gated=True,
            gate_act=1,
            has_residual=True,
        ),
        215_908_721,
    ),
    (
        "Gemma-2B down 16384->2048 gated gelu_tanh +res, 51 tokens",
        _params(
            tokens=51,
            in_features=16384,
            out_features=2048,
            gated=True,
            gate_act=1,
            has_residual=True,
        ),
        13_494_311,
    ),
    (
        "Llama-2-7B gate|up 4096->22016, 256 tokens",
        _params(tokens=256, in_features=4096, out_features=22016),
        181_764_873,
    ),
]


#: OpenVLA's Llama-2-7B decode K / V append (one token, key 283 of 284, the
#: KV cache written in place): cm_out by the row vs the per-key-tile walk.
DECODE_KV = _params(
    tokens=1,
    in_features=4096,
    out_features=4096,
    cm_out=True,
    cache_write=True,
    cache_keys=284,
    key_offset=283,
)


def test_decode_kv_append_costs_about_the_token_major_row():
    old = cm_cycles(dict(DECODE_KV, cm_row=0))
    new = expected_cycles(DECODE_KV)
    q_proj = expected_cycles(_params(tokens=1, in_features=4096, out_features=4096))
    assert (old, new, q_proj) == (270_355, 140_336, 132_108), (old, new, q_proj)


def smolvla_table():
    """(name, cycles, floor, utilisation) per SmolVLA linear, from the pinned formula."""
    rows = []
    for name, _calls, p in SMOLVLA:
        cycles, floor = expected_cycles(p), floor_cycles(p)
        rows.append((name, cycles, floor, floor / cycles))
    return rows


# --- tests --------------------------------------------------------------------------------


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        want = expected_cycles(_plan(kernel, case).params)
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    """One program without batches, one with: a batch count is a register's."""
    caches = {False: AssemblyCache(), True: AssemblyCache()}
    for plan in (_plan(kernel, case) for case in cases):
        assemble(plan, caches[plan.params["batch"] > 1])
    assert {b: c.assembled for b, c in caches.items()} == {False: 1, True: 1}


@pytest.mark.parametrize("tokens", [1, 64, 130])
@pytest.mark.parametrize("has_bias", [False, True])
def test_batches_are_calls_of_their_own(kernel, tokens, has_bias):
    """yc of a call over 3 stacked batches is, bit for bit, the K^T of a call
    a batch (the key-tile walk) on its own rows, one after another."""
    batch, inp, out = 3, 130, 5
    rng = np.random.default_rng(4)
    x = rng.uniform(-2, 2, (batch, tokens, inp)).astype(np.float32)
    weights = {"w": rng.uniform(-0.1, 0.1, (out, inp)).astype(np.float32)}
    if has_bias:
        weights["b"] = rng.uniform(-0.1, 0.1, out).astype(np.float32)
    params = _params(tokens=tokens, in_features=inp, out_features=out, cm_out=True)
    params |= {"has_bias": has_bias, "cm_row": 0}

    def kt(x, **more):
        step = Chain(FP32).run(kernel, params | more, {"x": x, **weights}, check=True)
        assert step.result.passed, step.result.describe()
        return np.asarray(step.result.outputs["yc"])

    stacked = kt(x.reshape(-1, inp), batch=batch)
    np.testing.assert_array_equal(stacked, np.concatenate([kt(x[b]) for b in range(batch)]))
    assert np.abs(stacked).max() > 0.1


@pytest.mark.parametrize("window", [{"cache_keys": 40}, {"cache_keys": 40, "key_offset": 7}])
def test_batches_into_a_key_window_are_refused(kernel, window):
    params = _params(tokens=20, in_features=8, out_features=4, cm_out=True) | window
    plan_case(kernel, params, FP32)
    with pytest.raises(PlanError, match="kmask"):
        plan_case(kernel, params | {"batch": 2}, FP32)


def test_the_derived_split_matches_the_cost_model(kernel, cases):
    """agg = 1 exactly when an AGG last tile beats a VE one (the formula picks)."""
    for case in cases:
        plan = _plan(kernel, case)
        p = plan.params
        assert plan.derived["agg"] == agg_of(p["in_features"], p["out_features"], p["agg_last"])
        if p["agg_last"] == -1 and not p["cm_out"]:
            other = dict(p, agg_last=1 - plan.derived["agg"])
            assert expected_cycles(p) <= expected_cycles(other), case.name


def test_every_smolvla_linear_runs_near_the_speed_of_light():
    """Utilisation = MACs / (128 cycles) at the real token counts: >= 97% for
    the token-major projections but the two narrow ones (320 in: the input
    padding of 320 = 2.5 tiles bounds its AGG tile; 32 out: AGG only, 720 in
    = 5.6 tiles) and the 32-in ones (one input tile, a seed and a TE a tile)."""
    floors = {"cm_out": 0.82, "cross k/v_proj 320": 0.94, "->32 ": 0.89, " 32->": 0.84}
    for name, cycles, floor, util in smolvla_table():
        need = next((v for k, v in floors.items() if k in name), 0.97)
        assert util >= need, (name, cycles, floor, util)


def test_siglip_kv_cm_out_is_past_the_run_limit():
    """SigLIP's k / v 768 -> 768 + bias into K^T / V^T at 1024 tokens: too
    long for the harness's 1M-cycle run limit, so no case runs it; the cases
    cm and cm_bias hold the cm_out formula to the emulator at 1 .. 300 tokens."""
    p = _params(tokens=1024, in_features=768, out_features=768, has_bias=True, cm_out=True)
    assert expected_cycles(p) == 4_767_804
    assert expected_cycles(p) > 1_000_000
    assert floor_cycles(p) / expected_cycles(p) > 0.98


def test_a_smolvla_chunks_projections_total():
    """SMOLVLA_CHUNK, by the pinned formula: 2.783 G cycles against 2.753 G
    of MACs / 128, 98.9%."""
    cycles = sum(calls * expected_cycles(p) for _, calls, p in SMOLVLA_CHUNK)
    floor = sum(calls * floor_cycles(p) for _, calls, p in SMOLVLA_CHUNK)
    assert (cycles, floor) == (2_783_068_872, 2_753_042_840), (cycles, floor)
    assert 0.989 < floor / cycles < 0.990


def test_gemma_widths_plan_in_one_call_at_the_pinned_cycles(kernel):
    """out up to 65536 binds in one call (no CR half holds out_features), the
    gated down_proj reads Gemma's 2 x 16384 gu, and each runs >= 99% of SOL."""
    for name, p, cycles in WIDE:
        plan = plan_case(kernel, p, FP32)
        assert expected_cycles(plan.params) == cycles, (name, expected_cycles(plan.params))
        assert floor_cycles(p) / cycles >= 0.99, name
    edge = plan_case(kernel, _params(tokens=1, in_features=2, out_features=65536), FP32)
    assert edge.derived["ct_out"] == 512


def check_not_degenerate(actual, want, alternatives):
    """Raise AssertionError unless ``actual`` is ``want`` and none of the
    plausible wrong results."""
    if not actual.std() > 0.02:
        raise AssertionError("output is (near) constant -- degenerate result")
    near = {"rtol": 1e-4, "atol": 1e-4}
    for label, other in alternatives.items():
        if np.allclose(actual, other, **near):
            raise AssertionError(f"output matches the wrong result: {label}")
    np.testing.assert_allclose(actual, want, **near)


def _model(ins, p):
    """float64 gemm_tm: (y, dict of wrong results)."""
    w = np.asarray(ins["w"], np.float64)
    inp = p["in_features"]
    if p["gated"]:
        g, u = pack.split_gu(ins["gu"], inp)
        gate = GATES[p["gate_act"]]
        a, wrong_a = gate(g) * u, {"no gate": u, "gate only": gate(g)}
        if p["gate_act"]:
            wrong_a["silu gate"] = _silu(g) * u
    else:
        a, wrong_a = np.asarray(ins["x"], np.float64), {}
    b = np.asarray(ins["b"], np.float64) if p["has_bias"] else 0.0
    r = np.asarray(ins["r"], np.float64) if p["has_residual"] else 0.0
    act = ACTS[p["act_out"]]

    def y(a_=a, w_=w, b_=b, r_=r, act_=act):
        return act_(a_ @ w_.T + b_ + r_)

    wrong = {"seed only": act(np.broadcast_to(b + r, (a.shape[0], w.shape[0])))}
    if p["act_out"]:
        wrong["no act_out"] = y(act_=ACTS[0])
    if p["has_residual"]:
        wrong["no residual"] = y(r_=0.0)
    if p["has_bias"]:
        wrong["no bias"] = y(b_=0.0)
    for label, other in wrong_a.items():
        wrong[label] = y(a_=other)
    for label, keep in (
        ("no last feature", slice(0, inp - 1)),
        ("no first feature", slice(1, inp)),
    ):
        part = np.zeros_like(w)
        part[:, keep] = w[:, keep]
        wrong[label] = y(w_=part)
    return y(), wrong


@pytest.mark.parametrize(
    "name",
    [
        "default",
        "vlm_down",
        "time_mlp_in",
        "siglip_fc1",
        "siglip_fc2",
        "seeds_acts[has_bias=true,has_residual=true,act_out=1]",
        "gated_small[has_bias=true,has_residual=false]",
        "geglu[gate_act=1]",
        "geglu[gate_act=2]",
        "seeds_acts[has_bias=true,has_residual=false,act_out=4]",
        "seeds_acts[has_bias=false,has_residual=true,act_out=5]",
        "suffix[in_features=720,out_features=32]",
        "elu_tanh[has_residual=true,act_out=6,agg_last=1]",
        "elu_tanh[has_residual=false,act_out=7,agg_last=0]",
        "wide_out[out_features=32768]",
    ],
)
def test_the_output_is_not_degenerate(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = _plan(kernel, case)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    want, wrong = _model(inputs_for(case, plan).tensors, plan.params)
    check_not_degenerate(np.asarray(result.outputs["y"]), want, wrong)


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    (case,) = [c for c in cases if c.name == "vlm_down"]
    plan = _plan(kernel, case)
    want, wrong = _model(inputs_for(case, plan).tensors, plan.params)
    check_not_degenerate(want, want, wrong)
    for bad in [np.full_like(want, 0.3), *wrong.values()]:
        with pytest.raises(AssertionError):
            check_not_degenerate(bad, want, wrong)


def test_both_paths_run_every_seed_and_activation(kernel, cases):
    """seeds_acts (VE + AGG) and seeds_ve (VE only) cover the 16 bodies on
    both sides of the split (each golden-checked by its generated test)."""
    seen = set()
    for case in cases:
        p = _plan(kernel, case).params
        seen.add(
            (
                p["has_bias"],
                p["has_residual"],
                p["act_out"],
                agg_of(p["in_features"], p["out_features"], p["agg_last"]),
            )
        )
    for hb in (False, True):
        for hr in (False, True):
            assert all((hb, hr, a, 1) in seen for a in range(6)), (hb, hr)
            assert all((hb, hr, a, 0) in seen for a in (0, 3)), (hb, hr)


def test_the_channel_major_output_is_y_transposed(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "cm_kv"]
    plan = _plan(kernel, case)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    want, wrong = _model(inputs_for(case, plan).tensors, plan.params)
    check_not_degenerate(np.asarray(result.outputs["yc"]).T, want, wrong)


def test_the_weight_pack_round_trips():
    class Plan:
        def __init__(self, cm, agg):
            self.params, self.derived = {"cm_out": cm}, {"agg": agg}

    rng = np.random.default_rng(0)
    for out, inp in ((1, 2), (129, 3), (160, 129), (320, 960), (32, 720)):
        w = rng.standard_normal((out, inp))
        for plan in (Plan(False, 0), Plan(False, 1), Plan(True, 0)):
            rows = pack.gemm_weights.to_rows(w, plan)
            assert rows.shape == (pack.gemm_weights.rows(w.shape, plan), LANES)
            np.testing.assert_array_equal(pack.gemm_weights.from_rows(rows, plan, w.shape), w)
        n_ve, r = pack.split(out, inp, 1)
        o, i = out - 1, inp - 1  # the AGG tile: row n_ve * in + it * r + o', lane i % 128
        assert (
            pack.gemm_weights.to_rows(w, Plan(False, 1))[
                n_ve * inp + (i // LANES) * r + o - LANES * n_ve, i % LANES
            ]
            == w[o, i]
        )


def test_concat_linears_slices_are_the_separate_linears():
    """q | k | v as one call: every head of each linear is one half row of the
    fused y (head_slots), equal to the separate linear's head."""
    rng = np.random.default_rng(1)
    inp, outs, hd = 960, (960, 320, 320), 64
    ws = [rng.uniform(-0.03, 0.03, (o, inp)) for o in outs]
    x = rng.uniform(-2, 2, (3, inp))
    for align, total in ((1, 1600), (128, 1728)):
        w, b, spans = pack.concat_linears(ws, align=align)
        assert w.shape == (total, inp) and b is None
        ct = _tiles(total)
        y = np.zeros((3, ct * LANES))
        y[:, :total] = x @ w.T
        rows = y.reshape(3, ct, LANES)  # y's row block per token
        for wk, span in zip(ws, spans, strict=True):
            ref = x @ wk.T
            for h, (row, lane) in enumerate(pack.head_slots(span, hd, ct)):
                np.testing.assert_allclose(
                    rows[:, row, lane : lane + hd], ref[:, h * hd : (h + 1) * hd]
                )
    assert pack.concat_linears(ws)[2] == [(0, 960), (960, 320), (1280, 320)]


def test_concat_gate_up_writes_the_gated_layout():
    rng = np.random.default_rng(2)
    inp, inter = 96, 200
    wg, wu = rng.standard_normal((inter, inp)), rng.standard_normal((inter, inp))
    x = rng.standard_normal((4, inp))
    gu = x @ pack.concat_gate_up(wg, wu).T  # the gate/up GEMM's y, [tokens, 256 ct]
    g, u = pack.split_gu(gu, inter)
    np.testing.assert_allclose(g, x @ wg.T)
    np.testing.assert_allclose(u, x @ wu.T)
    assert np.all(gu.reshape(4, 2, 2, LANES)[:, 1, :, inter - LANES :] == 0)  # lanes past inter


def test_folding_the_kv_bias_leaves_attention_unchanged():
    """SigLIP's K / V without bias (cm_out at its cheapest) and fold_kv_bias
    give the same attention output as torch's biased q / k / v / out_proj."""
    rng = np.random.default_rng(3)
    t, d, hd = 9, 128, 64
    x = rng.standard_normal((t, d))
    wq, wk, wv, wo = (rng.uniform(-0.2, 0.2, (d, d)) for _ in range(4))
    bq, bk, bv, bo = (rng.uniform(-0.5, 0.5, d) for _ in range(4))

    def attn(bk_, bv_, bo_):
        q, k, v = x @ wq.T + bq, x @ wk.T + bk_, x @ wv.T + bv_
        out = np.zeros((t, d))
        for h in range(d // hd):
            c = slice(h * hd, (h + 1) * hd)
            s = q[:, c] @ k[:, c].T / np.sqrt(hd)
            p = np.exp(s - s.max(1, keepdims=True))
            out[:, c] = (p / p.sum(1, keepdims=True)) @ v[:, c]
        return out @ wo.T + bo_

    zero = np.zeros(d)
    np.testing.assert_allclose(
        attn(zero, zero, pack.fold_kv_bias(bv, wo, bo)), attn(bk, bv, bo), atol=1e-12
    )
    assert not np.allclose(attn(zero, zero, bo), attn(bk, bv, bo), atol=1e-6)
