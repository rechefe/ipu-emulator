"""Routing of the convolutions (E07-16): the old router tests, on the kernel
tree's registry and ``//kernels:query``.

One query vocabulary per op (``kernels/query_schemas.toml``): ``conv2d`` is
``cin``, ``cout``, ``h_in``, ``w_in``, ``kh``, ``kw``, ``sh``, ``sw``, ``ph``,
``pw``, ``act``, ``residual``, ``x_p64`` and ``y_p64``; ``dwconv2d`` the same
with ``channels``. The pixel-major kernels (``conv2d_tm``, ``dwconv2d_tm``)
and the older channel-major ones (``conv_first_layer``; ``conv_universal`` and
its twins, E07-17; the pointwise and depthwise twins, E07-18;
``conv_universal_wide384`` and the ``depthwise_conv_stride2_*`` kernels,
E07-19; the bias-without-ReLU entries, E07-20; the tiled ``conv1x1``,
``conv3x3_relu``, ``conv3x3_relu_cin1``) all accept a query in it, the older
ones at a higher cost. The templates' kernel-specific ``has_bias`` is no
schema parameter: a query that names it reaches only the kernels that have it,
and picks among their entries.
"""

from __future__ import annotations

import json

import pytest

from ipu_harness import query
from ipu_harness.params import PlanError, check_params, plan_case
from ipu_harness.registry import default_registry
from ipu_isa.formats import ElementFormat

TILED = {"conv1x1", "conv3x3_relu", "conv3x3_relu_cin1"}

FIRST_LAYER = dict(
    cin=3, cout=16, h_in=256, w_in=256, kh=3, kw=3, sh=2, sw=2, ph=1, pw=1, act=1,
)  # fmt: skip


def tiled(k: int, **overrides):
    """A query for a ``k`` x ``k`` tiled kernel (padding k // 2): no ``has_bias``."""
    params = dict(
        cin=3, h_in=3, w_in=8, cout=2, kh=k, kw=k, sh=1, sw=1, ph=k // 2, pw=k // 2,
        act=0 if k == 1 else 1,
    )  # fmt: skip
    return params | overrides


@pytest.fixture(scope="module")
def registry():
    loaded = default_registry()
    assert not loaded.invalid, loaded.invalid
    return loaded


def accepted(registry, op, params):
    """The kernels of ``op`` that accept ``params``, cheapest first."""
    return [v.kernel_name for v in registry.accepting(op, **params)]


def refusal(registry, name, params):
    """Why kernel ``name`` refuses ``params``, or ``None`` when it takes them."""
    kernel = registry.kernel(name)
    missing = [n for n, p in kernel.params.items() if p.query_required and n not in params]
    if missing:
        return f"the query must give {', '.join(missing)}"
    try:
        check_params(kernel, params)
    except PlanError as error:
        return error.reason
    return None


def command(op, params):
    return [op, *(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in params.items())]


def test_the_older_kernels_answer_the_same_query_as_the_pixel_major_ones(registry):
    # One vocabulary: the first layer, and the tiled kernels, are also
    # conv2d_tm's queries; the cheaper pixel-major kernel resolves.
    first = registry.resolve("conv2d", **FIRST_LAYER)
    assert first.kernel_name.startswith("conv2d_tm"), first.reason
    assert "conv_first_layer" in first.alternatives
    tiled3 = registry.resolve("conv2d", **tiled(3))
    assert tiled3.kernel_name.startswith("conv2d_tm"), tiled3.reason
    assert "conv3x3_relu" in tiled3.alternatives


def test_has_bias_is_no_schema_parameter_so_it_reaches_the_older_kernels_only(registry):
    params = tiled(3, has_bias=True)
    del params["act"]
    verdict = registry.resolve("conv2d", **params, act=1)
    assert verdict.kernel_name == "conv_universal_bn_activation", verdict.reason
    assert not TILED & set(verdict.alternatives)
    for name in TILED:
        assert "has_bias" not in registry.kernel(name).params


@pytest.mark.parametrize(
    "params,kernel",
    [
        (tiled(1), "conv1x1"),
        (tiled(1, cin=129, w_in=133), "conv1x1"),
        (tiled(3), "conv3x3_relu"),
        (tiled(3, cin=15), "conv3x3_relu"),
        (tiled(3, cin=1), "conv3x3_relu_cin1"),
        (FIRST_LAYER, "conv_first_layer"),
    ],
)
def test_the_older_kernel_accepts_its_query(registry, params, kernel):
    assert kernel in accepted(registry, "conv2d", params)
    assert registry.kernel(kernel).label == f"//kernels/convolutions/{kernel}"


@pytest.mark.parametrize("h_in", [1025, 2048])
def test_a_tall_1x1_query_without_has_bias_is_conv1x1s_alone(registry, h_in):
    # Taller than conv2d_tm takes: the older kernels are the cheapest, and only
    # conv1x1 answers without has_bias, which is no schema parameter.
    params = tiled(1, cin=4096, cout=4096, h_in=h_in, w_in=16)
    verdict = registry.resolve("conv2d", **params)
    assert verdict.kernel_name == "conv1x1", verdict.reason
    assert "pointwise_conv_unified" in verdict.alternatives
    for has_bias, name in (
        (False, "pointwise_conv_unified"),
        (True, "pointwise_conv_unified_bias"),
    ):
        assert registry.resolve("conv2d", **params, has_bias=has_bias).kernel_name == name


def test_one_input_channel_prefers_the_cin1_kernel_of_the_tiled_ones(registry):
    names = accepted(registry, "conv2d", tiled(3, cin=1))
    assert names.index("conv3x3_relu_cin1") < names.index("conv3x3_relu")


@pytest.mark.parametrize("missing", ["kh", "kw", "sh", "sw", "ph", "pw", "act"])
def test_a_tiled_query_must_name_every_parameter(registry, missing):
    # As the old harness's requires: a parameter left out is refused, not defaulted.
    params = tiled(3, cin=1)
    del params[missing]
    for name in TILED - {"conv1x1"}:
        assert missing in refusal(registry, name, params), name


@pytest.mark.parametrize(
    "name,params,reason",
    [
        ("conv3x3_relu", tiled(3, act=0), "act"),  # a 3x3 tiled kernel always applies ReLU
        ("conv1x1", tiled(1, act=1), "act"),  # ... and the 1x1 one never does
        ("conv3x3_relu", tiled(3, sh=2), "sh"),
        ("conv3x3_relu", tiled(3, ph=0), "ph"),
        ("conv3x3_relu", tiled(5, ph=2, pw=2), "kh"),
        ("conv3x3_relu", tiled(3, cin=0), "cin"),
    ],
)
def test_tiled_refusals(registry, name, params, reason):
    assert reason in refusal(registry, name, params)


@pytest.mark.parametrize("change", [dict(h_in=128), dict(cout=8), dict(sh=1), dict(act=0)])
def test_the_first_layer_kernel_takes_only_its_fixed_shape(registry, change):
    assert refusal(registry, "conv_first_layer", FIRST_LAYER | change) is not None


def test_the_cin1_kernel_takes_one_input_channel_only(registry):
    assert registry.kernel("conv3x3_relu_cin1").params["cin"].choices == (1,)


def test_the_query_tool_gives_the_same_answer_as_resolve(registry, capsys):
    for params in (tiled(1), tiled(3), FIRST_LAYER):
        assert query.main([*command("conv2d", params), "--json"], registry) == 0
        answer = json.loads(capsys.readouterr().out)
        verdict = registry.resolve("conv2d", **params)
        assert (answer["app"], answer["use"]) == (verdict.kernel_name, verdict.label)


# -- the universal 3x3 kernels (E07-17): conv_universal and its bias + ReLU twin


def universal(**overrides):
    """A query for the 3x3 stride-1 same-padding kernels, with ``has_bias``."""
    params = dict(
        cin=3, cout=4, h_in=16, w_in=16, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1, act=0, has_bias=False
    )  # fmt: skip
    return params | overrides


@pytest.mark.parametrize(
    "has_bias,act,kernel",
    [
        (False, 0, "conv_universal"),
        (True, 1, "conv_universal_bn_activation"),
        (False, 1, "conv_universal_bn_activation"),  # a zero bias
        (True, 0, "conv_universal_bias"),  # refused before E07-20
    ],
)
def test_bias_and_relu_choose_the_universal_kernel(registry, has_bias, act, kernel):
    verdict = registry.resolve("conv2d", **universal(has_bias=has_bias, act=act))
    assert verdict.kernel_name == kernel, verdict.reason
    assert verdict.label == f"//kernels/convolutions:{kernel}"


def test_a_query_without_has_bias_leaves_the_entries_apart(registry):
    # conv_universal and conv_universal_bias each fix has_bias and the query
    # does not: the refusal names it (the pixel-major kernel resolves the same
    # query, as it has none).
    params = universal()
    del params["has_bias"]
    assert {"conv_universal", "conv_universal_bias"} <= set(accepted(registry, "conv2d", params))
    assert registry.resolve("conv2d", **params).kernel_name.startswith("conv2d_tm")


@pytest.mark.parametrize("missing", [k for k in universal() if k != "has_bias"])
def test_a_universal_query_must_name_every_parameter(registry, missing):
    # As the old harness's requires: a parameter left out is refused, not defaulted.
    params = universal()
    del params[missing]
    assert missing in refusal(registry, "conv_universal", params)


@pytest.mark.parametrize(
    "params,reason",
    [
        (universal(kh=5, kw=5, ph=2, pw=2), "kh"),
        (universal(ph=0, pw=0), "ph"),
        (universal(sh=3, sw=3), "sh"),
        (universal(w_in=200), "w_in"),
        (universal(cin=0), "cin"),
        (universal(act=2), "act"),
    ],
)
def test_universal_refusals(registry, params, reason):
    verdict = registry.resolve("conv2d", **params)
    assert not verdict
    assert reason in verdict.reason


@pytest.mark.parametrize("width", [1, 16, 17, 100, 127, 128])
def test_widths_up_to_128_route_to_conv_universal(registry, width):
    assert registry.resolve("conv2d", **universal(w_in=width)).kernel_name == "conv_universal"


def test_width_129_is_refused(registry):
    # conv_universal_wide384 takes only multiples of 128 from 384 up.
    verdict = registry.resolve("conv2d", **universal(w_in=129))
    assert not verdict
    assert "w_in" in verdict.reason


@pytest.mark.parametrize(
    "params,kernel",
    [
        (universal(), "conv_universal"),
        (universal(has_bias=True, act=1), "conv_universal_bn_activation"),
        (universal(has_bias=True), "conv_universal_bias"),
    ],
)
def test_the_query_tool_names_the_entry(registry, params, kernel, capsys):
    assert query.main([*command("conv2d", params), "--json"], registry) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["app"], answer["use"]) == (kernel, f"//kernels/convolutions:{kernel}")


# -- the pointwise and depthwise twins (E07-18)


def pointwise(**overrides):
    """A query for the 1x1 kernels, with ``has_bias``."""
    return universal(cin=8, cout=8, kh=1, kw=1, ph=0, pw=0, h_in=8, w_in=8) | overrides


def depthwise(**overrides):
    """A ``dwconv2d`` query for the depthwise 3x3 stride-1 kernels, with ``has_bias``."""
    params = dict(
        channels=4, h_in=16, w_in=16, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1, act=0, has_bias=False
    )  # fmt: skip
    return params | overrides


@pytest.mark.parametrize(
    "has_bias,act,kernel",
    [
        (False, 0, "pointwise_conv_unified"),
        (True, 1, "pointwise_conv_unified_bn_activation"),
        (False, 1, "pointwise_conv_unified_bn_activation"),  # a zero bias
        (True, 0, "pointwise_conv_unified_bias"),  # refused before E07-20
    ],
)
def test_bias_and_relu_choose_the_pointwise_kernel(registry, has_bias, act, kernel):
    verdict = registry.resolve("conv2d", **pointwise(has_bias=has_bias, act=act))
    assert verdict.kernel_name == kernel, verdict.reason
    assert verdict.label == f"//kernels/convolutions:{kernel}"


@pytest.mark.parametrize(
    "has_bias,act,kernel",
    [
        (False, 0, "depthwise_conv_universal"),
        (True, 1, "depthwise_conv_universal_bn_activation"),
        (False, 1, "depthwise_conv_universal_relu"),  # a zero bias; refused before E07-20
        (True, 0, "depthwise_conv_universal_bias"),  # refused before E07-20
    ],
)
def test_bias_and_relu_choose_the_depthwise_kernel(registry, has_bias, act, kernel):
    verdict = registry.resolve("dwconv2d", **depthwise(has_bias=has_bias, act=act))
    assert verdict.kernel_name == kernel, verdict.reason
    assert verdict.label == f"//kernels/convolutions:{kernel}"


@pytest.mark.parametrize(
    "make,op", [(universal, "conv2d"), (pointwise, "conv2d"), (depthwise, "dwconv2d")]
)
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("act", [0, 1])
def test_every_bias_and_relu_combination_routes(registry, make, op, has_bias, act):
    # E07-20: each template's geometry answers all four combinations, each by
    # one entry (has_bias and act split the domains, so no tie).
    verdict = registry.resolve(op, **make(has_bias=has_bias, act=act))
    assert verdict, verdict.reason
    assert verdict.label == f"//kernels/convolutions:{verdict.kernel_name}"


def test_a_depthwise_query_is_dwconv2d_not_conv2d(registry):
    # One channel is both a plain 3x3 and a depthwise one, but the ops differ
    # (the query names channels, or cin and cout): no kernel of one answers the other.
    plain = registry.resolve("conv2d", **universal(cin=1, cout=1))
    assert plain.kernel_name == "conv_universal", plain.reason
    assert not any(n.startswith("depthwise") for n in plain.alternatives)
    assert registry.resolve("dwconv2d", **depthwise(channels=1)).kernel_name.startswith(
        "depthwise_conv_universal"
    )


@pytest.mark.parametrize(
    "make,name", [(pointwise, "pointwise_conv_unified"), (depthwise, "depthwise_conv_universal")]
)
def test_a_pointwise_or_depthwise_query_must_name_every_parameter(registry, make, name):
    for missing in (k for k in make() if k != "has_bias"):  # the entries fix has_bias
        params = make()
        del params[missing]
        assert missing in refusal(registry, name, params), missing


@pytest.mark.parametrize(
    "name,params,reason",
    [
        ("pointwise_conv_unified", pointwise(w_in=129), "w_in = 129 is above its max 128"),
        ("pointwise_conv_unified", pointwise(sh=2, sw=2), "sh"),
        ("pointwise_conv_unified", pointwise(cin=6), "cin = 6 is below its min 8"),
        ("pointwise_conv_unified", pointwise(cin=12), "cin = 12 is not a multiple of 8"),
        ("pointwise_conv_unified", pointwise(cout=6), "cout = 6 is not a multiple of 4"),
        ("depthwise_conv_universal", depthwise(w_in=129), "w_in = 129 is above its max 128"),
    ],
)
def test_pointwise_and_depthwise_refusals(registry, name, params, reason):
    assert reason in refusal(registry, name, params)


@pytest.mark.parametrize(
    "op,params,kernel",
    [
        ("conv2d", pointwise(), "pointwise_conv_unified"),
        ("dwconv2d", depthwise(has_bias=True, act=1), "depthwise_conv_universal_bn_activation"),
        ("conv2d", pointwise(has_bias=True), "pointwise_conv_unified_bias"),
        ("dwconv2d", depthwise(has_bias=True), "depthwise_conv_universal_bias"),
    ],
)
def test_the_query_tool_names_the_pointwise_and_depthwise_entries(
    registry, op, params, kernel, capsys
):
    assert query.main([*command(op, params), "--json"], registry) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["app"], answer["use"]) == (kernel, f"//kernels/convolutions:{kernel}")


# -- conv_universal_wide384 and the stride-2 depthwise kernels (E07-19)


def stride2(**overrides):
    """A ``dwconv2d`` query for the 3x3 stride-2 depthwise kernels."""
    return depthwise(sh=2, sw=2) | overrides


@pytest.mark.parametrize(
    "params,kernel",
    [
        (stride2(h_in=8, w_in=128), "depthwise_conv_stride2_128"),
        (stride2(h_in=16, w_in=32), "depthwise_conv_stride2_narrow"),
        (stride2(h_in=16, w_in=16), "depthwise_conv_stride2_16"),
    ],
)
def test_the_stride2_kernels_accept_their_query_and_the_pixel_major_one_wins(
    registry, params, kernel
):
    schema = {k: v for k, v in params.items() if k != "has_bias"}  # the kernels' own default
    assert kernel in accepted(registry, "dwconv2d", schema)
    assert registry.resolve("dwconv2d", **schema).kernel_name == "dwconv2d_tm"
    assert registry.kernel(kernel).label == f"//kernels/convolutions/{kernel}"


def test_wide384_accepts_its_query(registry):
    schema = {k: v for k, v in universal(w_in=384).items() if k != "has_bias"}
    assert "conv_universal_wide384" in accepted(registry, "conv2d", schema)
    assert registry.resolve("conv2d", **schema).kernel_name.startswith("conv2d_tm")


def _width_runs(registry, widths, **fixed):
    """``(first, last, kernel)`` for each run of widths the older kernels take
    (the cheapest of them: the pixel-major kernel, at cost 0, would win all)."""
    runs: list[list] = []
    for width in widths:
        params = fixed | dict(w_in=width)
        names = [n for n in accepted(registry, "conv2d", params) if n.startswith("conv_universal")]
        name = names[0] if names else None
        if runs and runs[-1][2] == name and runs[-1][1] == width - 1:
            runs[-1][1] = width
        else:
            runs.append([width, width, name])
    return [tuple(run) for run in runs]


def test_width_routing_boundaries(registry):
    # The old router's boundary table: conv_universal up to 128, then
    # conv_universal_wide384 at each multiple of 128 from 384.
    params = universal(cout=4)
    del params["has_bias"]
    runs = _width_runs(registry, range(1, 641), **params | dict(has_bias=False))
    assert runs == [
        (1, 128, "conv_universal"),
        (129, 383, None),
        (384, 384, "conv_universal_wide384"),
        (385, 511, None),
        (512, 512, "conv_universal_wide384"),
        (513, 639, None),
        (640, 640, "conv_universal_wide384"),
    ]


@pytest.mark.parametrize(
    "name,params,reason",
    [
        # depthwise_conv_stride2_narrow: the output groups of 4 chunks must be whole ...
        (
            "depthwise_conv_stride2_narrow",
            stride2(channels=1, h_in=5, w_in=64),
            "is 5/8, not a whole number",
        ),
        # ... (width 16: rows_per_chunk 8 needs height % 32 == 0), and
        # depthwise_conv_stride2_16 packs channels in pairs.
        (
            "depthwise_conv_stride2_narrow",
            stride2(channels=1, h_in=16, w_in=16),
            "is 1/2, not a whole number",
        ),
        (
            "depthwise_conv_stride2_16",
            stride2(channels=1, h_in=16, w_in=16),
            "channels = 1 is below its min 2",
        ),
        (
            "depthwise_conv_stride2_16",
            stride2(channels=3, h_in=16, w_in=16),
            "channels = 3 is not a multiple of 2",
        ),
        (
            "depthwise_conv_stride2_narrow",
            stride2(h_in=8, w_in=48),
            "w_in = 48 is not one of [16, 32, 64]",
        ),
        # depthwise_conv_stride2_128: output rows pair up
        (
            "depthwise_conv_stride2_128",
            stride2(channels=1, h_in=5, w_in=128),
            "h_in = 5 is not a multiple of 4",
        ),
        ("depthwise_conv_stride2_128", stride2(has_bias=True, h_in=8, w_in=128), "has_bias"),
        # conv_universal_wide384: cout in pairs, widths multiples of 128 from 384
        (
            "conv_universal_wide384",
            universal(cin=1, cout=3, h_in=8, w_in=384),
            "cout = 3 is not a multiple of 2",
        ),
        ("conv_universal_wide384", universal(w_in=385), "w_in = 385 is not a multiple of 128"),
        ("conv_universal_wide384", universal(w_in=200), "w_in"),
    ],
)
def test_wide_and_stride2_refusals(registry, name, params, reason):
    why = refusal(registry, name, params)
    assert why is not None and reason in why, why


def test_the_stride2_output_shape_is_derived(registry):
    kernel = registry.kernel("depthwise_conv_stride2_128")
    plan = plan_case(kernel, stride2(h_in=8, w_in=128), ElementFormat.FP32)
    assert plan.shapes["out"] == (4, 4, 64)
