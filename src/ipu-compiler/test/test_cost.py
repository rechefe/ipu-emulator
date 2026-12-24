"""Kernel cycle models: the data file covers every kernel the patterns route
to, a fitted model reproduces its points within its recorded error and agrees
with a fresh emulator run, and a stated count is the kernel's whole model (the
kernel's own tests hold the formula to the emulator)."""

from __future__ import annotations

import contextlib
import json
from typing import Any

import pytest

from ipu_compiler import cost, fit_cycles
from ipu_compiler.fit_cycles import SWEEPS, routed_ops, sweep_jobs
from ipu_harness.cases import at_values, expand
from ipu_harness.registry import default_registry
from ipu_harness.runner import run_kernel

REGISTRY = default_registry()
OPS = routed_ops(REGISTRY.operations())
RECORDS: dict[str, Any] = json.loads(cost.DATA_FILE.read_text(encoding="utf-8"))["kernels"]
FITTED = sorted(name for name, record in RECORDS.items() if "terms" in record)
#: The models whose points the file keeps: fitted to them, not stated by the kernel.
MEASURED = [name for name in FITTED if "sweep" in RECORDS[name]]


def _asked(point: dict[str, Any]) -> dict[str, Any]:
    """A recorded point as the planner asks it: the kernel's parameters, the
    query's over them."""
    return {**point.get("kernel", {}), **point["params"]}


def _inside(name: str) -> dict[str, Any]:
    """Parameters the model's sweep asks of the kernel, inside its ranges."""
    if name in MEASURED:
        return _asked(RECORDS[name]["sweep"]["points"][0])
    for _, _, query, params in sweep_jobs(REGISTRY, [RECORDS[name]["op"]], [name]):
        asked = {**params, **query}
        if not _usable(name) or cost.predicted(name, asked) is not None:
            return asked
    raise AssertionError(f"no sweep query of {name} is predicted")


def test_every_routed_op_has_a_sweep_and_no_sweep_is_stale():
    assert set(SWEEPS) == set(OPS)


def test_every_kernel_of_a_routed_op_has_a_record():
    wanted = {m.name for op in OPS for m in REGISTRY.kernels(op)}
    assert wanted <= set(RECORDS)


def test_every_kernel_a_sweep_point_reaches_has_a_model_or_failed_every_point():
    reached = {name for _, name, _, _ in sweep_jobs(REGISTRY, sorted(OPS), None)}
    assert reached
    unfitted = {n for n in reached if not cost.known(n)}
    assert {n for n in unfitted if "failed" not in RECORDS[n]["reason"]} == set()


def test_an_unreached_kernel_says_why_and_has_no_cycles():
    unreached = [n for n, r in RECORDS.items() if "terms" not in r]
    assert unreached
    for name in unreached:
        assert RECORDS[name]["reason"]
        assert not cost.known(name)
        with pytest.raises(KeyError):
            cost.cycles(name, {})


@pytest.mark.parametrize("name", MEASURED)
def test_the_model_reproduces_its_fitted_points_within_the_recorded_error(name):
    record = RECORDS[name]
    for point in record["sweep"]["points"]:
        predicted = cost.evaluate(record["terms"], record["coefficients"], _asked(point))
        assert abs(predicted - point["cycles"]) / point["cycles"] <= record["max_rel_error"] + 1e-9


def test_a_model_misses_its_points_by_a_quarter_only_for_want_of_points():
    """Loose only where too few points allow a second term, and ``conv1x1``:
    its cycles go by the image's rows, a size the convolutions' sweep does not name."""
    loose = [n for n in FITTED if RECORDS[n]["max_rel_error"] > cost.MAX_ERROR and n != "conv1x1"]
    starved = 2 * cost.POINTS_PER_TERM
    assert [n for n in loose if RECORDS[n]["fitted_points"] >= starved] == []


def test_a_missing_parameter_is_named():
    name = next(n for n in FITTED if RECORDS[n]["range"])
    with pytest.raises(ValueError, match="query lacks"):
        cost.cycles(name, {})


def _fresh(name: str, params: dict[str, Any]) -> int:
    manifest = REGISTRY.kernel(name)
    cases = expand(manifest)
    base = next((c for c in cases if c.decl.name == "default"), cases[0])
    verdict = next(
        v
        for v in REGISTRY.accepting(manifest.op, format=cost.FORMAT, **params)
        if v.kernel.name == name
    )
    result = run_kernel(manifest, at_values(base, "fresh", verdict.params), cost.FORMAT)
    assert result.passed
    return result.cycles


@pytest.mark.parametrize("name", MEASURED)
def test_the_file_keeps_of_a_kernels_points_what_the_model_is_asked(name):
    """The count, ranges and flag values are those of the points beside them."""
    assert fit_cycles.summary(name, RECORDS[name]) == RECORDS[name]


def test_only_a_fitted_model_keeps_its_points():
    assert MEASURED == [n for n in FITTED if not cost.stated_count(n)]


def test_the_file_is_as_fit_cycles_writes_it():
    assert cost.DATA_FILE.read_text(encoding="utf-8") == fit_cycles.dumps(RECORDS)


def test_one_kernel_is_refitted_without_the_others_points(tmp_path):
    name = min(MEASURED, key=lambda n: RECORDS[n]["fitted_points"])
    out = tmp_path / "cycles.json"
    out.write_text(cost.DATA_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    assert fit_cycles.main(["--stored", "--kernels", name, "--out", str(out)]) == 0
    after = json.loads(out.read_text(encoding="utf-8"))["kernels"]
    assert {n: r for n, r in after.items() if n != name} == {
        n: r for n, r in RECORDS.items() if n != name
    }
    assert after[name]["range"] == RECORDS[name]["range"]
    assert after[name]["values"] == RECORDS[name]["values"]


def test_a_run_writes_its_points_to_the_measurements_file_only(tmp_path, monkeypatch):
    name = MEASURED[0]
    stated = next(n for n in FITTED if cost.stated_count(n))
    point = {"params": _inside(stated), "kernel": _inside(stated), "cycles": 1}
    sweep = {"variables": [], "skipped": 0, "points": [point]}
    run = {stated: {**RECORDS[stated], "sweep": sweep}, name: RECORDS[name]}
    monkeypatch.setattr(fit_cycles, "sweep_jobs", lambda *_: [])
    monkeypatch.setattr(fit_cycles, "_fit_all", lambda *_: run)
    monkeypatch.setattr(fit_cycles.multiprocessing, "Pool", lambda *_: contextlib.nullcontext())
    out, measurements = tmp_path / "cycles.json", tmp_path / "all.json"
    args = ["--kernels", name, stated, "--out", str(out)]
    assert fit_cycles.main([*args, "--measurements", str(measurements)]) == 0
    kept = json.loads(out.read_text(encoding="utf-8"))["kernels"]
    written = json.loads(measurements.read_text(encoding="utf-8"))["kernels"]
    assert "sweep" not in kept[stated] and kept[stated]["fitted_points"] == 1
    assert written[stated]["sweep"] == run[stated]["sweep"]
    assert kept[name] == RECORDS[name]


@pytest.mark.parametrize("name", MEASURED[:3])
def test_a_fitted_point_agrees_with_a_fresh_emulator_run(name):
    record = RECORDS[name]
    point = record["sweep"]["points"][0]
    manifest = REGISTRY.kernel(name)
    base = next((c for c in expand(manifest) if c.decl.name == "default"), expand(manifest)[0])
    result = run_kernel(manifest, at_values(base, "fresh", point["kernel"]), cost.FORMAT)
    assert result.passed
    assert result.cycles == point["cycles"]
    predicted = cost.cycles(name, _asked(point))
    assert abs(predicted - result.cycles) / result.cycles <= record["max_rel_error"] + 1e-9


@pytest.mark.parametrize(
    ("name", "params"),
    [
        (
            "rmsnorm_rows",
            {"tokens": 8, "features": 192, "eps": 1.1920928955078125e-07, "weight": True},
        ),
        ("swiglu_gate", {"channels": 192, "tokens": 8, "gate": 11}),
    ],
)
def test_an_unmeasured_point_is_predicted_within_the_leave_one_out_error(name, params):
    record = RECORDS[name]
    fresh = _fresh(name, params)
    predicted = cost.cycles(name, params)
    assert abs(predicted - fresh) / fresh <= max(2 * record["loo_max_rel_error"], 0.05)


def _usable(name: str) -> bool:
    return cost.why_unusable(name) is None


@pytest.mark.parametrize("name", sorted(cost.EXACT))
def test_a_count_holds_at_any_size(name):
    asked = _inside(name)
    size = "rows" if "rows" in asked else "cin"
    past = {**asked, size: 128 * 99}
    assert cost.predicted(name, past) == cost.cycles(name, past)


def test_a_model_predicts_nothing_outside_the_sizes_it_was_fitted_on():
    # A line through the fitted sizes says nothing about a smaller one (a
    # 2-point fit once predicted 1 cycle at 2x2).
    name = next(
        n
        for n in FITTED
        if _usable(n) and n not in cost.EXACT and "out_pixels" in cost.fitted_range(n)
        and cost.fitted_range(n)["out_pixels"][0] > 4
    )  # fmt: skip
    inside = _inside(name)
    assert cost.predicted(name, inside) is not None
    assert cost.predicted(name, {**inside, "h_in": 2, "w_in": 2}) is None


def test_a_model_on_too_few_points_or_missing_them_predicts_nothing():
    few = [n for n in FITTED if not _usable(n)]
    assert few
    for name in few:
        assert cost.predicted(name, _inside(name)) is None


@pytest.mark.parametrize("name", MEASURED)
def test_every_model_with_enough_points_predicts_its_own_points(name):
    if not _usable(name):
        pytest.skip(cost.why_unusable(name))
    for point in RECORDS[name]["sweep"]["points"]:
        assert cost.predicted(name, _asked(point)) is not None


#: Cache appends (no recorded point writes a cache): one token at a time and a
#: prompt, across the 128th place, narrow and wide.
APPENDS = [
    {"tokens": 1, "in_features": 256, "out_features": 64, "cache_keys": 100, "key_offset": 57},
    {"tokens": 1, "in_features": 64, "out_features": 64, "cache_keys": 200, "key_offset": 199},
    {"tokens": 1, "in_features": 2048, "out_features": 256, "cache_keys": 1024, "key_offset": 700},
    {"tokens": 100, "in_features": 64, "out_features": 64, "cache_keys": 200, "key_offset": 100},
    {"tokens": 300, "in_features": 192, "out_features": 32, "cache_keys": 300, "key_offset": 0},
]  # fmt: skip


@pytest.mark.parametrize("params", APPENDS)
def test_a_cache_append_is_predicted_to_the_cycle(params):
    asked = {**params, "has_bias": False, "cm_out": True, "cache_write": True}
    manifest = REGISTRY.kernel("gemm_tm")
    base = next(c for c in expand(manifest) if c.decl.name == "default")
    verdict = next(
        v
        for v in REGISTRY.accepting(manifest.op, format=cost.FORMAT, **asked)
        if v.kernel.name == "gemm_tm"
    )
    result = run_kernel(
        manifest, at_values(base, "append", {**verdict.params, **asked}), cost.FORMAT
    )
    assert result.passed
    assert cost.predicted("gemm_tm", asked) == result.cycles


def test_a_counted_path_has_the_count_as_its_whole_model():
    for name in cost.COUNTED:
        assert RECORDS[name]["terms"] == [[[cost.stated_count(name), "raw"]]]


def test_a_fit_recovers_a_model_with_a_choice():
    """Cycles that are a size times a per-choice rate, plus a constant."""
    rows = [{"n": n, "act": a} for n in (64, 128, 256, 512) for a in (0, 1, 2)]
    rate = {0: 2.0, 1: 3.0, 2: 7.0}
    cycles = [100 + rate[r["act"]] * r["n"] for r in rows]
    found = fit_cycles.fit(rows, cycles, ["n"], [], {"act": [0, 1, 2]})
    assert found.max_rel_error < 1e-6
    for r, c in zip(rows, cycles, strict=True):
        got = cost.evaluate(
            [[list(f) for f in t] for t in found.terms], list(found.coefficients), r
        )
        assert got == pytest.approx(c, rel=1e-6)


def test_a_fit_recovers_a_sum_of_sizes_no_size_explains_alone():
    """``concat_rows``' law: neither size alone lowers the error, so adding
    one term at a time from nothing misses it."""
    rows = [{"a": a, "b": b} for a in (1, 8, 64, 400) for b in (1, 8, 64, 400)]
    cycles = [13 + 3 * (r["a"] + r["b"]) for r in rows]
    found = fit_cycles.fit(rows, cycles, ["a", "b"], [])
    assert found.max_rel_error < 1e-6
    assert len(found.terms) == 3


def test_a_fit_keeps_three_points_a_term():
    rows = [{"n": n} for n in (1, 2, 3, 5, 8, 13, 21)]
    cycles = [n**3 + 7 * n * n + 1 for n in (1, 2, 3, 5, 8, 13, 21)]
    found = fit_cycles.fit(rows, cycles, ["n"], [])
    assert len(found.terms) <= len(rows) // cost.POINTS_PER_TERM


def test_a_kernel_path_no_point_measured_is_not_predicted():
    """``gemm_tm`` writes channel-major (``cm_out``) through other code."""
    name = next(n for n in FITTED if _usable(n) and "cm_out" in cost.fitted_values(n))
    point = _inside(name)
    assert cost.predicted(name, point) is not None
    unmeasured = {False, True} - cost.fitted_values(name)["cm_out"]
    for value in unmeasured:
        assert cost.predicted(name, {**point, "cm_out": value}) is None


@pytest.mark.parametrize("op", sorted(SWEEPS))
def test_every_swept_value_is_in_a_point_and_only_coverage_points_pass_the_cap(op):
    sweep = SWEEPS[op]
    points = fit_cycles.sweep_points(op)
    axes = {**sweep.sizes, **sweep.flags, **sweep.choices}
    for name, values in axes.items():
        assert {p[name] for p in points} == set(values), name
    over = [p for p in points if fit_cycles.point_work(sweep, p) > sweep.cap]
    assert len(over) <= sum(len(v) for v in axes.values())  # one coverage point a value at most


def test_a_stride_outside_the_fitted_range_is_not_predicted():
    fitted = [n for n in FITTED if _usable(n) and n not in cost.EXACT]
    name = next(n for n in fitted if "sh" in cost.fitted_range(n))
    _, high = cost.fitted_range(name)["sh"]
    point = _inside(name)
    assert cost.predicted(name, point) is not None
    point["sh"] = point["sw"] = int(high) + 1
    assert cost.predicted(name, point) is None


@pytest.mark.parametrize("name", [n for n in FITTED if cost.stated_count(n)])
def test_a_stated_count_is_the_kernels_whole_model(name):
    record = RECORDS[name]
    assert record["terms"] == [[[cost.stated_count(name), "raw"]]]
    assert record["coefficients"] == pytest.approx([1.0])
