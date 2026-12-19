# Benchmarks

Host-side numbers for the toolchain: how fast it imports, assembles and
emulates, and how much memory it takes (E01-14, decisions Q61, Q64, Q71). They
are tracked nightly as a history. No test or workflow fails because a number
moved; read trends, not single points (shared runners vary by about 10 %).

## Run locally

```bash
bazel run //tools/bench:bench -- --quick                  # about 30 s; files in bench-results/
bazel run //tools/bench:bench -- --quick --only kernels   # one module
bazel run -c opt //tools/bench:bench -- --out /tmp/bench  # what the nightly job runs
bazel run //src/ipu-emu:bench_emulator -- --quick                 # the emulator module only (E04-02)
bazel run --config=proto //src/ipu-emu:bench_emulator -- --quick  # adds prototyping mode
bazel run --local_resources=memory=HOST_RAM*.4 //tools/bench:backend_report  # the backend report, about 15 min
```

A PR that claims a speed change pastes the `--quick` table from before and
after the change (see the code-conventions page).

## What is measured

| Name | Unit | Better | How |
|---|---|---|---|
| `import/ipu_as`, `import/ipu_emu`, `import/ipu_harness` | s | lower | `python -c "import <module>"` in a fresh interpreter, startup included, best of 5 (2 with `--quick`). |
| `assemble/all_kernels` | s | lower | Every kernel's default program (rendered by the harness, as `:assemble_<name>` writes it) assembled once with `ipu_as.lark_tree.assemble`, parser construction included. |
| `assemble/words_per_s` | words/s | higher | Instruction words of that run per second. |
| `assemble/render_s`, `assemble/parse_s`, `assemble/encode_s` | s | lower | Every kernel's default program and every program in the assembled-binary digest manifest, split by pipeline stage, best of 3 (1 with `--quick`); parser built and tables warm first. Also `bazel run //src/ipu-as:bench_assemble`. |
| `kernel/<k>/cycles_per_s` | cycles/s | higher | The `default` case of `identity` (small) and `matmul_720x240_x128` (large), kernel-tree cases run through the harness runner and checked as the tests do; only the emulated run is timed. |
| `kernel/<k>/peak_rss_mb` | MB | lower | `ru_maxrss` of the process that ran the case. |
| `kernel/<k>/rust_faithful/cycles_per_s`, `kernel/<k>/rust_faithful/peak_rss_mb` | cycles/s, MB | higher, lower | The same two cases on the Rust backend (#353). The lines without a mode run on the Python backend's faithful model. |
| `emulator/ipu_state_construct_ms` | ms | lower | `timeit(IpuState, number=20) / 20`. Q71 target: < 5 ms. |
| `emulator/ipu_state_tracemalloc_peak_mb`, `emulator/ipu_state_rss_delta_mb` | MB | lower | The first `IpuState()` in a fresh interpreter: `tracemalloc` peak, and growth of `ru_maxrss` (0 when construction does not raise the process's peak). Q71 target: < 5 MB. |
| `emulator/<mode>/<kernel>.<case>/cycles_per_s` | cycles/s | higher | `matmul_384x192_x128.default` (FP32), `fully_connected.e4` and `fully_connected.dynamic` (the `default` case in NX8 e4 and dynamic NX8; `--tiny` runs only `fully_connected.e4`), run to `HALT` and checked, best of 5 (1 with `--quick`); only the emulated run is timed. `<mode>` is `faithful` (Python), `rust_faithful` (Rust, #353), plus `prototyping` (Python) in a `--config=proto` build. Q71 target: >= 50k cycles/s. |
| `ci/full_suite_wall_s` | s | lower | Nightly only: the coverage step of the nightly `full` job. |
| `ci/default_tier_wall_s` | s | lower | Nightly only: the test step of the latest successful `ci.yml` run on master. |

The third Q71 target, emulator unit tests under 30 s, is not measured here:
an emulator PR records the wall time of
`bazel test //src/ipu-emu/... --nocache_test_results` by hand, and the
nightly `ci/*` entries track the whole suites. The nightly job does not build
with `--config=proto`, so `emulator/prototyping/*` is local only; the Rust lines (`*/rust_faithful/*`) are nightly, built with `-c opt` like the rest. The 30 s
bound on `bench_emulator -- --quick` is for the default build; the
`--config=proto` run measures twice as much.

Each measurement runs in a fresh interpreter (`ipu_bench.isolated`), so
imports and memory are not shared between measurements.

## Output

Two files in the `customSmallerIsBetter` and `customBiggerIsBetter` formats of
[github-action-benchmark](https://github.com/benchmark-action/github-action-benchmark):

- `bench-smaller.json`: times and memory.
- `bench-bigger.json`: rates.

```json
[{"name": "assemble/all_kernels", "unit": "s", "value": 4.62, "extra": "files=89 words=4499"}]
```

## History

The `benchmarks` job of `.github/workflows/nightly.yml` runs after the `full`
job (so test load does not disturb the timings), uploads the two files as the
`benchmarks` artifact, and appends them to the `benchmark-data` branch, which
also holds the chart page (`dev/bench/index.html`). An alert above 120 % of
the previous value is shown in the job summary only.

## Add a benchmark

Add a module to `ipu_bench/benchmarks/` that defines
`run(budget: Budget) -> list[Result]`. The runner finds it; nothing else changes.
Take each measurement in a fresh interpreter with
`ipu_bench.isolated.call("ipu_bench.benchmarks.<module>:<function>", **kwargs)`,
and measure as little as still exercises the code for `Budget.TINY`
(`--tiny`): `//tools/bench:test_bench_smoke` runs every module that way in
the default tier. A `Result` name is
`<area>/<measurement>` and stays stable: renaming one starts a new history.

## Backend report

[backend_report.md](backend_report.md) compares the emulator's backends
(#353): every kernel's default case, in each format it runs in (the runs the
kernels' backend parity test compares, `ipu_harness.cases.default_runs`), on

- Python faithful: the Python backend, the default build;
- Python prototyping: the Python backend with the prototyping fast paths
  (`ipu_emu.prototyping`);
- Rust faithful: the Rust backend, which has only the faithful model (D8).

It shows the speedups (Rust over Python faithful, Rust over Python
prototyping, prototyping over faithful: the ratio of the summed times and the
geometric mean, median, min and max of the runs' ratios), the
`//tools/bench` cases, and each run's median time, run count and cycles/s per
mode, with the CPU model, core count and tool versions. One command writes it:

```bash
bazel run --local_resources=memory=HOST_RAM*.4 //tools/bench:backend_report
bazel run //tools/bench:backend_report -- --only identity --out /tmp/r.md   # one kernel
```

`--repeats`, `--budget`, `--jobs` and `--mode` change what it measures (`--help`).
Commit the regenerated file when the numbers matter (a backend speed change),
with the machine it ran on unchanged where possible. No test regenerates or
checks it: wall times change from run to run, only the structure is fixed.

How it measures:

- **One `bazel run`, three modes.** Prototyping is a build-time gate
  (`--define=ipu_proto=1`), and the Python and Rust backends both live in
  every build (`IPU_EMU_BACKEND` picks one per model). So
  `:backend_report` is the report binary built through a transition
  (`defs.bzl`) with prototyping on and `-c opt`, whatever the command line
  says; each run then sets `IPU_EMU_BACKEND` and `IPU_EMU_PROTOTYPING`
  itself (`ipu_bench.backends`). A transition cannot set `--define`, so the
  switch is also a build setting, `//:prototyping_setting`, which
  `//src/ipu-emu:build_flags` reads like `--define=ipu_proto=1`. `-c opt`
  matters for Rust: rules_rust builds `fastbuild` at `opt-level=0`.
- **Timing.** Only `model.run` is timed (a multi-stage kernel's stages,
  summed); every run is checked against its golden. A run's modes take turns
  in one worker process, so they share its conditions. A mode runs a case up
  to 3 times and stops early once its runs add up to 2 s, then reports the
  median: the longest Python runs take over a minute, and repeating them
  would put the report well past 20 minutes. 3 runs (`--jobs`, at most
  cores − 1) go at once, each in a fresh interpreter.
- **Not nightly.** The nightly `benchmarks` job keeps the fixed cases of the
  `kernels` and `emulator` modules, with their Rust lines; the report is run
  by hand.
