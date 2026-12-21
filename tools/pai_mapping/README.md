# Physical-AI model mappings

Whole-model cycle counts for the physical-AI workloads (VLAs, world models,
perception, driving): every layer is priced by the cycle formula of the
kernel it runs on, read from that kernel's own `test_*.py`, `walk.py` or
`tables.py`. The totals are **kernel formulas at the model shapes**, not
end-to-end emulator runs; the formulas themselves are pinned against the
emulator in each kernel's tests. Model values marked **[M]** come from
memory or an assumption and no source confirmed them; layers marked **[E]** are estimates with no kernel
formula behind them.

## Run

```bash
bazel run //tools/pai_mapping:pai_mapping_bin -- sam2            # per-layer table and totals
bazel run //tools/pai_mapping:pai_mapping_bin -- dreamerv3 --variant imagination
bazel run //tools/pai_mapping:pai_mapping_bin -- --all           # one row a model
bazel test //tools/pai_mapping:test_totals                       # every total pinned (a regression pin)
bazel test //tools/pai_mapping:test_docs_totals                  # every total the docs show equals the computed one
bazel test //tools/pai_mapping:test_mirrored_formulas            # core.py's mirrored header formulas vs the emulator
```

The output lists cycles, SOL cycles (MACs / 128), utilization and the
per-stage shares. `--list` prints the ids and their variants.

## Layout

| File | What |
|---|---|
| `pai_mapping/core.py` | kernel cost loader, `Model` accumulator, conv router (`Conv`, `route`), gemm / attention helpers |
| `pai_mapping/models/<id>.py` | one model: `build()`, named variants as functions listed in `VARIANTS` |
| `pai_mapping/registry.py` | the ids |
| `test_totals.py` | every model and variant pinned exactly (a regression pin of the tool's own output) |
| `test_docs_totals.py` | every total the docs print equals the computed total, rounded as displayed |
| `test_mirrored_formulas.py` | the hand-mirrored header formulas (rope_tm, gated_residual_rows) of kernels without a loadable `expected_cycles`, run against the emulator |

## Add a model

1. Write `pai_mapping/models/<id>.py` with `ID`, `TITLE` and
   `build() -> Model`. Group rows with `m.at("stage")`; price layers
   with `m.conv(name, Conv(...))` (routes to the cheapest kernel), `m.gemm`,
   `m.attn`, `m.attn_win`, `m.deform`, `m.ln`, ... or `m.add` with a formula
   from `cycles_of(family, kernel)`. Do not re-derive a kernel's formula: load it.
2. List the module in `registry.py`, pin its total in `test_totals.py` and add
   the figures the docs show to `SHOWN` in `test_docs_totals.py`.
3. `bazel run //tools:ruff -- check --fix tools/pai_mapping` and
   `bazel run //tools:ruff -- format tools/pai_mapping` (`bazel test //tools/pai_mapping:ruff` checks).

A model change moves a pin: update the pin and the docs row in the same PR.
