# Physical-AI model mappings

Whole-model cycle counts for the physical-AI workloads (VLAs, world models,
perception, driving): every layer is priced by the cycle formula of the
kernel it runs on, read from that kernel's own `test_*.py`, `walk.py` or
`tables.py`. The totals are **kernel formulas at the model shapes**, not
end-to-end emulator runs; the formulas themselves are pinned against the
emulator in each kernel's tests. Model configurations marked **[M]** were
recalled, not fetched; layers marked **[E]** are estimates with no kernel
formula behind them.

## Run

```bash
bazel run //tools/pai_mapping:pai_mapping_bin -- sam2            # per-layer table and totals
bazel run //tools/pai_mapping:pai_mapping_bin -- dreamerv3 --variant imagination
bazel run //tools/pai_mapping:pai_mapping_bin -- --all           # one row a model
bazel test //tools/pai_mapping:test_totals                       # every total pinned
```

Without Bazel, with the kernel test paths on `PYTHONPATH` (see the kernel
tests) and `tools/pai_mapping` added: `python -m pai_mapping --all`.

The output lists cycles, SOL cycles (MACs / 128), utilization and the
per-stage shares. `--list` prints the ids and their variants.

## Layout

| File | What |
|---|---|
| `pai_mapping/core.py` | kernel cost loader, `Model` accumulator, conv router (`Conv`, `route`), gemm / attention helpers |
| `pai_mapping/models/<id>.py` | one model: `build()`, named variants as functions listed in `VARIANTS` |
| `pai_mapping/registry.py` | the ids |
| `test_totals.py` | every model and variant pinned exactly, rounded to the docs figure |

## Add a model

1. Write `pai_mapping/models/<id>.py` with `ID`, `TITLE`, `DOCS_M` (the docs
   figure, millions of cycles), `PORTED_M`, `DOCS_NOTE` (why they differ, or
   empty) and `build() -> Model`. Group rows with `m.at("stage")`; price layers
   with `m.conv(name, Conv(...))` (routes to the cheapest kernel), `m.gemm`,
   `m.attn`, `m.attn_win`, `m.deform`, `m.ln`, ... or `m.add` with a formula
   from `cycles_of(family, kernel)`. Do not re-derive a kernel's formula: load it.
2. List the module in `registry.py` and pin its total in `test_totals.py`.
3. `python -m ruff check tools/pai_mapping` and `python -m ruff format --check tools/pai_mapping`.

A model change moves a pin: update the pin and the docs row in the same PR.
