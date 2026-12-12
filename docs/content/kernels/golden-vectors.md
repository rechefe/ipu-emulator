# Golden vectors

The `crm` kernels (`kernels/crm/`) are the golden cases for the Cache Unit's
replacement block: tables larger than XMEM, read once, read again, written and
handed to a second kernel, and used as scratchpad tables. A bench reads them as
files, without torch or this repository's harness.

```bash
bazel build //kernels/crm:golden_vectors     # bazel-bin/kernels/crm/golden_vectors.tar
tar -xf bazel-bin/kernels/crm/golden_vectors.tar -C vectors/
```

The tar holds every default-tier case of every `crm` kernel that runs in `e4`
(NX8, the hardware's format). Nothing is committed: the inputs come from a
seeded generator (`kernels/crm/gen.py`), so the same commit writes the same
bytes. A case is written only when it passes, so each expected output is a
golden the emulator has met.

## Layout

```text
<kernel>/<case>/manifest.json
<kernel>/<case>/program.bin            (a staged kernel: program_stage1.bin, program_stage2.bin)
<kernel>/<case>/input_<name>.bin       one file per input
<kernel>/<case>/input_<name>.meta.bin
<kernel>/<case>/expected_<name>.bin    one file per output
<kernel>/<case>/expected_<name>.meta.bin
```

- `*.bin` of a region: `rows x 128` bytes, the rows as XMEM holds them, row 0
  first. A row is 128 NX8 elements.
- `*.meta.bin`: one little-endian 16-bit metadata word per row (the row's
  `scale` and `dynamic_exponent`).
- `program*.bin`: the assembled program, as `ipu-as` writes a `.bin`.

## `manifest.json`

| Key | Holds |
|---|---|
| `schema` | `"ipu-golden-vector/1"`. A key that changes meaning or goes bumps it. |
| `kernel`, `case`, `format` | What this is. `format` is `e4`. |
| `row_bytes` | 128. |
| `programs` | In run order: `{stage, source, file}`. `stage` is `null` for a one-program kernel, else 1, 2, ... A staged kernel runs its programs one after the other on the same XMEM. |
| `registers` | The CRs the program starts with, in order: `{register, value, source}`. A table's CR holds its table ID. `value` is the register's raw bits. |
| `table_set` | Table ID (a string) to `{first_row, rows}`: the XMEM rows the ID names, the table's `rows` plus its `overhead_rows` (a loop's last prefetch). An access outside faults F-6. |
| `tables` | Each table: `name`, `stage` (`null` or 1, 2, ...), `role` (`input`, `output` or `scratch`), `table_id`, `cr`, `first_row`, `rows`, `overhead_rows`, `repetitions`, `jump_back`, `whole_run`. |
| `regions` | Each input and output region: `name`, `role`, `first_row`, `rows`, `data` and `metadata` (file names in the case's folder). Write an input's rows to XMEM at `first_row` before the run; an output's rows are what XMEM holds there after it. A scratch table has no file. |
| `compare` | Each output's tolerance tier: `EXACT` is bit for bit. |

`repetitions` is how many times the program walks the table from its first row,
and `jump_back` the most rows it steps back below the highest row reached. A
table with `whole_run` is needed from the start of the kernel to its end (a
scratchpad table). A table larger than 16384 rows does not fit XMEM, so the
Cache Unit must replace its rows during the run.

A staged kernel lists a table once for each stage that uses it, with that
stage's numbers; the rows and the table ID are the same in each.

## The cases

| Kernel | Case | Table past XMEM | Walk |
|---|---|---|---|
| `crm_stream_matmul` | `default` | `w`, 16448 rows | read once, rising, `jump_back` 32 |
| `crm_stream_2x` | `default` | `w`, 32768 rows | the same, twice XMEM |
| `crm_repeat_fits` | `default` | none: 2560 rows | read 3 times |
| `crm_repeat_spills` | `default` | `w`, 16512 rows | read 2 times |
| `crm_repeat_2x` | `default` | `w`, 32768 rows | read 2 times, twice XMEM |
| `crm_strided_pages` | `default` | `w`, 16512 rows | the first 129 rows of every other 1024-row page |
| `handoff` | `default`, `twice` | `x`, `mid`, `y`: 16512 and 32768 rows | stage 1 writes `mid`, stage 2 reads it in place |
| `handoff` | `fits` | none: 1024 rows | the same, inside XMEM |
| `scratchpad` | `default` | `pad`, 16384 rows: all of XMEM | written, then read in a scattered order |
| `scratchpad` | `fits` | none: 1024 rows | the same, one bank |

The other cases also run in `fp32` as tests (`bazel test //kernels/crm/...`), but
the vectors are `e4` only. In FP32 a row is 512 bytes; 16384 rows of a
scratchpad table are 8 MB and do not fit XMEM, so that case runs in `e4` alone.
