# ipu-compiler

Covers an exported PyTorch model (`torch.export`, eval mode) with IPU kernels,
places every tensor in XMEM, and runs the result on the emulator. Each pass is
described in its module's docstring; [`planner.py`](src/ipu_compiler/planner.py)
lists them in order:

| Pass | Module | What it decides |
|---|---|---|
| fold | `planner.fold_constants` | What reads no input is computed at compile time |
| legalise | `idioms.py`, `rewrite.py` (the order; rules by topic in `rewrite_conv.py`, `rewrite_attention.py`, `rewrite_linear.py`) | Attention and GELU a model spells out put back as one op, a product with a constant matrix to a Linear; then attention to three IPU ops, a fused Linear split by its readers, patch convolutions to a Linear |
| select | `selection.py` | Which nodes each kernel step covers (exact maximum-weight cover) |
| layout | `layout.py` | Which variant (kernel, storage order) each step uses, over the whole graph: the fewest host rows, then the fewest predicted cycles (PBQP) |
| relayout | `relayout.py` | A kernel step where a reader takes a value's rows in another order and a kernel converts them |
| lower | `planner.py` | The units in order, every value's buffer, every input's edge kind |
| allocate | `allocate.py` | Every buffer's DRAM rows (greedy by size), then the banks (`memory.bank_scan`) |
| report | `memory.py`, `bound.py`, `findings.py`, `report.py` | The tables on the 16 banks, hand-overs resident or spilled, DRAM traffic; what bounds each step, compute or memory; IMEM words, hardware refusals |

What each zoo model still runs on the host, and why, is pinned in
[`test/expected_gaps.py`](test/expected_gaps.py).

## Scope

The scope is frozen: the goal is a stable product, not wider coverage. The
rules behind the choices are in
[ADR 0008](../../docs/adr/0008-compiler-coverage-rules.md).

VLA (vision-language-action) models are a target of the product; general
language models are work in progress:

* In scope: the parts of a VLA, that is the vision encoder, the language prefix
  run once, and the action expert run over the prefix's cached K and V. Proved
  end to end on a small model of SmolVLA's structure with random weights
  (`test/test_vla.py`); one layer pair at SmolVLA's sizes is planned, not run.
* Work in progress: generating text token by token with a large language model.

Supported:

* Inference only. A model is exported in eval mode; there is no training.
* [KV caches](#kv-caches) kept from call to call.
* FP32. `plan` takes a format name (`fp32` by default, and the command line
  has no option for it) and offers a kernel only in the formats its
  `kernel.toml` declares, which for the kernels that cover the zoo is FP32. The
  executor runs FP32 plans only.

Prepared ahead of time, as weights or as inputs of the model:

* Time embeddings and token embeddings. No kernel computes `sin`, `cos` or an
  embedding's row lookup: what reads no input is folded at compile time, and
  the same op on a value of the run is a host step.
* Attention masks. A constant mask is compiled in. A mask of numbers given at
  run time is limited to -1e30 on the host, and one of booleans is turned into
  numbers there.

Out of scope:

* Tiling: a step whose smallest windows exceed the banks takes another of its
  kernels that fits, else fails the allocation.
* Simulating the banks on the emulator: the bank budget is the compiler's own
  count.

## KV caches

A cache is a floating tensor the module writes in place, an input or a
registered buffer, along one axis. `execute.Session` runs a plan call after
call on it ([how to](../../docs/content/how-to/run-a-decode-step.md));
`execute` is one call of a new session.

* **Written** by one `gemm_tm` step, into the cache's own channel-major rows, every
  key outside the window left as it was: at positions given at run time
  (`index_copy_(2, pos, new)`, `k[:, :, pos] = new`), at fixed ones
  (`k[:, :, :n] = new`, `k[:, :, n:] = new`, `k.copy_(new)`). The projection
  that makes K or V is that same step if it has no bias and only index ops lie
  between. After RoPE, a bias or a norm, a second GEMM with the identity as its
  weight writes the values: `gemm_tm` starts its sum from the bias or from
  the cache's row, not both, and `rope` has no `cache_write`.
* **Position**: an integer tensor of consecutive places. It is checked before the first step
  runs, so a refused call changes nothing. One plan serves every
  position; the tables are budgeted over them all. What depends on the position
  alone (a mask, rotary rows) the host prepares: report kind `position`.
* **Home**: fixed DRAM rows, the same in every call, from the last row down
  (`allocate.homes`). In the banks a cache is held from call to call, or
  streamed like a spilled hand-over: held only where that costs less than what
  it pushes out (`memory.py` states the rule). The report's Caches section
  shows which, and the DRAM rows moved.
* **Two plans on one state** (a prompt and one token a call; a VLA's prefix
  and its action expert): `Session(plan, caches=other_session)`, by name, nothing
  copied, both sessions usable in any order. A module that only reads some of
  them, or is another module, is planned for them: `plan(graph, caches=other_plan)`
  gives it their rows (converted by a kernel step where a reader takes another
  order). `cat((cache, new))` reads the cache in place and writes a new buffer.

Limits, each refused with a message or left to the host, never computed wrongly:

* A position read as a number (`.item()`, `narrow` with it) is refused at capture.
* A cache read besides its update (its old contents), or updated twice in a
  call, stays on the host.
* Several batches: the cache is written through the identity GEMM.
* One plan a number of tokens; a plan cannot be shorter for a shorter call.
* `cache-unit.md` has no table type that is both filled and drained, which the
  append to a streamed cache needs: assumed, and flagged as a finding.
* The report counts each call by itself. When another plan's session takes its
  turn, held caches are drained and filled once more: not counted.
* A `cache_write` step is predicted by `gemm_tm`'s own count, to the cycle. The
  DMA's fill and drain of a streamed cache are in no cycle count, only in the
  report's memory time (below).

## Compute or memory bound

The report sets each step's predicted cycles against the time its DRAM traffic
takes (`bound.py`), and gives the DRAM rate below which memory bounds it. The
kernel choice counts both: each choice costs the longer of its arithmetic and
its DRAM time, plus 1% of the latter, so of two kernels as fast the one that
moves less runs. `--no-dram` (`plan(dram=False)`) weighs cycles only. The
`_blocked` kernels (`gemm_tm_blocked`, `conv1d_tm_blocked`, ...) are the ones it
finds: a fraction of a percent more cycles, the weights read once instead of
once a token or time step. DP3 moves 247 MiB, and 1,011 with `--no-dram`.

Where several kernels could run a step, the report counts the steps at which
another would take less time with DRAM counted, and lists those; `--choices`
lists every one. Each alternative is priced alone, the steps around it as they
are: its predicted cycles or its DRAM time, the longer, plus the cycles of the
conversions its row order needs, and the rows it sends through the host. Two
changed together, and what a change does to the other steps' banks, are not priced.

* **Rate**: 256 GB/s at 1.5 GHz, 171 bytes a cycle, reads and writes together:
  the platform the IPU paper assumes (four HBM4 channels), not a hardware
  figure. `--dram-gbs` and `--clock-ghz` change it.
* **Traffic**: a table not kept whole is fetched again at each repetition. How
  many there are depends on the banks it gets: a kernel's tables hook returns
  its row `walk`, the harness derives every window from it
  (`table_trace.wider_windows`, held to each emulator run), or its `[tables]`
  gives the one with which it is walked once (`once_jump_back`), and `memory.py`
  gives a table the wider one where that saves DRAM rows, a hand-over spilled for
  it counted.
  An output written in several passes is drained in each, counted the same way.
* **Not in it**: the wait for a first bank to fill, the DMA's setup, the host's
  own reads and writes. A streamed table is charged whole each time, the rows
  the kernel skips too: a step charged more than a row a cycle is marked `*`, its
  memory time an upper bound. The DMA moves a table's rows, not its last bank's empty
  ones, as `ARCH-crm.md` sizes a table; `cache-unit.md` sizes it in banks.

## Known gaps

Found by a review of the compiler against its contracts (the hardware specs,
`kernel.toml`, the harness's Chain) on 2026-12-16; the decisions on them are
the user's of 2026-12-17. Each is to be fixed by a stage of work.

### Memory: banks budgeted, not simulated

Stage 4 (2026-12-17) replaced the flat-XMEM gate. The emulator's XMEM stands
for DRAM: `allocate.py` gives every buffer its rows there, and the harness
binds each step's tables to them (`ReferenceModel.bind_tables`: a CR holds a
table ID, the access is `{table, offset}`). `memory.bank_scan` budgets the 16
banks of 1024 rows: a streamed table takes the banks its `jump_back` reaches
plus a prefetch bank (`Hardware.reach`: 500 -> 3, 3000 -> 4 by the decided
rule, `"strict"` for the worst alignment), the next step's first fetches
count, reads of one buffer in a step are one table (their rows and widest
walk, one prefetch), a multi-stage kernel's table takes its widest walk.
A table starts at its buffer's first bank (the hardware's rule, 2026-12-18):
a kernel reads a buffer in place from its first row only, so a slice past it
is a copy (`permute_rows`), a Linear whose readers take its feature
blocks apart is split (`rewrite.split_linear`), and a concatenation is a
`concat_rows` or `concat_groups` step that copies its two parts into a table of its own
(`patterns/concat.py`). Hand-overs stay resident in their banks under one
virtual table (the buffer) unless a linear scan spills them (furthest next use
times banks; a spill re-checks the steps from the buffer's writer on); the
harness may give it another 4-bit ID in each kernel (a retag: the rows stay
in their banks). A step over its banks by the next step's prefetch
only runs without it; one that does not fit with its hand-overs spilled fails
the allocation. Still open:

* the emulator does not model the banks: the budget is the compiler's count,
  and a run cannot catch a step that overruns it;
* a slice past a buffer's first row is a `permute_rows` copy that walks the
  rows before it: a word for each row it skips;
* a step whose smallest windows exceed the banks needs tiling, not built.

### Kernels the compiler cannot reach

* One query schema per op (`kernels/query_schemas.toml`, checked by
  `ipu_harness.schemas` at load): every conv kernel takes `cin`, `h_in`,
  `kh`, ...; depthwise ones are op `dwconv2d`. The conv pattern offers each
  `x_p64` / `y_p64`, so the P64 storage orders reach layout.
* Kernels whose tensors are named differently from the pattern's bindings
  are skipped by `selection._binds`: `conv1x1`, `conv3x3_relu(_cin1)`,
  `conv_first_layer`, the `conv_universal*`, `pointwise_conv_unified*` and
  `depthwise_conv_universal*` / `_tpl` entries. `depthwise_conv_stride2_16`
  is reachable (through a channel-major adapter).
* The conv pattern also offers each convolution to the channel-major
  kernels that compute it exactly (`pwconv2d_cm`, `dwconv2d_cm`,
  `conv2d_cm_s1`, `conv2d_cm_s2`, `conv2d_cm_cps`; pixels in the lanes, a
  zero pad ring of 1 or 2). Their hand-overs to each other stay resident;
  to and from the pixel-major kernels they are `cm_tm_convert` steps. Into
  `conv2d_cm_s2`'s 2x2 phase split, and between two pad rings, they are host
  copies (`cm_phase_split` is not routed). Not offered yet: `conv2d_cm_smallcout`, `se_cm`,
  `groupnorm_cm`, `maxpool2d_cm_cps`.
* A pattern declares every op it emits (`pattern(..., emits=...)`); the
  cycle fit sweeps exactly those (`patterns.emitted`).

### Selection and layout

* Layout weighs the kernels' fitted cycle models (`cost.py`,
  `data/cycles.json`): the fewest rows through the host first, then the
  least time, DRAM counted: host work only where no kernel
  configuration avoids it. A
  model predicts only inside the sizes it was fitted on, with at least three
  points a term and an error of at most 25 % (`cost.why_unusable`). A
  kernel with an exact cycle formula states it itself (`[kernel] cycles`,
  `cycles.py` in the kernel's folder, which the kernel's test holds to
  emulator runs), and that is its model, inside its sweep's sizes; the
  pixel-major convolutions and `permute_rows` predict it at any size
  (`cost.EXACT`). The data file keeps each model, the count of the points it
  was fitted on, their ranges and flag values, and the points themselves only
  where the model is fitted to them (`fit_cycles --measurements PATH` writes
  all of a run's). A variant
  it cannot predict ranks after the ones it can, by preference (`kernel.toml`
  `cost`).
* Selection maximises the nodes covered, then the fewest steps; it does not
  compare a fused step's cycles with the split steps', nor see layout cost.
* A hand-over is converted by one kernel or two in a row (`relayout.py`): whole
  rows in an order four nested loops step through, a range of rows, or rows
  repeated (`permute_rows`); several short vectors a row to or from one a row
  (`regroup_rows`); a map between channel-major and pixel-major, or tokens and
  channels exchanged (`cm_tm_convert`); a range of each token's features
  (`splice_lanes`). One that moves lanes otherwise (a channel shuffle of
  pixel-major rows) is a host copy.
* PBQP is exact on chains and trees, heuristic (RN) at a claim with three
  neighbours or more.
* A concatenation is offered in each storage a reader of it reads it in
  where no row holds elements of both parts: one block of rows each
  (`concat_rows`: tokens, channels of a channel-major tensor), or a block
  of each per token or time step (`concat_groups`: channels, the first
  part's a multiple of 128). Parts that share a row are joined by
  `splice_lanes`; three parts or more are joined two at a time.
* Attention over a batch (`[B, H, L, D]`, `B` > 1) is offered with Q and O
  folded (`[L, B H D]`) and stacked (`[B L, H D]`, what a Linear writes and
  reads), and a Linear's K^T / V^T a batch at a time, so the hand-overs stay
  resident (MobileViT).

### Legalisation and scope

* The rules run once, in a fixed order: no worklist, no fixpoint.
* An idiom (`idioms.py`) is matched whole, its constants held to their
  values.
* An explicit mask is added to the scores: by `attn_scores_hd` where every head
  and batch shares it, by a step of its own otherwise. The comparisons that
  turn a mask of booleans given at run time into numbers run on the host. A
  mask of numbers given at run time is limited to -1e30 on the host, where it
  enters: its `-inf`, or the lowest FP32 number, would not stay finite.
* 2 to 8 images run one at a time (`batches.py`): a step for each. A larger
  batch of images stays on the host.
* A convolution in groups, or a dilated one up to a 7-wide window, runs as a
  dense one whose other weights are 0: right, but it computes the zeros.
* `sin`, `cos` and an embedding's row lookup have no kernel: a time embedding
  or a token embedding is host work.
* A convolution whose patches overlap routed through a GEMM runs on the host.
* What KV caches can and cannot do: [KV caches](#kv-caches).
* The executor runs FP32 plans only.
