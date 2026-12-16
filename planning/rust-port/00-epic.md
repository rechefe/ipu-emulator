# Epic: Port the Python tooling to Rust

## Goal

Rewrite the emulator, then the rest of the Python tooling, in Rust. Each Rust
package is validated against the Python implementation it replaces, and the
Python implementation is retired only after it passes the retirement gate
below. The kernel simulation interface (`ipu_emu.reference`, ADR 0004) behaves
identically, so kernels and their callers do not change.

This page records the decisions from the design interview (D1–D22). An
implementation issue links the decision it implements.

## Decisions

### Strategy

| # | Decision |
|---|----------|
| D1 | Rust runs beside Python while the port is in progress, and Python remains the oracle. Once a package passes the retirement gate (D14), its Python implementation becomes a thin shim over the Rust extension (PyO3) and is then deleted. |
| D6 | The work lands as a sequence of PRs, each one passing the differential tests (D3) for what it has ported. |
| D9 | The end state is every Python package in Rust: `ipu-emu`, `ipu-isa`, `ipu-as`, `ipu-harness`, `ipu-debug`, `ipu-gen` and the tools. Kernel content stays Python (D16). |
| D19 | Phase order: see [Phases](#phases). |

### Parity and validation

| # | Decision |
|---|----------|
| D2 | Parity means bit-exact architectural state, identical cycle counts, `Stats`, fault types and fault messages. It also covers the `CommitRecord` from `step()` and the trace (trace.v1 schema), since ADR 0004 makes both part of the contract. |
| D3 | Validation uses three methods. (1) The existing pytest suite runs against the Rust backend. (2) A differential harness runs every kernel and conformance case on both backends and compares commit records and final state step by step. (3) A fuzzer feeds random instruction streams to both backends. |
| D11 | Numerics are bit-exact or it's a bug. There is no ULP tolerance. Transcendentals call the same libm that CPython calls; where they still differ, that is documented as a platform dependency. `Fraction`-based NX8 code becomes exact integer arithmetic. Behaviours to reproduce exactly: float64 lanes stored as float32, `struct.pack_into` overflow (partial row write, then a fault), first-NaN-wins. |
| D18 | The Rust `ipu-as` and CLIs produce identical output bytes and identical diagnostic text, including the line and column. |
| D17 | The pytest suite stays as the behavioural contract and drives Rust through PyO3. Rust gets its own unit tests too. A package's Python tests may move to Rust only after its Python implementation is retired. |

### Build, selection and tooling

| # | Decision |
|---|----------|
| D4 | Rust is built in Bazel with `rules_rust`, so `bazel test //...` covers it. Crates are pinned in a lockfile. |
| D12 | The backend is selected by `--config=rust` (a Bazel define, like `--config=proto`), by `ReferenceModel(backend="rust")`, or by `IPU_EMU_BACKEND`. The default stays Python until the retirement gate passes. CI runs both backends. |
| D8 | Prototyping mode (`--config=proto`) is not ported: Rust runs the faithful model only. The benchmark compares Rust faithful against Python proto. |
| D21 | Rust gets the same discipline as Python, set up in the first scaffold PR: a pinned toolchain in `MODULE.bazel`; `rustfmt` and `clippy -D warnings` as Bazel tests next to `//tools:lint`; a Rust section in `docs/content/reference/code-conventions.md`; generated `.pyi` stubs for the PyO3 module, so `mypy_test` still type-checks its callers. |
| D13 | The target is Pyodide (a wasm32 build) and platform wheels built from Rust. Until those work, the Python emulator stays the portable fallback. |

### Instruction spec

| # | Decision |
|---|----------|
| D10 | `instruction_spec.py` stays the single source of truth. Rust decode and dispatch tables are generated from it at build time, the same way the SystemVerilog package is. The "one edit" tests extend to check the generated Rust: adding an instruction means one spec entry plus one Rust handler. |
| D15 | Once `ipu-gen` is ported (phase 7), the spec moves to a language-neutral TOML file read by Rust. Opcode-from-position becomes array order. This needs a new ADR to replace ADR 0001, plus CLAUDE.md edits. Until then, Python remains a build-time-only tool. |

### Scope boundaries

| # | Decision |
|---|----------|
| D7 | The emulator's public surface is the reference API (`ipu_emu.reference`, ADR 0004). Before the port, internal names that callers reach (`IpuState`, `ConfigurationError`, `DebugCallback`, `RunControl`, the `XMem` constants, …) are either moved onto the public API or listed as stable re-exports. In the end everything is ported (D9). |
| D16 | Kernel content stays Python: PyTorch `reference.py` golden models and the `gen.py` and `pack.py` plugins. "Port all" means all of the tooling, not the kernel content. |
| D20 | Golden outputs become a Bazel build step. Each kernel case gets an action that runs `reference.py` once on its seeded inputs and writes `golden.npz`, and the kernel test depends on that file, so it runs without torch. Bazel's cache, including the CI cache, reruns PyTorch only when the reference, the inputs or the parameters change. The goldens are build outputs, not checked-in baselines. For interactive `bazel run //kernels/... -- --case X`, PyTorch is called in-process (PyO3). This can land before the harness port. |

### Performance

| # | Decision |
|---|----------|
| D5 | The benchmark covers every kernel's default case, plus the existing `//tools/bench` cases, for both backends. It reports `cycles_per_s` and wall time (median over several repeats) and the speedup. It extends `//tools/bench`, and a checked-in Markdown report is regenerated by one `bazel run` command. |
| D22 | A one-time comparison runs both backends on the same machine (recording CPU model, cores and tool versions). The nightly `github-action-benchmark` series gets Rust lines, so both backends are tracked over time. |

### Retirement gate

| # | Decision |
|---|----------|
| D14 | A Python package is retired when all of the following hold, and then only with the owner's sign-off. (1) The default and nightly tiers pass on Rust. (2) Fuzzing finds 0 mismatches in 10M cycles (for tools that have no cycles, an equivalent differential corpus). (3) Rust is at least 10× faster on the benchmark. |

## Phases

1. **Emulator core and `ReferenceModel` in Rust.**
   - PR 1: scaffold (`rules_rust`, lint, conventions, the PyO3 module, the backend switch D12) and the public-surface cleanup (D7).
   - PR 2: ISA codegen of the decode tables (D10) and the machine state: register file, XMEM, CRs.
   - PR 3 onward: the slots, one PR each (`load`, `lr`, `cond`, `brk`, `mult`, `acc`, `aaq`, `aaq_exact`).
   - Then the cycle and commit engine, faults, stats, and the trace and alias observers.
2. **Differential harness, fuzzer and benchmarks** (D3, D5, D22). These start in phase 1 and grow with every slot PR. The golden build step (D20) can land in parallel.
3. **`ipu-isa` in Rust**: NX8 codecs, the trace schema, the spec view still generated from the Python spec.
4. **`ipu-as`**, with identical output bytes and diagnostics (D18).
5. **`ipu-harness`**, including the CLI, packing and the plugin and PyTorch bridges (D16, D20).
6. **`ipu-debug`**.
7. **`ipu-gen` and the tools.**
8. **Spec to TOML**, with a new ADR (D15).

Each package passes the retirement gate (D14) before its Python implementation is deleted.

## Risks

- **libm parity (D11).** If Rust and CPython use different libm functions or versions, activations can differ in the last bit. Compare them for every activation over an exhaustive float32 sweep early in phase 1.
- **PyO3 call overhead on `step()`.** If commit records are built eagerly, per-cycle Python calls can eat the speedup. Build them lazily, and offer a `run()` that stays in Rust.
- **Debug and observer callbacks into Python** (`observe_xmem_*`, `debug_run`) run once per event. Measure their cost; keep the batched fast path when no callback is attached.
