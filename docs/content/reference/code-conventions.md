# Code conventions

These rules say how code in this repository is written. Reviewers cite a rule by its section instead of a preference; people and agents read the same page.

Each rule names what checks it. **Review** means no tool checks it: the reviewer owns it ([Code review](code-review.md)). The ISA rules (opcodes from position, one source of instruction metadata, handler argument names) and the docs conventions are in `CLAUDE.md`, "Key Constraints", and in [ADR 0001](https://github.com/rechefe/ipu-emulator/blob/master/docs/adr/0001-isa-package-is-the-single-source-of-truth.md); this page does not repeat them.

## Modules

| Rule | Why | Checked by |
|---|---|---|
| Prefer deep modules: a small interface over a lot of behaviour. | A caller learns little and gets a lot; the module can change inside without breaking callers. | Review |
| One responsibility per package. | A package with one job has one reason to change. | Review |
| Dependencies point one way and are declared in the target's Bazel `deps`. | A cycle makes packages impossible to test, build or replace alone. | Bazel `deps` (an import outside them fails in the sandbox); `//tools:test_import_graph` checks package edges |
| No function-level imports to dodge an import cycle. | A lazy import hides a cycle instead of removing it. Move the shared code to the lower package instead. | Review |
| Files stay under about 600 lines. A file over the limit is split along a seam, not by moving code into a `utils` module. | Long files hold several responsibilities; a `utils` module is a second place with no responsibility at all. | Review |

## Functions

| Rule | Why | Checked by |
|---|---|---|
| About 60 lines at most. | A function that fits on one screen can be read and tested as one unit. | Ruff, with the thresholds in `ruff.toml`: `C901` (complexity above 10), `PLR0912` (more than 12 branches), `PLR0915` (more than 50 statements), `PLR0913` (more than 6 arguments) |
| No flag arguments (`run(x, fast=True)`). Write two functions, or pass a strategy object. | A flag means the function does two things; every caller pays for both. | `PLR0913` caps the argument count; the flag itself is Review |

`ruff.toml` is the only home of these thresholds. A PR that changes one updates this table.

Files that broke a complexity rule before the rules existed are listed under `[lint.per-file-ignores]` in `ruff.toml`, grouped by the epic that removes them. Do not add entries; fix the code instead.

## Access

| Rule | Why | Checked by |
|---|---|---|
| Do not use another module's `_private` names. Add a public function to the owning module instead. | A private name carries no promise; its owner changes it without looking for callers. | Review (the import-graph test covers package edges, not names) |

## Types and docstrings

| Rule | Why | Checked by |
|---|---|---|
| Type hints on every public function. | Types document the interface and let mypy find mistakes before a test runs. | `mypy_test` targets (`tools/typecheck.bzl`) where a package has one; Review elsewhere |
| A package with a `mypy_test` stays clean; one declared `strict = True` stays clean in strict mode. Strict mode comes first to `ipu_isa` and the reference-model API. | A type check that is allowed to fail stops being read. | `bazel test --test_tag_filters=typecheck //...` |
| Google-style docstrings (`Args:`, `Returns:`, `Raises:`) on public modules, classes and functions. | One format reads the same everywhere and renders in the docs. | Review |

## Errors

| Rule | Why | Checked by |
|---|---|---|
| Two kinds of error. A hardware fault (F-1 to F-9, see [Faults](../requirements/faults.md)) carries a fault ID and has an enable bit. A configuration error is raised at setup time, or, for a CR content no layout allows, in the check phase of the word that reads it, before any of its writes ([ADR 0007](https://github.com/rechefe/ipu-emulator/blob/master/docs/adr/0007-operational-aaq-and-nx8.md)). Both derive from `IpuError`. | Callers tell a faulting program from a wrong setup by type alone. | Review |
| No `assert` for input validation. Raise an exception. | `python -O` removes every `assert`. | Review |
| No bare `except Exception: pass`. | It hides the fault the test or the user needs to see. | Review |

## Tests

| Rule | Why | Checked by |
|---|---|---|
| Test through public interfaces, not private helpers. | A test of a private helper breaks on every refactor and proves nothing about the interface. | Review |
| Expected values come from an independent source: a hand-written table, a reference implementation, `ml_dtypes`. Never from the code under test. | A value computed by the code under test only proves the code agrees with itself. | Review |
| Put a test in the default tier unless it repeats coverage a default-tier test already gives, or takes more than about 2 minutes on CI. Then it goes in the heavy tier (`size = "enormous"`). | The default tier runs on every pull request and must stay fast; the heavy tier runs nightly. | Review |

The two tiers:

| Tier | Holds | Command |
|---|---|---|
| Default | Every test except size `enormous`. CI runs it on every pull request. | `bazel test //...` |
| Heavy | Size `enormous` tests. Runs nightly. | `bazel test --config=full //...` |

Run the heavy tier before review when a change touches code that only heavy-tier tests exercise.

## Changes

| Rule | Why | Checked by |
|---|---|---|
| A refactor PR changes no output, and its description says how that is proven (golden tests, or the full suite with digests). | A reviewer cannot check by reading that a large refactor kept behaviour. | Golden tests; the PR template asks for the proof |
| A behaviour change is its own PR, labelled `behaviour change`. | Mixed into a refactor, a behaviour change goes unnoticed. | Review; the PR template asks for the label |

The [PR template](https://github.com/rechefe/ipu-emulator/blob/master/.github/pull_request_template.md) asks for both; [Code review](code-review.md) says what the author and the reviewer check.

## Baselines

A baseline is a checked-in file that pins today's output. Its test fails on any change. The baselines are how a refactor PR proves it changes no output. A package keeps its baselines in `test/baselines/`, with the scripts that rewrite them beside them:

| Baseline | Location | Update target |
|---|---|---|
| Assembled-program digests | `src/ipu-as/test/baselines/asm_digests.json` | `//src/ipu-as:update_asm_digests` |
| Field names, emulator field maps, enum descriptors | `src/ipu-as/test/baselines/*.json` | `//src/ipu-as:update_decode_snapshots` |
| Disassembly text | `src/ipu-as/test/baselines/disassembly/` | `//src/ipu-as:update_disassembly_snapshots` |
| SV package golden | `src/ipu-gen/test/baselines/ipu_instr_pkg.sv`, plus the `EXPECTED_LOCALPARAMS` table in `test_sv_package_golden.py` (edited by hand) | `//src/ipu-gen:update_sv_golden` |
| Generated artifacts | `src/ipu-gen/test/baselines/generated/` | `//src/ipu-gen:update_generated_artifacts` |
| The ISA view as JSON, and the F-1 table of the faults requirements page | `src/ipu-isa/test/baselines/spec_snapshot.json`, `docs/content/requirements/faults.md` | `//src/ipu-isa:update_isa_baselines` |
| Conformance suite (programs, setups, expected traces) | `src/ipu-isa/conformance/` | `//src/ipu-emu:update_conformance` |
| The check command's JSON output (v1), the VS Code extension's contract | `src/ipu-as/test/baselines/check_json_v1.json` | none: a difference is a contract change; the test writes the new file to its undeclared outputs to copy over |
| The assemble command's error output over the check corpus | `src/ipu-as/test/baselines/cli_assemble_errors.json` | none: the test writes the new file to its undeclared outputs to copy over |
| Formatter output (the extension's corpus in full, every kernel as digests) | `src/ipu-as/test/baselines/format/` | `node vscode-ipu-asm/test/record-format.js` |
| Debugger TUI screens | `src/ipu-debug/test/baselines/tui/` | none: recorded once, before E08-08; edited by hand |

`tools/update_baselines.sh` runs every update target and then lists the baseline files that changed. A kernel of `kernels/` has no baseline file: its tests hold every case to its golden (`kernel.toml`, `[golden]`), and its `:assemble_<name>` writes its program. The timing tests have no baseline file: their expected values are code, changed by hand in the behaviour PR that changes the timing rule.

| Rule | Why | Checked by |
|---|---|---|
| A PR labelled refactor modifies no baseline file. | An unchanged baseline is the proof that the refactor changes no output. Regenerating a baseline to make a refactor pass hides the change it was there to catch. | Review; the PR template asks for it |
| A PR labelled `behaviour change` regenerates only the baselines it means to change. Its description says why each one changed, in one sentence. | The reviewer reads each baseline diff as the effect of the change. | Review; the PR template asks for the list |
| Every `*_WIDTH` localparam of the SV package stays identical to the base, or the PR calls the change out as breaking. `tools/sv_localparam_diff.sh <base-ref>` prints nothing when they are identical. | Each width is wire format for the downstream RTL repository (`CLAUDE.md`, "Generated SystemVerilog Package"). | `//src/ipu-gen:test_sv_package_golden`; the diff script; Review |
| A new update target is added to `tools/update_baselines.sh`. | One command must regenerate every baseline. | `//tools:test_update_baselines` |

## Words

| Rule | Why | Checked by |
|---|---|---|
| Use the terms in the [Glossary](glossary.md) (`GLOSSARY.md`). Avoid the alternatives it lists, in new code and in docs. | One name per concept; a different word makes a reader look for a different thing. | `//tools:test_glossary_adoption` for the hand-written docs (avoided terms outside code; counts in `tools/glossary_baseline.json` may only go down); review for code |
| Architecture decisions live in [`docs/adr/`](https://github.com/rechefe/ipu-emulator/tree/master/docs/adr). Code does not contradict an accepted ADR; a change of decision is a new ADR. | Decisions stay findable and are not re-argued in every PR. | Review |

## Tooling

| Task | Command |
|---|---|
| Format | `bazel run //tools:ruff -- format` |
| Fix lint automatically | `bazel run //tools:ruff -- check --fix` |
| Check lint and format | `bazel test --test_tag_filters=lint //...` (or `bazel test //tools:lint`) |
| Type-check | `bazel test --test_tag_filters=typecheck //...` |
| Lower the glossary baseline after removing avoided terms from the docs | `bazel run //tools:glossary_baseline` |
| Refresh the dependency lock after editing a `pyproject.toml` | `bazel run //tools:update_requirements_lock` |

A commit that only reformats code goes into `.git-blame-ignore-revs`, with a comment naming the change; `git config blame.ignoreRevsFile .git-blame-ignore-revs` makes `git blame` skip it. Runtime dependencies are also listed in the package's `deps.bzl`; `//tools:test_deps_consistency` fails if the two disagree.

## Rust

The emulator is being ported to Rust (`src/ipu-emu/rust/`). Python stays the default backend and the reference: the Rust backend must match it bit for bit through `ReferenceModel`.

| Rule | Why | Checked by |
|---|---|---|
| The ISA reaches Rust only through generated code. `ipu-gen rust-tables` writes `isa.rs` (word layout, every instruction) and `dispatch.rs` (which instructions have a handler) from `instruction_spec.py` at build time. Never write an opcode, a field position or an instruction table by hand. | `instruction_spec.py` is the single source of truth ([ADR 0001](https://github.com/rechefe/ipu-emulator/blob/master/docs/adr/0001-isa-package-is-the-single-source-of-truth.md)). | `//src/ipu-gen:test_one_edit_generators`; `//src/ipu-emu:test_one_edit_end_to_end` |
| A handler is `pub fn execute_<name>(ipu: &mut Ipu, <operand>: u32, ...)` in `core/src/slots/<slot>.rs` (`brk.rs` for the BREAK slot), where `execute_<name>` is the spec's `execute_fn` and the operands are named and ordered as in the spec. A leading `_` marks an unused parameter. An instruction with no handler is not yet ported: `load_program` raises `NotYetPortedError`. An instruction with a Python fault predicate (`check_<name>`) has a Rust one, `pub fn check_<name>(ipu: &Ipu, <operand>: u32, ...) -> Option<u8>` (the fault id), under the same naming rule, or `-> Result<Option<u8>, WordError>` when the Python one can raise (`check::IntoCheck`: an invalid CR content, `CrContentError`, which undoes the LR writes, or an operand naming no register, `RegisterIndexError`, which keeps them); the generated `dispatch::check` runs it in the check phase. Helper functions take neither prefix. | The operand names are the contract between the spec and both emulators. | The generator, at build time (`//src/ipu-emu/rust:isa_tables`); `//src/ipu-gen:test_rust_tables`; a predicate missing on one side: `//src/ipu-emu:test_rust_backend` |
| Python reaches Rust only through `ipu_emu.rust_model`, which wraps the PyO3 module `ipu_emu._native`. The extension's `.pyi` stub is generated from the built module, never written by hand. | One seam to keep in parity; callers stay type-checked. | `//src/ipu-emu:mypy_backends`; `//src/ipu-emu:test_rust_backend` |
| The core crate (`ipu_emu_core`) has no crates.io dependencies. Only the PyO3 crate and `stubgen` use crates, pinned in `src/ipu-emu/rust/Cargo.lock`. | The "one edit" test compiles a copy of the core crate with plain `rustc`. | `//src/ipu-emu:test_one_edit_end_to_end` |
| A run builds no per-cycle Python object. Commit records are built only when asked for: by `step()`, or by `run()` with a trace. | The point of the port is speed. | Review |
| Every program an emulator test runs (`src/ipu-emu/test/`) is replayed through `ReferenceModel` on both backends, which must agree bit for bit on the result or error of each host call, each commit record and the status; after the run, on `Stats`, the flags, the fault enables, the tables, the trace header, IMEM, every register, the XMEM and metadata written, and the XMEM observers. A program at parity is one in which all of these were compared. A program with an instruction or a host input Rust has not ported is skipped, never failed. A program whose records all agreed but some of whose reads after the run Rust refuses is "passed (partial)": listed with those reads, not counted at parity. A run the Python replay does not end as the test did (status or a `Stats` counter) is a capture the replay cannot reproduce: reported, not judged. Each test log ends with the coverage: programs at parity, partial, skipped (and what blocked them), failed and not judged. | A port is checked by every existing test, with no test rewritten (D3). | The parity replay (`src/ipu-emu/test/conftest.py`); `//src/ipu-emu:test_parity_replay` |
| Every kernel's default case (every kernel, template and registry entry, in each of the case's formats) and every conformance case run through `LockstepModel` (`src/ipu-emu/test/parity_lockstep.py`), a `ReferenceModel` that runs the Python and the Rust backend side by side and compares, bit for bit, the result or error of every host call, every commit record of `step` and `run`, the observers' reports, the alias profile and, after each run, IMEM, every register and the XMEM and metadata written. The kernel's own check against its reference must pass too, and each backend's conformance trace must be the stored one. No tolerance, no skip: a difference is a Rust bug. | The harness and the conformance suite reach states the emulator tests do not (multi-stage kernels, sticky flags across stages, tables). | `//kernels:test_backend_parity` (default cases that run under 10 s side by side), `//kernels:test_backend_parity_nightly` (the rest, heavy tier); `//src/ipu-emu:test_conformance_backends`; CI runs the default tier with `--config=rust` too |
| Float results are bit-exact with Python ([D11](#rust-numerics)): the same double operations in the same order, Python's comparison semantics (`max(a, b)` keeps `a` unless `b > a`), first-NaN-wins lane arithmetic (`numerics::lanes`), and the C math library only through `numerics::libm`, never `f64::exp`, `powf`, `tanh` or the like. | LLVM rewrites math intrinsics and recognised libm calls (`pow(2.0, x)` becomes `exp2(x)`, which differs in the last bit); `libm` calls through an opaque function pointer, as CPython's `math` calls the same functions. | `//src/ipu-emu:test_rust_numerics` (heavy tier: `:test_rust_numerics_sweep`) |
| Code is `rustfmt`-clean and `clippy -D warnings`-clean. | The same discipline as ruff for Python. | `//tools:rust_lint` (also at build time) |

| Task | Command |
|---|---|
| Select the backend | `ReferenceModel(backend="rust")`, `IPU_EMU_BACKEND=rust`, or `bazel test --config=rust ...` (the build default), in that order of precedence |
| Format | `bazel run @rules_rust//:rustfmt -- //src/ipu-emu/rust:all` |
| Check format and clippy | `bazel test //tools:rust_lint` |
| Refresh the crate lock after editing `src/ipu-emu/rust/Cargo.toml` | `bazel run @rules_rust//tools/upstream_wrapper:cargo -- generate-lockfile --manifest-path "$PWD/src/ipu-emu/rust/Cargo.toml"` |

### Rust numerics

The activations call `exp`, `tanh`, `erf`, `log1p` and `pow` from the C math library (libm), as CPython's `math` does. Their results are not specified to the last bit: they can differ between libm implementations, versions and CPU feature levels (glibc picks an FMA variant at load time). Inside one Python process the Rust extension and CPython resolve the same libm, so they agree on every platform; that is a platform dependency, not a tolerance. Two things are not covered by it: a Rust binary run outside Python (`cargo test`, a future wheel with its own libm), and a CPython whose `math` does not call libm (the repository's CPython 3.10 calls it for each of these; check with `nm -D libpython3*.so` when the interpreter changes).

Same libm does not mean same symbol. The repository's CPython was built against an old glibc, so it binds the oldest symbol versions (`exp@GLIBC_2.2.5`, `pow@GLIBC_2.2.5`); the Rust extension, linked on the build host, binds the newest (`exp@GLIBC_2.29`, `pow@GLIBC_2.29`). Since glibc 2.29 the old versions are wrappers that only add `errno` handling around the same code, so the values agree (checked on glibc 2.39 over every 97th FP32 input). A libm whose symbol versions differ in value would break that agreement; it is part of the platform dependency above. The opaque function pointer matters: when LLVM rewrote `pow(2.0, x)` into `exp2(x)`, `exp2` differed from `pow` in the last bit (for example the FP32 input `0xbf4ac8c5`, about -0.792, gives `0x3feffb5c261f608e` from `pow`, `...608f` from `exp2`), and `test_rust_numerics` caught it.

| Test | Inputs | Tier |
|---|---|---|
| `//src/ipu-emu:test_rust_numerics` | every activation on ~200,000 FP32 inputs (edges, two full sign-exponent-mantissa grids, random); NX8 decode of every format, code and 16 scales; NX8 encode of every format at every rounding boundary; lane arithmetic and FP32 rounding | default |
| `//src/ipu-emu:test_rust_numerics_sweep` | every activation on 2^26 FP32 inputs (every 64th pattern); widening of every FP32 pattern | heavy |
| `//src/ipu-emu:test_rust_numerics_exhaustive` | every activation on every FP32 pattern (about 14 CPU-hours) | manual |

## Performance

| Rule | Why | Checked by |
|---|---|---|
| Pure Python and numpy. Speed comes from vectorising and from better data structures, not from compiled extensions. The one exception is the emulator's Rust port ([Rust](#rust)). | Every contributor can read, debug and build the code. | Review |
| A PR that claims a speed change pastes the `bazel run //tools/bench:bench -- --quick` table from before and after the change; a PR that changes only the emulator may paste the `bazel run //src/ipu-emu:bench_emulator -- --quick` table instead (the PR template's Performance section). | A speed-up without numbers cannot be checked or kept. The nightly history (`tools/bench/README.md`) shows slow drift. | Review |
