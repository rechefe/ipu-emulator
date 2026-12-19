# Differential fuzzer

The fuzzer runs random programs on the Python backend (the expected results) and the Rust backend of `ReferenceModel` and checks that both give the same results (planning/rust-port, D3 method 3; issue #345). It compares the two only through the reference API (`ipu_emu.reference`), bit for bit (D2, D11). Nothing has a tolerance.

## What a case is

A case has an element format, a program of up to 32 words, and presets: random CR and LR values and random XMEM bytes that the host writes before the program runs. Each word fills each slot instance with a random instruction, or leaves it `NOP`. Operand codes are random within their field, and about one in ten may be a reserved code, so the F-1 path is tested too.

Draws are biased so that the instructions run rather than only load:

- In nine cases in ten, every `ds` operand names a LOW half and every `qf` operand a HIGH half of a writable CR (not the constants CR0 and CR1), and the host presets each named half to a valid DS or QF (`ipu_isa.cr_halves`). The other cases name any half and keep its reset or random value, which a word mostly refuses with `CrContentError`.
- An NX8 program leaves the FP32-only `ACTIVATE.EXACT` out in nine cases in ten. In the tenth `load_program` refuses it.

The instructions come from `instruction_spec.py` (the `ipu_isa` view), limited to the ones the Rust backend has ported. Nobody lists them by hand. The ported list is the Rust backend's own load-time check: `ipu_fuzz.pool.rust_ported` loads a one-word program for each instruction and treats `NotYetPortedError` as "not ported". When a slot ticket adds a Rust handler, the pool grows with no edit here. `//tools/fuzz:test_fuzzer` checks that the pool is exactly the spec's instructions that have a handler in `src/ipu-emu/rust/core/src/slots/`.

## What is compared

The fuzzer runs the two models in lock step and stops at the first difference:

1. `load_program`: its result, or its error type and message.
2. Each `step()`: the whole commit record, or the error type and message.
3. `status` after each step.
4. `stats()` at the end. A float is compared by its bits.
5. Presets, and the final registers plus every XMEM range that was preset or written. These are compared only once both backends have ported the host's register and XMEM access. Until then the report says they are not compared yet, and a case listing marks each preset `(not applied: not ported)`.

Only the errors `step()` documents count as behaviour: `ConfigurationError`, `EmulatorError` itself, `RegisterIndexError`, and `OverflowError` (an `ACTIVATE.EXACT` result outside FP32's range, 2.6.0). When both backends raise the same type with the same message, they agree. An `OverflowError` counts only from `step()`: from a preset or `load_program` it propagates. Any other exception, `NotYetPortedError` included, is a bug in a backend or in the fuzzer. It propagates and fails the run, even when both backends raise it.

A case ends at HALT (`halt`), at a fault (`fault`), when both backends refuse a load or a step with the same `ConfigurationError` (`raised`), after 4096 words (`limit`), or at the first difference (`diverged`). Each campaign's summary counts its cases by ending. A case refused at load compares 0 cycles. After 100 such cases in a row the campaign fails (`StalledCampaignError`) instead of running until the test times out.

Rust runs only the faithful model (D8). Every fuzz target sets `IPU_EMU_PROTOTYPING=0`, so the Python backend runs the faithful model under `--config=proto` too.

## Targets

| Target | Tier | What it runs |
|---|---|---|
| `//tools/fuzz:test_fuzz_short` | Default | Seed 345 by default, 20,000 cycles (about 15 s) |
| `//tools/fuzz:test_fuzz_nightly` | Heavy (`enormous`, tagged `nightly`) | Seed 1 by default, the whole 10M-cycle retirement gate (D14), in 32 chunks over 16 shards |
| `//tools/fuzz:test_fuzz_corpus` | Default | Every case in `corpus/`, on both backends |
| `//tools/fuzz:test_fuzzer` | Default | The pool, determinism, the draws' reach (every instruction retires), and a faked divergence (a stub backend) shrunk, reported and saved |
| `//tools/fuzz:mypy`, `//tools/fuzz:ruff` | Default | Type check (strict) and lint |

Each campaign logs its seed, its cases, how they ended, the cycles it compared, its share of the 10M-cycle gate, the instructions in its pool, how many times and in how many cases each one was in a word that retired, and what it compared. `//tools/fuzz:test_fuzzer` pins the reach on seed 345's first 300 cases: every pool instruction retires, `LD.LUT`, `ACTIVATE.QUANTIZE` and `ACTIVATE.EXACT` each in at least 10 cases, and fewer than half the cases end `raised`.

Each chunk of a campaign target also prints the cycles it measured and writes them to `fuzz-chunk-<k>.json` in the test's undeclared outputs: the seed, the chunk number, the first case, the cases, the measured cycles, the mismatches and the case endings. To get the nightly total, sum the 32 chunk files (if Bazel zipped the outputs, unzip each shard's `outputs.zip` first):

```bash
jq -s 'map(.cycles) | add' bazel-testlogs/tools/fuzz/test_fuzz_nightly/shard_*_of_16/test.outputs/fuzz-chunk-*.json
```

When all 32 chunks pass, that total is at least 10,000,000 cycles with 0 mismatches. Nothing adds up cycles across nights.

The seed is a default: `--test_env=IPU_FUZZ_SEED=<n>` runs another one. A dated seed gives each night new cases that anyone can reproduce from the log:

```bash
bazel test --config=full --test_env=IPU_FUZZ_SEED=$(date +%Y%m%d) //tools/fuzz:test_fuzz_nightly
```

A nightly shard runs 2 chunks of 312,500 cycles. That takes about 8 minutes at the roughly 1,400 cycles per second the short target shows, plus at most 5 minutes of shrinking on a mismatch. The `enormous` timeout is 60 minutes. If the backends get much slower, raise `IPU_FUZZ_CHUNKS` or `shard_count` in `BUILD.bazel`.

## Determinism

Case `k` of seed `s` is drawn from its own generator, seeded with `(s, k)`. The same seed, the same pool and the same build always give the same cases. Chunk `c` of the nightly target starts at case `c * 2**32`, so no two chunks run the same case.

## Running it

```bash
bazel run //tools/fuzz:fuzz -- --seed 7 --cycles 200000     # a campaign
bazel run //tools/fuzz:fuzz -- --replay tools/fuzz/corpus/*.json
```

With no budget given, a campaign runs 100 cases. The exit status is 1 on a mismatch.

## When it fails

Before shrinking, the campaign prints the unshrunk divergence, its seed and case number, and the case to stderr, and flushes it. A timeout during the shrink cannot lose the failure: `(seed, case)` reproduces it.

The failing case is then shrunk greedily. The shrinker drops presets, then runs of words, then single ops, then lowers operand codes, then tries the pool's first element format, keeping each change that still fails. It stops after 2,000 tries or 5 minutes, whichever comes first, and then reports the smallest failing case so far, saying which budget ran out. The failure report gives:

- the seed and the case number;
- the first differing cycle, the phase and the field, for example `first difference at cycle 2 (step), field record.pc_after: python=1024 other=1025`;
- the shrunk case: its format, presets and program, as assembly.

The shrunk case is saved as a case file:

- `bazel run //tools/fuzz:fuzz` saves it straight into `tools/fuzz/corpus/` in the workspace. Rename it to say what it covers.
- `bazel test` saves it to the test's undeclared outputs, `bazel-testlogs/tools/fuzz/<target>/test.outputs/` (a sharded target: `<target>/shard_<n>_of_<m>/test.outputs/`). Copy it into `tools/fuzz/corpus/` yourself (see "Corpus").

## Corpus

`corpus/` holds the regression cases, one JSON file each, and `//tools/fuzz:test_fuzz_corpus` runs every one in the default tier. A case file looks like this:

```json
{
 "version": 1,
 "origin": {"seed": 345, "case": 17, "divergence": "first difference at ..."},
 "format": "nx8",
 "registers": [["cr", 4, 305419896]],
 "xmem": [[4096, "00ff"]],
 "program": [[], [["cond", 0, "HALT", {}]]]
}
```

Each word is a list of ops, written as `[slot, instance, mnemonic, {operand: code}]`. An empty list is an idle word. A case names each op by mnemonic and operand name, never by opcode, so it keeps its meaning when the spec gains an instruction. `origin` is for people to read; the test does not use it.

To add a case:

1. Copy the saved file into `tools/fuzz/corpus/`. Give it a name that says what it covers, for example `acc-stride-reserved-code.json`.
2. Run `bazel test //tools/fuzz:test_fuzz_corpus`. It fails until the Rust backend is fixed.
3. Commit the case with the fix.

You can also write a case by hand, in the same format.
