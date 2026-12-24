# The compiler runs on the host only what no kernel can, without new ISA features

_Status: accepted (2026-12-23)._

`ipu_compiler` covers an exported model with the kernel library. What it supports is listed in [its README](../../src/ipu-compiler/README.md); these are the rules behind it.

**No activation function is added to `ACTIVATE.EXACT` for coverage.** Only a function that is `x` or `0` outside a range would qualify (`hardswish` does; `sin`, `cos`, `exp`, `clamp` and `leaky_relu` do not), and a seventeenth function would widen the selector and move every later field of the emulator's word. So `clamp`, `leaky_relu` and `hardswish` are rewritten as ReLU or ReLU6 of a scaled, shifted input, for bounds up to 1000 in size; the shift costs about 1e-4 absolute at that bound. `sin`, `cos` and embedding lookups are prepared ahead of time as weights.

**A kernel is written for work that cannot be prepared ahead of time, and otherwise the host does only what no kernel can.** A concatenation between two host ops runs on a kernel although it adds a transfer.

**A table starts at its buffer's first bank, never past it.** A range of rows is therefore copied into a table of its own (`permute_rows`), which reads the rows before the range at one cycle each.

**Cheaper to build beats faster where the result is exact.** A convolution in groups, or a dilated one up to a 7-wide window, runs as a dense one with zeros for the other weights, at up to `groups` times the work past 128 output channels; unequal padding is a concatenation with zeros; a Linear of several joined narrow features is the sum of a Linear of each; 2 to 8 images run one at a time.

**Two approximations are accepted.** `F.normalize` runs as an RMSNorm, which adds its epsilon inside the root where torch takes the larger of the norm and epsilon: the two differ only for vectors about as short as epsilon. A mask of numbers given at run time is limited to -1e30, since a kernel's input holds no infinity.

**A kernel states its exact cycle formula once** (`cycles` in `kernel.toml`, a function in the kernel's folder); its test holds it to measured runs and the compiler predicts with it. A kernel without one is predicted by a fit. The fitted models of the convolutions were up to 28% off and chose slower kernels.
