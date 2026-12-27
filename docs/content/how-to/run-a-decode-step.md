# Run a decode step with a KV cache

Plan one decode step of a language model with the model compiler
(`src/ipu-compiler`) and run it on the emulator, position after position,
with the K and V caches kept in XMEM.

## Write the step

The module takes one token (or `n` tokens) and the position, writes K and V
into its caches in place, and attends over the whole cache:

```python
class Step(nn.Module):
    def forward(self, x, pos, k_cache, v_cache):   # x [1, n, D], pos [n]
        q, k, v = self.project(x, pos)
        k_cache.index_copy_(2, pos, k)             # [1, kv heads, max_len, head dim]
        v_cache.index_copy_(2, pos, v)
        visible = torch.arange(max_len) <= pos[:, None]
        return self.attend(q, k_cache, v_cache, visible[None, None])
```

* The position is an integer tensor input, shape `[]` or `[n]`. It is given
  at run time: the same plan serves every position.
* The caches have a fixed length, `max_len`. Keys past the position are hidden
  by a mask made from the position.
* A cache is an input the module writes in place, or a registered buffer it
  mutates (then it is not an argument of `forward`).

Complete models (GQA with RoPE, GPT-2 style, a full LLaMA block, two layers)
are in `src/ipu-compiler/test/decode.py`.

## Plan it

From Python, with example inputs (the value of the example position does not
matter):

```python
from ipu_compiler.capture import capture
from ipu_compiler.planner import plan

covered = plan(capture(step.eval(), (x, pos, k_cache, v_cache)))
```

`covered.host_ops` lists what the host runs. In a decode step this is only
what the position alone decides: its mask and its rotary or position rows.

For a graph file, use the command line. `graphs/decode/llama_decode.pt2` is one
step of a small Hugging Face LLaMA with a `StaticCache` (its caches are
buffers). From the repository root:

```bash
bazel run //src/ipu-compiler:ipu_compiler -- "$PWD/src/ipu-compiler/graphs/decode/llama_decode.pt2" --tables
```

Add `--run` to run the graph file's example inputs: one call. To write the file
again (where `transformers` is installed), run `python export.py llama_decode`
in `src/ipu-compiler/graphs`.

## Run it position after position

A `Session` keeps the caches in the emulator's memory between calls. A cache
keeps the same rows of external memory from call to call and never goes through
the host; a cache too large for the banks is streamed from those rows.

```python
from ipu_compiler.execute import Session

session = Session(covered)                # check=True: each step against its golden
run = session.run([x0, torch.tensor([0]), k_cache, v_cache])   # first call: caches given
run = session.run([x1, torch.tensor([1]), None, None])         # then None: they stay
keys = session.state("k_cache")           # read a cache back
session.reset()                           # the caches as before the first call
```

* A buffer cache is never passed: `session.run([x, pos])`. It starts with the
  module's value, and `session.state` takes the buffer's name in the module.
* `run.outputs` and `run.passed` are as `execute` returns them.
  `execute(covered, inputs)` is one call of a new session.
* A position past `max_len` is refused.

## Prefill

A plan has a fixed number of tokens a call, so a prefill of `n` tokens is a
second plan, exported with `n` tokens. The decode session goes on with the
prefill session's caches, where they are:

```python
prefill = Session(covered_n)
prefill.run([prompt, torch.arange(n), k_cache, v_cache])
decode = Session(covered, caches=prefill)
decode.run([x, torch.tensor([n]), None, None])
```

Buffer caches work the same way: they are matched by their name in the module.

## A second plan on the same caches

A model whose parts are separate plans, such as a vision-language-action model
(a prefix run once, an action expert run at every flow step), gives one
session the other's caches:

```python
prefix_plan = plan(capture(prefix_model, prefix_example))
expert_plan = plan(capture(expert_model, expert_example), caches=prefix_plan)

prefix = Session(prefix_plan)
prefix.run([image_tokens, text, valid, positions, k0, v0])   # writes the prefix's keys
expert = Session(expert_plan, caches=prefix)
expert.run([noisy, time, valid, positions, None, None])      # appends its own
```

The two plans name their caches alike. `caches=prefix_plan` tells the expert's
plan which of its inputs or buffers are the prefix's caches and which rows
they are in, so it can read those it never writes in place. Nothing is copied
through the host. Both sessions stay usable: run the prefix again for the next
observation, then the expert. A complete model is `src/ipu-compiler/test/vla.py`.
