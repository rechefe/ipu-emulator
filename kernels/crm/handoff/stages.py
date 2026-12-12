"""handoff's two programs (issue #327): two consecutive kernels on one XMEM.

Stage 1 (produce.asm) writes the output table mid; stage 2 (consume.asm) reads
mid as its input where stage 1 left it, the in-place handoff, and writes y.
Both run with the kernel's [abi]; each is a kernel start (its LRs and vector
registers garbage, R_MASK all ones), and each sets the LRs it reads.
"""


def run(ctx):
    """Stage 1, then stage 2 on the same machine state."""
    ctx.run_stage("produce.asm")
    ctx.run_stage("consume.asm")
