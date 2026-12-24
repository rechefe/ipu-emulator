"""The model compiler's front half: a torch model covered by the kernel library.

``capture`` (torch.export, kernel-level ops kept whole), then the passes
``planner.plan`` runs:

* ``rewrite``: legalisation (attention split into the IPU's per-program ops,
  a fused Linear split by its readers, a patch convolution as a Linear);
* ``selection``: the cover of the graph by kernel steps, exact (patterns
  routed through the kernel registry);
* ``layout``: each step's variant, over the whole graph (PBQP);
* ``planner``: lowering (index-only ops elided, concatenations placed, the
  rest on the host, every seam named);

then ``allocate`` (every buffer's XMEM rows), ``memory`` (each step's tables
on the hardware banks, the DRAM traffic, the open hardware questions as
assumptions), ``execute`` (the plan on the emulator, through one Chain) and
``report``. Layout questions are answered by :mod:`ipu_compiler.storage`, on
index tensors through the kernels' own pack transforms.
"""
