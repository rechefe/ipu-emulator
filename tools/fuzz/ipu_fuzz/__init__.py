"""The emulator's differential fuzzer (planning/rust-port, D3 method 3, #345).

Random valid programs, with random CR, LR and XMEM presets, run on the Python
backend (the expected results) and the Rust backend of
:class:`~ipu_emu.reference.ReferenceModel`, compared bit for bit (D2, D11)
through the reference API only. The instructions it draws are those of
``instruction_spec.py`` that the Rust backend has ported, so its coverage
grows with every slot port. A failure is shrunk to a minimal program and
saved as a regression case (``tools/fuzz/corpus``). ``tools/fuzz/README.md``.
"""
