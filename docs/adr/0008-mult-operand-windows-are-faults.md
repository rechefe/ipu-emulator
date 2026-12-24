# MULT operand windows are faults F-10 and F-11

_Status: accepted (2026-11-30). Amends [ADR 0005](0005-faults-follow-the-requirements.md): the fault list gains F-10 and F-11._

The FPGA's MULT accepts an `R_CYCLIC` start only within 3 of a multiple of 16, and a `MULT.VE` `ra_idx` only of 0 or 128, as the architecture spec does (`ARCH-stage-mult.md`, section 3.2); an unrestricted rotator would not fit (ipu-fpga ADR 0002, "MULT restricts its operand windows, and NaNs compare as NaN"). Where the specs and the FPGA disagree, the FPGA is correct. The emulator therefore faults where the FPGA's test bench refuses a kernel, so a kernel that runs on the emulator computes the same on the FPGA:

- **F-10**: a `MULT.RC.VV`, `MULT.RC.VE` or `MULT.RC.VS` whose start, the `rc_idx` LR value modulo 512, has a value modulo 16 of 4 to 12.
- **F-11**: a `MULT.VE` whose `ra_idx` LR value modulo 256 is not 0 or 128. `MULT.EE` reads a single element and keeps any `ra_idx`.

Both are found in the word's check phase from the forwarded LR values, as F-4 is, and are numbered after F-9 so the existing numbers keep their meaning. Their disabled behaviour is open (OQ-2), so clearing either enable bit is a configuration error, as for F-2 to F-6. The commit record schema accepts the two new IDs (version 1.2.0).
