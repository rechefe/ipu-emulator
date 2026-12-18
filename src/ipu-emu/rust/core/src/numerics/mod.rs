//! The emulator's numerics, bit for bit as the Python emulator computes them
//! (D11): the activations, NX8 coding and FP32 lane arithmetic.
//!
//! `ipu_emu.numerics`, `ipu_emu.activations` and `ipu_isa.nx8` are the reference;
//! `//src/ipu-emu:test_rust_numerics` compares the two through
//! `ipu_emu.rust_model`.

pub mod activations;
pub mod lanes;
pub mod libm;
pub mod nx8;
pub mod repr;
