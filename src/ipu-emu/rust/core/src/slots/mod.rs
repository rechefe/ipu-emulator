//! The instruction handlers, one module per slot (`ipu_emu.slots`).
//!
//! A handler is `pub fn execute_<name>(ipu: &mut Ipu, <operands>: u32)`, named as
//! the instruction's `execute_fn` in `instruction_spec.py`, with one parameter
//! per operand, named exactly as the operand and in the same order (a leading
//! `_` marks one it ignores). `ipu-gen rust-tables` reads these modules: the
//! generated dispatch calls each handler, and a handler whose names differ
//! from the spec fails the build. An instruction with no handler here is not
//! yet ported.

pub mod aaq;
pub mod aaq_exact;
pub mod acc;
pub mod brk;
pub mod cond;
pub mod load;
pub mod lr;
pub mod mult;
