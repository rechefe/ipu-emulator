//! COND slot handlers: HALT and the PC advance of its NOP.

use crate::isa::INST_MEM_WORDS;
use crate::machine::{Halt, Ipu};

/// HALT: record the halt at this word, then move the PC past IMEM. COND runs
/// last, so the rest of the word has retired.
pub fn execute_halt(ipu: &mut Ipu) {
    ipu.halt = Some(Halt::Halted { pc: ipu.pc });
    ipu.pc = INST_MEM_WORDS;
}

/// NOP: advance the PC.
pub fn execute_cond_nop(ipu: &mut Ipu) {
    ipu.pc += 1;
}
