//! COND slot handlers: branches, HALT, and the PC advance of its NOP
//! (`ipu_emu.slots.cond`). The compared registers are read at cycle start.

use crate::isa::INST_MEM_WORDS;
use crate::machine::{Halt, Ipu};

/// Go to `label` when `taken`, else to the next word.
fn branch(ipu: &mut Ipu, taken: bool, label: u32) {
    ipu.pc = if taken { label } else { ipu.pc.wrapping_add(1) };
}

/// BEQ: branch if equal.
pub fn execute_beq(ipu: &mut Ipu, reg1: u32, reg2: u32, label: u32) {
    let taken = ipu.lcr_half(reg1) == ipu.lcr_half(reg2);
    branch(ipu, taken, label);
}

/// BNE: branch if not equal.
pub fn execute_bne(ipu: &mut Ipu, reg1: u32, reg2: u32, label: u32) {
    let taken = ipu.lcr_half(reg1) != ipu.lcr_half(reg2);
    branch(ipu, taken, label);
}

/// BLT.S: branch if less than (signed 32-bit comparison).
pub fn execute_blt_s(ipu: &mut Ipu, reg1: u32, reg2: u32, label: u32) {
    let taken = (ipu.lcr_half(reg1) as i32) < (ipu.lcr_half(reg2) as i32);
    branch(ipu, taken, label);
}

/// BGE.S: branch if greater or equal (signed 32-bit comparison).
pub fn execute_bge_s(ipu: &mut Ipu, reg1: u32, reg2: u32, label: u32) {
    let taken = (ipu.lcr_half(reg1) as i32) >= (ipu.lcr_half(reg2) as i32);
    branch(ipu, taken, label);
}

/// BR: branch to the register's value.
pub fn execute_br(ipu: &mut Ipu, reg: u32) {
    ipu.pc = ipu.lcr_half(reg);
}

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
