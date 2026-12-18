//! BREAK slot handlers (`ipu_emu.slots.brk`; `break` is a keyword). A handler
//! that fires sets `Ipu::broke`. The model's step and run never evaluate the
//! BREAK slot (Python's `honour_break=False`); a debugger's run will.

use crate::machine::Ipu;

/// NOP: nothing.
pub fn execute_break_nop(_ipu: &mut Ipu) {}

/// BREAK: unconditional break.
pub fn execute_break(ipu: &mut Ipu) {
    ipu.broke = true;
}

/// BREAK.IFEQ: break if the LR, at cycle start, equals the immediate.
pub fn execute_break_ifeq(ipu: &mut Ipu, reg: u32, value: u32) {
    if ipu.snapshot_lr(reg) == value {
        ipu.broke = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn break_fires() {
        let mut ipu = Ipu::default();
        ipu.begin_word();
        execute_break(&mut ipu);
        assert!(ipu.broke);
        ipu.begin_word();
        assert!(!ipu.broke, "a new word clears the break");
    }

    #[test]
    fn break_ifeq_fires_only_when_the_cycle_start_lr_matches() {
        let mut ipu = Ipu::default();
        ipu.regs.lr[3] = 42;
        ipu.begin_word();
        execute_break_ifeq(&mut ipu, 3, 41);
        assert!(!ipu.broke);
        execute_break_ifeq(&mut ipu, 3, 42);
        assert!(ipu.broke);
    }

    #[test]
    fn break_ifeq_ignores_an_lr_written_this_word() {
        let mut ipu = Ipu::default();
        ipu.begin_word();
        ipu.set_lr(3, 42);
        execute_break_ifeq(&mut ipu, 3, 42);
        assert!(!ipu.broke);
    }

    #[test]
    fn break_nop_does_nothing() {
        let mut ipu = Ipu::default();
        ipu.begin_word();
        execute_break_nop(&mut ipu);
        assert!(!ipu.broke);
    }
}
