//! BREAK slot handlers (`break` is a keyword, hence `brk`).

use crate::machine::Ipu;

/// NOP: nothing.
pub fn execute_break_nop(_ipu: &mut Ipu) {}
