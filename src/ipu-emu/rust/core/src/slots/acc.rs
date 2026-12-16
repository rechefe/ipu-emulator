//! ACC slot handlers. Only its NOP is ported so far.

use crate::machine::Ipu;

/// NOP: nothing.
pub fn execute_acc_nop(_ipu: &mut Ipu) {}
