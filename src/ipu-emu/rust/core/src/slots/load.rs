//! LOAD slot handlers. Only its NOP is ported so far.

use crate::machine::Ipu;

/// NOP: nothing.
pub fn execute_load_nop(_ipu: &mut Ipu) {}
