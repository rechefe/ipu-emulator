//! AAQ_EXACT slot handlers: the emulator-only `ACTIVATE.EXACT`
//! (`ipu_emu.slots.aaq_exact`, ADR 0007).
//!
//! `ACTIVATE.EXACT` applies one of the fifteen exact activations
//! (`numerics::activations::apply_activation`, with the default activation
//! parameters) to the active elements of the forwarded R_ACC (the DS half,
//! read at cycle start) and stores the row as 128 FP32 values (512 bytes) at
//! `CR[table_id] + LR[table_offset]`; inactive lanes are written 0. It is the
//! FP32 mode's store: in NX8 mode it is an `EmulatorError` before any lane
//! is evaluated (a program that uses it is refused when it is loaded into an
//! NX8-mode state, `ipu_emu.program_mode`).
//!
//! Two errors are Python's `OverflowError`, which nothing wraps: `math.exp`'s
//! range error from a lane's activation, and a finite result too large for
//! FP32 (`struct.pack`'s, `LaneCodec.store_acc`). The row is built apart from
//! XMEM, so either leaves XMEM as it was.

use crate::isa::fault;
use crate::machine::{Ipu, WordError};
use crate::numerics::activations::{ActivationParams, apply_activation};
use crate::numerics::lanes;
use crate::numerics::libm::MathError;
use crate::slots::aaq::{active, ds_of, r_acc};

/// `math.exp`'s `OverflowError` message.
const MATH_RANGE_ERROR: &str = "math range error";
/// `struct.pack`'s `OverflowError` message for a finite value beyond FP32.
const PACK_OVERFLOW: &str = "float too large to pack with f format";

/// The row `table_id` (a CR at cycle start) and `table_offset` (an LR,
/// forwarded) name, or `None` for F-6.
fn row(ipu: &Ipu, table_id: u32, table_offset: u32) -> Option<u64> {
    ipu.table_row(
        ipu.snapshot_cr(table_id),
        ipu.regs.lr[table_offset as usize],
    )
}

/// NOP: nothing.
pub fn execute_aaq_exact_nop(_ipu: &mut Ipu) {}

/// ACTIVATE.EXACT: the DS must be valid; F-6 for a row outside XMEM.
pub fn check_activate_exact(
    ipu: &Ipu,
    _activation_fn: u32,
    ds: u32,
    table_id: u32,
    table_offset: u32,
) -> Result<Option<u8>, WordError> {
    ds_of(ipu, ds)?;
    Ok(row(ipu, table_id, table_offset)
        .is_none()
        .then_some(fault::F6))
}

/// ACTIVATE.EXACT: exact activation of the active lanes, stored as one FP32
/// row.
pub fn execute_activate_exact(
    ipu: &mut Ipu,
    activation_fn: u32,
    ds: u32,
    table_id: u32,
    table_offset: u32,
) {
    if let Err(error) = activate(ipu, activation_fn, ds, table_id, table_offset) {
        ipu.error = Some(error);
    }
}

fn activate(
    ipu: &mut Ipu,
    activation_fn: u32,
    ds: u32,
    table_id: u32,
    table_offset: u32,
) -> Result<(), WordError> {
    if !ipu.wide() {
        return Err(WordError::Emulator(
            "ACTIVATE.EXACT is valid in FP32 mode only (ADR 0007)".to_string(),
        ));
    }
    let active = active(&ds_of(ipu, ds)?);
    let params = ActivationParams::default();
    // Every lane is activated before any is stored, as Python's list is
    // built before `store_acc` packs it: the first lane's error wins.
    let values = r_acc(ipu)
        .into_iter()
        .zip(active)
        .map(|(x, on)| {
            if !on {
                return Ok(0.0);
            }
            apply_activation(activation_fn, x, &params).map_err(|error| match error {
                MathError::Overflow => WordError::Overflow(MATH_RANGE_ERROR.to_string()),
            })
        })
        .collect::<Result<Vec<f64>, WordError>>()?;
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        let bits =
            lanes::pack_f32(value).map_err(|_| WordError::Overflow(PACK_OVERFLOW.to_string()))?;
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    // The check phase faulted F-6 on any other row; 0 is never reached.
    let row = row(ipu, table_id, table_offset).unwrap_or_default();
    ipu.store_row(row, &bytes);
    Ok(())
}
