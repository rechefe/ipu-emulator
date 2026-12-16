//! `ipu_emu._native`: the Rust reference model, for `ipu_emu.rust_model`.
//!
//! The boundary is narrow on purpose: the model's state never crosses it, and
//! a run stays in Rust. A commit record becomes Python data only when Python
//! asks for it ([`NativeModel::step`], [`NativeModel::take_records`]), as plain
//! tuples that `ipu_emu.rust_model` turns into `ipu_emu.commit.CommitRecord`.
//!
//! Errors are built-in exceptions, so the generated stub needs no class of
//! its own (abi3 cannot subclass an exception): `ValueError(message)` is a
//! configuration error, `NotImplementedError(slot, mnemonic, pc)` a program
//! that uses an instruction not ported yet (the first word that uses it).

use ipu_emu_core::{CommitRecord, LoadError, Model};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;

/// A configuration error, as `ValueError(message)`.
fn config_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// An op of a record: (slot, mnemonic, ((operand, value), ...), emulator_only).
type SlotOpTuple = (&'static str, &'static str, Vec<(&'static str, u32)>, bool);

/// A record: (cycle, pc_before, pc_after, slots, outcome, fault), the fault
/// being (F-n's n, pc) or None.
type RecordTuple = (
    u64,
    u32,
    u32,
    Vec<SlotOpTuple>,
    &'static str,
    Option<(u8, u32)>,
);

fn record_tuple(record: &CommitRecord) -> RecordTuple {
    let slots = record
        .slots
        .iter()
        .map(|op| {
            let slot = op.instruction.slot;
            (
                slot.name(),
                op.instruction.mnemonic,
                op.fields().collect(),
                slot.emulator_only(),
            )
        })
        .collect();
    let fault = record.fault.map(|fault| (fault.id, fault.pc));
    (
        record.cycle,
        record.pc_before,
        record.pc_after,
        slots,
        record.outcome.name(),
        fault,
    )
}

/// One Rust IPU behind `ipu_emu.reference.ReferenceModel`.
#[pyclass(module = "ipu_emu._native", unsendable)]
struct NativeModel {
    model: Model,
    kept: Vec<CommitRecord>,
}

#[pymethods]
impl NativeModel {
    /// A model at reset, whose runs fault F-9 after `cycle_limit` words (0: never).
    #[new]
    fn new(cycle_limit: i64) -> Self {
        NativeModel {
            model: Model::new(cycle_limit),
            kept: Vec::new(),
        }
    }

    /// Raise ValueError unless the model is halted.
    fn check_writable(&self) -> PyResult<()> {
        self.model.check_writable().map_err(config_error)
    }

    /// Load a program file's bytes.
    fn load_program(&mut self, program: &[u8]) -> PyResult<()> {
        self.model
            .load_program(program)
            .map_err(|error| match error {
                LoadError::Config(message) => config_error(message),
                LoadError::NotPorted(what) => {
                    PyNotImplementedError::new_err((what.slot.name(), what.mnemonic, what.pc))
                }
            })?;
        self.kept.clear();
        Ok(())
    }

    /// Run one word; its record.
    fn step(&mut self) -> PyResult<RecordTuple> {
        let record = self.model.step().map_err(config_error)?;
        Ok(record_tuple(&record))
    }

    /// Run until a HALT, a fault or the cycle limit (`None`: the model's).
    /// With `keep_records`, the records wait for `take_records`. Returns the
    /// words retired.
    #[pyo3(signature = (max_cycles, keep_records))]
    fn run(&mut self, max_cycles: Option<i64>, keep_records: bool) -> PyResult<u64> {
        let run = if keep_records {
            self.model.run(max_cycles, &mut self.kept)
        } else {
            self.model.run_quietly(max_cycles)
        };
        run.map_err(config_error)
    }

    /// The records the runs kept since the last take, oldest first.
    fn take_records(&mut self) -> Vec<RecordTuple> {
        self.kept
            .drain(..)
            .map(|record| record_tuple(&record))
            .collect()
    }

    /// (state, pc, F-n's n or None).
    fn status(&self) -> (&'static str, u32, Option<u8>) {
        let status = self.model.status();
        (status.state.name(), status.pc, status.fault)
    }

    /// (cycles, mult_active_cycles, acc_active_cycles, xmem_reads, xmem_writes,
    /// mult_lane_ops, mult_identity_lane_ops).
    fn stats(&self) -> (u64, u64, u64, u64, u64, u64, u64) {
        let s = self.model.stats();
        (
            s.cycles,
            s.mult_active_cycles,
            s.acc_active_cycles,
            s.xmem_reads,
            s.xmem_writes,
            s.mult_lane_ops,
            s.mult_identity_lane_ops,
        )
    }
}

/// The Rust reference model (planning/rust-port). `ValueError(message)` is a
/// configuration error; `NotImplementedError(slot, mnemonic, pc)` a program
/// that uses an instruction not ported yet.
#[pymodule]
mod _native {
    #[pymodule_export]
    use super::NativeModel;
}
