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

use std::borrow::Cow;

use ipu_emu_core::machine::RegValue;
use ipu_emu_core::numerics::activations::{self, AaqError, ActivationParams};
use ipu_emu_core::numerics::{lanes, nx8};
use ipu_emu_core::{CommitRecord, LoadError, Model};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// A configuration error, as `ValueError(message)`.
fn config_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// An op of a record: (slot, mnemonic, ((operand, value), ...), emulator_only).
type SlotOpTuple = (&'static str, &'static str, Vec<(&'static str, u32)>, bool);

/// A scalar register write: (bank, index, value).
type RegWriteTuple = (&'static str, u32, u32);

/// A record: (cycle, pc_before, pc_after, slots, reg_writes, outcome, fault),
/// the fault being (F-n's n, pc) or None.
type RecordTuple = (
    u64,
    u32,
    u32,
    Vec<SlotOpTuple>,
    Vec<RegWriteTuple>,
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
    let reg_writes = record
        .reg_writes
        .iter()
        .map(|write| (write.bank, write.index, write.value))
        .collect();
    (
        record.cycle,
        record.pc_before,
        record.pc_after,
        slots,
        reg_writes,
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

    /// Return to reset; IMEM, the program and the cycle limit are kept.
    fn reset(&mut self) {
        self.model.reset();
        self.kept.clear();
    }

    /// Set or clear F-`fault`'s enable bit (ValueError for F-2 to F-6 cleared).
    fn set_fault_enable(&mut self, fault: u8, enabled: bool) -> PyResult<()> {
        self.model
            .set_fault_enable(fault, enabled)
            .map_err(config_error)
    }

    /// F-`fault`'s enable bit (ValueError for no fault).
    fn fault_enabled(&self, fault: u8) -> PyResult<bool> {
        self.model.fault_enabled(fault).map_err(config_error)
    }

    /// The IDs (F-n's n) of the faults whose sticky flag is set.
    fn fault_flags(&self) -> Vec<u8> {
        self.model.fault_flags()
    }

    /// The names of the arithmetic events whose sticky flag is set.
    fn arith_flags(&self) -> Vec<&'static str> {
        self.model.arith_flags()
    }

    /// A scalar register's value (`bank` is "lr" or "cr"); ValueError for none.
    fn read_scalar(&self, bank: &str, index: usize) -> PyResult<u32> {
        match self.model.read_register(bank, index) {
            Some(RegValue::Scalar(value)) => Ok(value),
            _ => Err(config_error(format!(
                "{bank}[{index}] is no scalar register"
            ))),
        }
    }

    /// A vector register's bytes; ValueError for none.
    fn read_vector(&self, bank: &str, index: usize) -> PyResult<Cow<'static, [u8]>> {
        match self.model.read_register(bank, index) {
            Some(RegValue::Vector(data)) => Ok(Cow::Owned(data.to_vec())),
            _ => Err(config_error(format!(
                "{bank}[{index}] is no vector register"
            ))),
        }
    }

    /// Write `data` at byte `offset` of bank `bank`, only while halted.
    fn write_register_bytes(&mut self, bank: &str, offset: usize, data: &[u8]) -> PyResult<()> {
        self.model
            .write_register_bytes(bank, offset, data)
            .map_err(config_error)
    }

    /// Raise ValueError unless the host may write the PC now.
    fn check_pc_writable(&self) -> PyResult<()> {
        self.model.check_pc_writable().map_err(config_error)
    }

    /// Set the PC (checked by the caller).
    fn set_pc(&mut self, pc: u32) {
        self.model.set_pc(pc);
    }

    /// The program-file bytes of the word at IMEM entry `pc`, or None.
    fn read_imem(&self, pc: usize) -> Option<Cow<'static, [u8]>> {
        self.model
            .read_imem(pc)
            .map(|word| Cow::Owned(word.to_vec()))
    }

    /// The loaded program's IMEM entries: each word's bytes, or None.
    fn program_words(&self) -> Vec<Option<Cow<'static, [u8]>>> {
        self.model
            .program_words()
            .iter()
            .map(|word| word.map(|bytes| Cow::Owned(bytes.to_vec())))
            .collect()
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

// ---------------------------------------------------------------------------
// Numerics (#344): the scalar functions the slots will use, a batch at a time,
// for the differential tests in ipu_emu.rust_model. Arrays cross as
// little-endian bytes: float64 values, uint32 FP32 bit patterns, and a uint8
// status per value (0: a value; otherwise the exception Python raises).
// ---------------------------------------------------------------------------

/// A status: the value is a result.
const OK: u8 = 0;
/// A status: Python raises `OverflowError` (`math.exp`, or `struct.pack`).
const OVERFLOW: u8 = 1;
/// A status: Python raises `EmulatorError` (`ACTIVATE.QUANTIZE`'s activation).
const EMULATOR_ERROR: u8 = 2;

/// The whole `N`-byte chunks of `raw`; `ValueError` when bytes are left over
/// (a buffer that is not a whole number of elements is never truncated).
fn chunks<'a, const N: usize>(raw: &'a [u8], what: &str) -> PyResult<&'a [[u8; N]]> {
    match raw.as_chunks::<N>() {
        (whole, []) => Ok(whole),
        _ => Err(PyValueError::new_err(format!(
            "{} bytes are no whole number of {what} ({N} bytes each)",
            raw.len()
        ))),
    }
}

fn f64s(raw: &[u8]) -> PyResult<impl Iterator<Item = f64> + '_> {
    Ok(chunks::<8>(raw, "float64")?
        .iter()
        .map(|b| f64::from_le_bytes(*b)))
}

fn u32s(raw: &[u8]) -> PyResult<impl Iterator<Item = u32> + '_> {
    Ok(chunks::<4>(raw, "uint32")?
        .iter()
        .map(|b| u32::from_le_bytes(*b)))
}

/// Results and statuses as (float64 bytes, uint8 bytes).
fn results<'py>(
    py: Python<'py>,
    values: impl Iterator<Item = (f64, u8)>,
) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
    let (mut out, mut status) = (Vec::new(), Vec::new());
    for (value, code) in values {
        out.extend_from_slice(&value.to_le_bytes());
        status.push(code);
    }
    (PyBytes::new(py, &out), PyBytes::new(py, &status))
}

/// `apply_activation(fn_id, x, ...)` of each float64 in `xs`: (results, statuses).
#[pyfunction]
fn numerics_activation<'py>(
    py: Python<'py>,
    fn_id: u32,
    xs: &[u8],
    elu_alpha: f64,
    window_a: f64,
    window_b: f64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let params = ActivationParams {
        elu_alpha,
        window_a,
        window_b,
    };
    Ok(results(
        py,
        f64s(xs)?.map(|x| match activations::apply_activation(fn_id, x, &params) {
            Ok(y) => (y, OK),
            Err(_) => (0.0, OVERFLOW),
        }),
    ))
}

/// `apply_aaq_activation(fn_id, x)` of each float64 in `xs`: (results, statuses).
#[pyfunction]
fn numerics_aaq_activation<'py>(
    py: Python<'py>,
    fn_id: u32,
    xs: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    Ok(results(
        py,
        f64s(xs)?.map(|x| match activations::apply_aaq_activation(fn_id, x) {
            Ok(y) => (y, OK),
            Err(_) => (0.0, EMULATOR_ERROR),
        }),
    ))
}

/// The `EmulatorError` message of `apply_aaq_activation(fn_id, x)`, or None.
#[pyfunction]
fn numerics_aaq_error(fn_id: u32, x: f64) -> Option<String> {
    activations::apply_aaq_activation(fn_id, x)
        .err()
        .map(|error: AaqError| error.message())
}

/// Each FP32 bit pattern (uint32) widened to float64.
#[pyfunction]
fn numerics_widen<'py>(py: Python<'py>, bits: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out: Vec<u8> = u32s(bits)?
        .flat_map(|b| lanes::widen(b).to_le_bytes())
        .collect();
    Ok(PyBytes::new(py, &out))
}

/// Each float64 rounded to FP32 bits (uint32), as numpy's `astype`.
#[pyfunction]
fn numerics_narrow<'py>(py: Python<'py>, xs: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out: Vec<u8> = f64s(xs)?
        .flat_map(|x| lanes::narrow(x).to_le_bytes())
        .collect();
    Ok(PyBytes::new(py, &out))
}

/// Each float64 packed as `struct.pack("<f")` does: (FP32 bits as uint32, statuses).
#[pyfunction]
fn numerics_pack_f32<'py>(
    py: Python<'py>,
    xs: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (mut out, mut status) = (Vec::new(), Vec::new());
    for x in f64s(xs)? {
        let (bits, code) = match lanes::pack_f32(x) {
            Ok(bits) => (bits, OK),
            Err(_) => (0, OVERFLOW),
        };
        out.extend_from_slice(&bits.to_le_bytes());
        status.push(code);
    }
    Ok((PyBytes::new(py, &out), PyBytes::new(py, &status)))
}

/// `op` ("add", "sub", "mul" or "max") of each pair of float64 lanes;
/// `ValueError` when `a` and `b` differ in length.
#[pyfunction]
fn numerics_lanes<'py>(
    py: Python<'py>,
    op: &str,
    a: &[u8],
    b: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let f: fn(f64, f64) -> f64 = match op {
        "add" => lanes::add,
        "sub" => lanes::sub,
        "mul" => lanes::mul,
        "max" => lanes::max,
        _ => return Err(PyValueError::new_err(format!("no lane op {op:?}"))),
    };
    if a.len() != b.len() {
        return Err(PyValueError::new_err(format!(
            "lane buffers differ in length: {} and {} bytes",
            a.len(),
            b.len()
        )));
    }
    let out: Vec<u8> = f64s(a)?
        .zip(f64s(b)?)
        .flat_map(|(x, y)| f(x, y).to_le_bytes())
        .collect();
    Ok(PyBytes::new(py, &out))
}

fn nx8_format(
    sign: u32,
    exp_format: u32,
    num_bits: u32,
    dynamic: bool,
) -> PyResult<nx8::Nx8Format> {
    nx8::Nx8Format::new(sign, exp_format, num_bits, dynamic).map_err(|e| PyValueError::new_err(e.0))
}

/// `encode_row(values, fmt, active)`: (element bytes, scale, dynamic_exponent,
/// saturated). `ValueError(message)` where Python raises `IsaValueError`.
#[pyfunction]
#[pyo3(signature = (values, sign, exp_format, num_bits, dynamic, active))]
fn nx8_encode_row<'py>(
    py: Python<'py>,
    values: &[u8],
    sign: u32,
    exp_format: u32,
    num_bits: u32,
    dynamic: bool,
    active: Option<Vec<bool>>,
) -> PyResult<(Bound<'py, PyBytes>, u32, u32, bool)> {
    let format = nx8_format(sign, exp_format, num_bits, dynamic)?;
    let values: Vec<f64> = f64s(values)?.collect();
    let row = nx8::encode_row(&values, &format, active.as_deref())
        .map_err(|e| PyValueError::new_err(e.0))?;
    Ok((
        PyBytes::new(py, &row.elements),
        row.scale,
        row.dynamic_exponent,
        row.saturated,
    ))
}

/// `dynamic_scores(values, num_bits, active)`: (sum(A), sum(B)).
#[pyfunction]
fn nx8_dynamic_scores(
    values: &[u8],
    num_bits: u32,
    active: Option<Vec<bool>>,
) -> PyResult<(u64, u64)> {
    let values: Vec<f64> = f64s(values)?.collect();
    nx8::dynamic_scores(&values, num_bits, active.as_deref())
        .map_err(|e| PyValueError::new_err(e.0))
}

/// `decode_element` of each code in `codes`, as float64 bytes.
#[pyfunction]
#[allow(clippy::too_many_arguments)] // the format's four fields, as Python passes them
fn nx8_decode<'py>(
    py: Python<'py>,
    codes: &[u8],
    sign: u32,
    exp_format: u32,
    num_bits: u32,
    dynamic: bool,
    scale: u32,
    dynamic_exponent: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let format = nx8_format(sign, exp_format, num_bits, dynamic)?;
    let out: Vec<u8> = codes
        .iter()
        .flat_map(|c| nx8::decode_element(*c, &format, scale, dynamic_exponent).to_le_bytes())
        .collect();
    Ok(PyBytes::new(py, &out))
}

/// `nx8_table(fmt, metadata)`: the 256 values, as float64 bytes.
#[pyfunction]
fn nx8_table<'py>(
    py: Python<'py>,
    sign: u32,
    exp_format: u32,
    num_bits: u32,
    dynamic: bool,
    metadata: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let format = nx8_format(sign, exp_format, num_bits, dynamic)?;
    let out: Vec<u8> = nx8::nx8_table(&format, metadata)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    Ok(PyBytes::new(py, &out))
}

/// The Rust reference model (planning/rust-port). `ValueError(message)` is a
/// configuration error; `NotImplementedError(slot, mnemonic, pc)` a program
/// that uses an instruction not ported yet.
#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{
        NativeModel, numerics_aaq_activation, numerics_aaq_error, numerics_activation,
        numerics_lanes, numerics_narrow, numerics_pack_f32, numerics_widen, nx8_decode,
        nx8_dynamic_scores, nx8_encode_row, nx8_table,
    };
}
