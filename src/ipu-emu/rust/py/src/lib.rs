//! `ipu_emu._native`: the Rust reference model, for `ipu_emu.rust_model`.
//!
//! The boundary is narrow on purpose: the model's state never crosses it, and
//! a run stays in Rust. A commit record becomes Python data only when Python
//! asks for it ([`NativeModel::step`], [`NativeModel::take_records`]), as plain
//! tuples that `ipu_emu.rust_model` turns into `ipu_emu.commit.CommitRecord`.
//!
//! Errors are built-in exceptions, so the generated stub needs no class of
//! its own (abi3 cannot subclass an exception): `ValueError(message)` is a
//! configuration error, `RuntimeError(class, message)` the error a word
//! raised (`CrContentError`, `EmulatorError` or `RegisterIndexError` of
//! `ipu_emu.errors`, or Python's own `OverflowError`),
//! `NotImplementedError(slot, mnemonic, pc)` a program that uses an
//! instruction not ported yet (the first word that uses it).

use std::borrow::Cow;

use ipu_emu_core::isa::ARITH_EVENTS;
use ipu_emu_core::machine::{self, RegValue, WordError, XmemEvent};
use ipu_emu_core::numerics::activations::{self, AaqError, ActivationParams};
use ipu_emu_core::numerics::{lanes, nx8};
use ipu_emu_core::record::{OpTrace, RegWrite};
use ipu_emu_core::{CommitRecord, DebugProgress, Discard, LoadError, Model, RunCursor};
use ipu_emu_core::{model, xmem};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// A configuration error, as `ValueError(message)`.
fn config_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// An op of a record: (slot, mnemonic, ((operand, value), ...), emulator_only).
type SlotOpTuple = (&'static str, &'static str, Vec<(&'static str, u32)>, bool);

/// A register write: (bank, index, value, None) of a scalar register,
/// (bank, offset, None, data) of a vector one.
type RegWriteTuple = (&'static str, u32, Option<u32>, Option<Cow<'static, [u8]>>);

/// A row access (`ipu_emu.xmem_access.XmemAccess`): (word, pc, mnemonic,
/// write, cr, base, lr, offset, storage_row).
type AccessTuple = (
    u64,
    u32,
    &'static str,
    bool,
    u32,
    u32,
    u32,
    u32,
    Option<u32>,
);

/// An XMEM event: (address, size, write, None) of a program's read or
/// write, (0, 0, False, access) of an access.
type EventTuple = (u64, u64, bool, Option<AccessTuple>);

fn event_tuple(event: XmemEvent) -> EventTuple {
    match event {
        XmemEvent::Read { address, size } => (address, size, false, None),
        XmemEvent::Write { address, size } => (address, size, true, None),
        XmemEvent::Access {
            word,
            pc,
            mnemonic,
            write,
            cr,
            base,
            lr,
            offset,
            storage_row,
        } => (
            0,
            0,
            false,
            Some((word, pc, mnemonic, write, cr, base, lr, offset, storage_row)),
        ),
    }
}

fn reg_write_tuple(write: RegWrite) -> RegWriteTuple {
    match write {
        RegWrite::Scalar { bank, index, value } => (bank, index, Some(value), None),
        RegWrite::Vector { bank, offset, data } => (bank, offset, None, Some(Cow::Owned(data))),
    }
}

/// An XMEM read or write of an op, with its bytes: (write, address, data).
type TrafficTuple = (bool, u64, Cow<'static, [u8]>);

/// What an op did, for the alias profile: (slot, its vector register
/// writes as (bank, start, end), its XMEM traffic).
type OpTraceTuple = (
    &'static str,
    Vec<(&'static str, usize, usize)>,
    Vec<TrafficTuple>,
);

fn op_trace_tuple(op: OpTrace) -> OpTraceTuple {
    let traffic = op
        .traffic
        .into_iter()
        .map(|t| (t.write, t.address, Cow::Owned(t.data)))
        .collect();
    (op.slot.name(), op.vector_writes, traffic)
}

/// A record: (cycle, pc_before, pc_after, slots, reg_writes, outcome, fault,
/// arith_events, xmem_writes, xmem_meta_writes, ops), the fault being (F-n's
/// n, pc) or None, the arithmetic events the word raised being their names,
/// sorted, an XMEM write (address, data), a metadata write (address, value),
/// and the ops each op's trace while the alias profile asks for them, else
/// None.
type RecordTuple = (
    u64,
    u32,
    u32,
    Vec<SlotOpTuple>,
    Vec<RegWriteTuple>,
    &'static str,
    Option<(u8, u32)>,
    Vec<&'static str>,
    Vec<(u64, Cow<'static, [u8]>)>,
    Vec<(u64, u16)>,
    Option<Vec<OpTraceTuple>>,
);

fn record_tuple(record: CommitRecord) -> RecordTuple {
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
    let reg_writes = record.reg_writes.into_iter().map(reg_write_tuple).collect();
    let mut arith_events: Vec<&'static str> = (ARITH_EVENTS.iter().enumerate())
        .filter(|(bit, _)| record.arith_events & (1 << bit) != 0)
        .map(|(_, name)| *name)
        .collect();
    arith_events.sort_unstable();
    let xmem_writes = (record.xmem_writes.into_iter())
        .map(|(address, data)| (address, Cow::Owned(data)))
        .collect();
    let ops = record
        .ops
        .map(|ops| ops.into_iter().map(op_trace_tuple).collect());
    (
        record.cycle,
        record.pc_before,
        record.pc_after,
        slots,
        reg_writes,
        record.outcome.name(),
        fault,
        arith_events,
        xmem_writes,
        record.meta_writes,
        ops,
    )
}

/// The error a word met (`Model::take_word_error`), raised as
/// RuntimeError(class name, message): the Python wrapper raises it as that
/// `ipu_emu` exception (`ipu_emu.rust_records._native_errors`).
fn word_error(error: WordError) -> PyErr {
    let (class, message) = match error {
        WordError::CrContent(message) => ("CrContentError", message),
        WordError::Emulator(message) => ("EmulatorError", message),
        WordError::RegisterIndex(message) => ("RegisterIndexError", message),
        WordError::Overflow(message) => ("OverflowError", message),
    };
    PyRuntimeError::new_err((class, message))
}

impl NativeModel {
    /// The error the last word met, if any, to raise.
    fn take_word_error(&mut self) -> PyResult<()> {
        self.model
            .take_word_error()
            .map_or(Ok(()), |error| Err(word_error(error)))
    }
}

/// One Rust IPU behind `ipu_emu.reference.ReferenceModel`.
///
/// Weakly referenceable: `ipu_debug` keys its trackers by model and finalizes
/// them through a weak reference. A debug run is driven a stop at a time
/// (`debug_begin`, `debug_next_stop`, `debug_resume`, `debug_finish`), so no
/// method holds the model borrowed while the debugger's callback runs, and
/// the callback's host writes reach it.
#[pyclass(module = "ipu_emu._native", unsendable, weakref)]
struct NativeModel {
    model: Model,
    kept: Vec<CommitRecord>,
    /// The run `run_begin` started, until `run_more` ends it.
    running: Option<RunCursor>,
    /// The most records kept at once since `kept_peak` last read it.
    peak: usize,
}

/// Words a run or a debug run goes between checks for signals (Ctrl-C), as
/// Python takes them between words. The GIL is released while they run.
const SIGNAL_WORDS: u64 = 1 << 16;

/// Words a run or a debug run that keeps records goes before it returns them
/// to Python, so that a long traced run holds a bounded number.
const RECORD_WORDS: u64 = 4096;

#[pymethods]
impl NativeModel {
    /// A model at reset, whose runs fault F-9 after `cycle_limit` words (0:
    /// never), with `element_bytes` bytes per element (1: NX8, 4: FP32).
    #[new]
    fn new(cycle_limit: i64, element_bytes: usize) -> Self {
        let mut model = Model::new(cycle_limit);
        model.set_element_bytes(element_bytes);
        NativeModel {
            model,
            kept: Vec::new(),
            running: None,
            peak: 0,
        }
    }

    /// Raise ValueError unless the model is halted.
    fn check_writable(&self) -> PyResult<()> {
        self.model.check_writable().map_err(config_error)
    }

    /// Return to reset in the format of `element_bytes` bytes per element;
    /// IMEM, the program and the cycle limit are kept. ValueError at a debug
    /// run's stop.
    fn reset(&mut self, element_bytes: usize) -> PyResult<()> {
        self.model.reset(element_bytes).map_err(config_error)?;
        self.kept.clear();
        self.running = None;
        Ok(())
    }

    /// Raise ValueError at a debug run's stop (the callback runs).
    fn check_not_at_stop(&self) -> PyResult<()> {
        self.model.check_not_at_stop().map_err(config_error)
    }

    /// Start a debug run (`None`: the model's cycle limit). With
    /// `keep_records`, its records wait for `debug_take_records`.
    #[pyo3(signature = (max_cycles, break_on_entry, keep_records))]
    fn debug_begin(
        &mut self,
        max_cycles: Option<i64>,
        break_on_entry: bool,
        keep_records: bool,
    ) -> PyResult<()> {
        self.model
            .debug_begin(max_cycles, break_on_entry, keep_records)
            .map_err(config_error)
    }

    /// The records the debug run in progress kept since the last take.
    fn debug_take_records(&mut self) -> Vec<RecordTuple> {
        self.model
            .debug_take_records()
            .into_iter()
            .map(record_tuple)
            .collect()
    }

    /// Run to the next stop, honouring `breakpoints` and `run_target`.
    /// Returns (reasons, words retired, last retired PC or None) at a stop;
    /// None once the run ended on a HALT or a fault. A run that keeps records
    /// returns ("", words, PC) every few thousand words, for the caller to
    /// take them and call again; so does one that left XMEM events for
    /// `take_events`. Signals are taken between words: Ctrl-C
    /// raises KeyboardInterrupt with the run between words.
    fn debug_next_stop(
        &mut self,
        py: Python<'_>,
        mut breakpoints: Vec<u32>,
        run_target: Option<u32>,
        keep_records: bool,
    ) -> PyResult<Option<(String, u64, Option<u32>)>> {
        breakpoints.sort_unstable();
        let budget = if keep_records || self.model.events_kept() {
            RECORD_WORDS
        } else {
            SIGNAL_WORDS
        };
        loop {
            let model = &mut self.model;
            let progress = py
                .detach(|| model.debug_next_stop(&breakpoints, run_target, budget))
                .map_err(config_error)?;
            self.peak = self.peak.max(self.model.debug_kept());
            let reasons = match progress {
                DebugProgress::Ended => {
                    self.take_word_error()?;
                    return Ok(None);
                }
                DebugProgress::Stop(reasons) => reasons.describe(),
                DebugProgress::Paused => {
                    py.check_signals()?;
                    if !keep_records && !self.model.events_waiting() {
                        continue;
                    }
                    String::new()
                }
            };
            return Ok(Some((
                reasons,
                self.model.debug_cycles().unwrap_or(0),
                self.model.debug_last_pc(),
            )));
        }
    }

    /// Carry on after a stop's callback: quit, or run the paused word (and
    /// stop after it when `step`). Returns whether the run ended.
    fn debug_resume(&mut self, quit: bool, step: bool) -> PyResult<bool> {
        let ended = self.model.debug_resume(quit, step).map_err(config_error)?;
        self.take_word_error()?;
        Ok(ended)
    }

    /// The PC of the last word the debug run in progress retired, or None.
    fn debug_last_pc(&self) -> Option<u32> {
        self.model.debug_last_pc()
    }

    /// End the debug run (`interrupted`: its callback was). Returns (words
    /// retired, last retired PC or None, quit).
    fn debug_finish(&mut self, interrupted: bool) -> PyResult<(u64, Option<u32>, bool)> {
        let end = self.model.debug_finish(interrupted).map_err(config_error)?;
        Ok((end.cycles, end.last_pc, end.quit))
    }

    /// `size` bytes of XMEM from `address` (ValueError outside XMEM). The
    /// bytes object is filled in place: no copy between Rust and Python.
    fn read_xmem<'py>(
        &self,
        py: Python<'py>,
        address: u64,
        size: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        PyBytes::new_with(py, size, |out| {
            self.model.read_xmem(address, out).map_err(config_error)
        })
    }

    /// Write `data` (bytes, read in place; a bytearray is copied once) from
    /// `address`, only while halted (ValueError otherwise or outside XMEM).
    fn write_xmem(&mut self, address: u64, data: Cow<'_, [u8]>) -> PyResult<()> {
        self.model.write_xmem(address, &data).map_err(config_error)
    }

    /// The metadata word of the unit at `address` (ValueError for no unit).
    fn read_xmem_metadata(&self, address: u64) -> PyResult<u16> {
        self.model.read_xmem_metadata(address).map_err(config_error)
    }

    /// Set the metadata word of the unit at `address`, only while halted.
    fn write_xmem_metadata(&mut self, address: u64, word: u16) -> PyResult<()> {
        self.model
            .write_xmem_metadata(address, word)
            .map_err(config_error)
    }

    /// Bind a checked table set, (table ID, first row, rows) each; None
    /// unbinds. Only while halted.
    fn bind_tables(&mut self, tables: Option<Vec<(u32, u32, u32)>>) -> PyResult<()> {
        self.model
            .bind_tables(tables.as_deref())
            .map_err(config_error)
    }

    /// Words begun since the model was made.
    fn words_begun(&self) -> u64 {
        self.model.words_begun()
    }

    /// Start or stop keeping XMEM events for `take_events`.
    fn keep_events(&mut self, keep: bool) {
        self.model.keep_events(keep);
    }

    /// Start or stop tracing each word's ops for the alias profile: each
    /// record's ops, and the last word error's (`take_error_trace`).
    fn set_profiling(&mut self, on: bool) {
        self.model.set_profiling(on);
    }

    /// The last word error's (pc, ops that ran, whether in its check phase),
    /// taken; None once taken or when not profiling. In the check phase the
    /// ops are the LR sub-slots, which retired; otherwise the last op is the
    /// one that raised.
    fn take_error_trace(&mut self) -> Option<(u32, Vec<OpTraceTuple>, bool)> {
        self.model.take_error_trace().map(|trace| {
            let ops = trace.ops.into_iter().map(op_trace_tuple).collect();
            (trace.pc, ops, trace.in_check)
        })
    }

    /// The XMEM events kept since the last take, oldest first.
    fn take_events(&mut self) -> Vec<EventTuple> {
        self.model
            .take_events()
            .into_iter()
            .map(event_tuple)
            .collect()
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
        self.running = None;
        Ok(())
    }

    /// Run one word; its record.
    fn step(&mut self) -> PyResult<RecordTuple> {
        let record = self.model.step();
        self.take_word_error()?;
        Ok(record_tuple(record.map_err(config_error)?))
    }

    /// Start a run to a HALT, a fault or the cycle limit (`None`: the
    /// model's), which `run_more` runs.
    fn run_begin(&mut self, max_cycles: Option<i64>) -> PyResult<()> {
        self.running = Some(self.model.run_start(max_cycles).map_err(config_error)?);
        Ok(())
    }

    /// Run the run `run_begin` started. Returns the words it retired once it
    /// ended. With `keep_records`, it returns None every few thousand words,
    /// its records waiting for `take_records`, for the caller to take them
    /// and call again; so it does after a chunk that left XMEM events for
    /// `take_events`, so that the events kept stay bounded. `words` (a test
    /// hook) sets the chunk. Signals are taken between words: Ctrl-C raises
    /// KeyboardInterrupt with the model between words, and the run is over.
    #[pyo3(signature = (keep_records, words = None))]
    fn run_more(
        &mut self,
        py: Python<'_>,
        keep_records: bool,
        words: Option<u64>,
    ) -> PyResult<Option<u64>> {
        let Some(mut cursor) = self.running.take() else {
            return Err(config_error("no run is in progress".to_string()));
        };
        loop {
            let budget = words.unwrap_or(if keep_records || self.model.events_kept() {
                RECORD_WORDS
            } else {
                SIGNAL_WORDS
            });
            // Other Python threads run meanwhile, as they do beside a Python run.
            let (model, kept) = (&mut self.model, &mut self.kept);
            let done = py.detach(|| {
                if keep_records {
                    model.run_some(&mut cursor, kept, budget)
                } else {
                    model.run_some(&mut cursor, &mut Discard, budget)
                }
            });
            self.peak = self.peak.max(self.kept.len());
            // A word's error raises out of the run, which is over.
            self.take_word_error()?;
            if done {
                return Ok(Some(cursor.cycles()));
            }
            py.check_signals()?;
            if keep_records || self.model.events_waiting() {
                self.running = Some(cursor);
                return Ok(None);
            }
        }
    }

    /// Whether a run `run_begin` started is in progress (a reset or a load
    /// ends it).
    fn running(&self) -> bool {
        self.running.is_some()
    }

    /// The most records the model held for Python at once (kept by a run
    /// or a debug run, not yet taken) since the last call.
    fn kept_peak(&mut self) -> usize {
        std::mem::take(&mut self.peak)
    }

    /// The records the runs kept since the last take, oldest first: at
    /// most `limit` of them (`None`: every one).
    #[pyo3(signature = (limit = None))]
    fn take_records(&mut self, limit: Option<usize>) -> Vec<RecordTuple> {
        let count = limit.map_or(self.kept.len(), |limit| limit.min(self.kept.len()));
        self.kept.drain(..count).map(record_tuple).collect()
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

/// Every instruction of the ISA once: (slot, mnemonic, whether it is
/// ported, whether it has a fault predicate, whether it writes (`True`) or
/// reads (`False`) an XMEM row, else `None`).
#[pyfunction]
fn instruction_facts() -> Vec<(&'static str, &'static str, bool, bool, Option<bool>)> {
    ipu_emu_core::instruction_facts()
        .into_iter()
        .map(|f| {
            let i = f.instruction;
            (
                i.slot.name(),
                i.mnemonic,
                f.ported,
                f.has_check,
                f.xmem_write,
            )
        })
        .collect()
}

/// The emulator constants Rust holds by hand, by their Python names
/// (`ipu_emu.geometry`, `ipu_emu.host_access`, `ipu_emu.xmem`,
/// `ipu_emu.xmem_access`), for the test that compares them.
#[pyfunction]
fn emulator_constants(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let constants = PyDict::new(py);
    constants.set_item("EIGHT_BIT_ROWS", machine::EIGHT_BIT_ROWS)?;
    constants.set_item("WIDE_SUFFIX", machine::WIDE_SUFFIX)?;
    constants.set_item("TABLE_IDS", model::TABLE_IDS)?;
    constants.set_item("ADDRESS_OPERANDS", model::ADDRESS_OPERANDS.to_vec())?;
    constants.set_item("METADATA_UNIT_BYTES", xmem::METADATA_UNIT_BYTES)?;
    constants.set_item("PAGE_BYTES", xmem::PAGE_BYTES)?;
    Ok(constants)
}

/// The Rust reference model (planning/rust-port). `ValueError(message)` is a
/// configuration error; `NotImplementedError(slot, mnemonic, pc)` a program
/// that uses an instruction not ported yet.
#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{
        NativeModel, emulator_constants, instruction_facts, numerics_aaq_activation,
        numerics_aaq_error, numerics_activation, numerics_lanes, numerics_narrow,
        numerics_pack_f32, numerics_widen, nx8_decode, nx8_dynamic_scores, nx8_encode_row,
        nx8_table,
    };
}
