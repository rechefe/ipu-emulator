//! The reference model: host checks, run control, statistics and commit
//! records around the machine (`ipu_emu.reference.ReferenceModel`).

use crate::check;
use crate::dispatch;
use crate::isa::{
    ARITH_EVENTS, INST_MEM_WORDS, ISSUE_ORDER, InstructionSpec, LR_COUNT, REGISTER_BANKS, Slot,
    WORD_BYTES, XMEM_BYTES, fault,
};
use crate::machine::{Halt, Ipu, RegFile, RegValue, WordError, XmemEvent};
use crate::record::{
    CommitRecord, Discard, ErrorTrace, FaultInfo, OpTrace, Outcome, RecordSink, RegWrite,
};
use crate::word::{DecodedOp, DecodedWord, decode_word, idle_word};
use crate::xmem::METADATA_UNIT_BYTES;

/// The table IDs a table set may bind, `0..TABLE_IDS`: an emulator constant,
/// as `ipu_emu.host_access.TABLE_IDS` (the Python wrapper checks it first;
/// `test_rust_load_slot` compares the two).
pub const TABLE_IDS: u32 = 16;

/// The operands that address an XMEM row, (base CR, offset LR), in the
/// order `ipu_emu.xmem_access.ADDRESS_OPERANDS` lists them
/// (`test_rust_load_slot` compares the two).
pub const ADDRESS_OPERANDS: [(&str, &str); 2] = [("base", "offset"), ("table_id", "table_offset")];

/// Whether a non-NOP op of `instruction` reads (`Some(false)`) or writes
/// (`Some(true)`) an XMEM row: the statistic it bumps, as `ipu_emu.ipu`'s
/// `_SLOT_STAT` and `_INSTRUCTION_STAT` map it. An emulator fact, not the
/// ISA's: `test_rust_load_slot` compares it with Python's for every
/// instruction.
pub fn xmem_write(instruction: &InstructionSpec) -> Option<bool> {
    match (instruction.slot, instruction.mnemonic) {
        (_, "NOP") => None,
        (_, "LD.LUT") | (Slot::Load, _) => Some(false),
        (Slot::Aaq | Slot::AaqExact, _) => Some(true),
        _ => None,
    }
}

/// The operand columns of `op`'s (base CR, offset LR) pair, if it has one
/// (`ipu_emu.xmem_access.address_operands`).
fn address_pair(op: &DecodedOp) -> Option<(usize, usize)> {
    let operands = op.instruction.operands;
    let find = |name: &str| operands.iter().position(|operand| operand.name == name);
    ADDRESS_OPERANDS
        .iter()
        .find_map(|(base, offset)| Some((find(base)?, find(offset)?)))
}

/// An XMEM range outside the allocation, as `ipu_emu.xmem.XMem` words it.
fn bounds_error(kind: &str, address: u64, size: u64) -> String {
    format!(
        "XMEM {kind} out of bounds: address={address}, size={size}, end={}, max={XMEM_BYTES}",
        address + size
    )
}

mod debug;
mod trace;

pub use debug::{DebugEnd, DebugProgress, StopReasons};

/// Whether the model runs, stopped normally, or stopped on a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunState {
    Running,
    Halted,
    Faulted,
}

impl RunState {
    /// The state as `ipu_emu.reference.RunState` names it.
    pub const fn name(self) -> &'static str {
        match self {
            RunState::Running => "running",
            RunState::Halted => "halted",
            RunState::Faulted => "faulted",
        }
    }
}

/// The run state, the PC and (when faulted) the fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status {
    pub state: RunState,
    pub pc: u32,
    pub fault: Option<u8>,
}

/// The run statistics' counters since the program was loaded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub cycles: u64,
    pub mult_active_cycles: u64,
    pub acc_active_cycles: u64,
    pub xmem_reads: u64,
    pub xmem_writes: u64,
    pub mult_lane_ops: u64,
    pub mult_identity_lane_ops: u64,
}

/// A program uses an instruction the Rust model does not implement yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotPorted {
    pub slot: Slot,
    pub mnemonic: &'static str,
    /// The first word that uses it.
    pub pc: u32,
}

/// Why a program was not loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// A configuration error (`ipu_emu.errors.ConfigurationError`), its message.
    Config(String),
    NotPorted(NotPorted),
}

/// Fault IDs a `Faults` bit holds: F-0 to F-15.
const FAULT_IDS: u8 = u16::BITS as u8;

/// Fails for a fault ID no `Faults` bit holds (`_native` takes any `u8`).
fn check_fault_id(id: u8) -> Result<(), String> {
    if id < FAULT_IDS {
        Ok(())
    } else {
        Err(format!("F-{id} is no fault"))
    }
}

/// The faults whose behaviour when disabled is not decided (OQ-2): their
/// enable bits cannot be cleared (`ipu_emu.fault_control.UNDECIDED`). Written
/// by hand, with its message: `test_rust_scalar_slots`'s
/// `test_fault_enables_are_set_or_refused_identically` clears every fault
/// on both backends and requires the same result or message.
const UNDECIDED: [u8; 5] = [fault::F2, fault::F3, fault::F4, fault::F5, fault::F6];

/// The fault control registers (`ipu_emu.fault_control.FaultControl`): an
/// enable bit and a sticky flag per fault, bit `n` for F-n. The default is
/// the reset value: every fault enabled, no flag set (IPU-FLT-6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Faults {
    disabled: u16,
    sticky: u16,
}

impl Faults {
    fn enabled(&self, id: u8) -> bool {
        self.disabled & (1 << id) == 0
    }
}

/// One IPU as the RTL verification sees it.
pub struct Model {
    ipu: Ipu,
    program: Vec<DecodedWord>,
    /// The words loaded into IMEM, as the program file holds them; `None` for
    /// an entry no program wrote. A shorter program leaves the rest in place.
    imem: Vec<Option<[u8; WORD_BYTES]>>,
    started: bool,
    cycle_limit: i64,
    next_record: u64,
    stats: Stats,
    faults: Faults,
    /// The sticky arithmetic flags, bit `n` for `ARITH_EVENTS[n]` (ACC and
    /// AAQ raise them).
    arith: u32,
    /// A debugger's quit ended the last debug run (`IpuState.quit_requested`).
    quit: bool,
    /// The debug run in progress, if any ([`Model::debug_begin`]).
    debug: Option<debug::DebugRun>,
    /// Words begun since the model was made (an observer's word count).
    words_begun: u64,
    /// While the alias profile asks for them (`set_profiling`): what each op
    /// of the word in progress did, for its record ([`OpTrace`]).
    word_ops: Vec<OpTrace>,
    /// The last word error's ops, for the alias profile ([`ErrorTrace`]).
    error_trace: Option<ErrorTrace>,
}

/// What a step, run or debug run in progress does with a BREAK slot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cycle {
    /// The word retired.
    Retired,
    /// The word faulted: nothing of it retired.
    Faulted,
    /// The word's BREAK slot fired: nothing of it ran.
    Break,
    /// The word met an error that is no fault ([`Model::take_word_error`]):
    /// it stopped there, as Python's word raises out of the cycle.
    Error,
}

/// The message of every call refused while a debug run is stopped (Python's
/// `PythonModel._not_at_stop`).
const AT_STOP: &str = "refused at a debug_run stop: return from the callback first";

/// A [`Model::run`] in progress, from [`Model::run_start`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunCursor {
    limit: i64,
    cycles: u64,
    done: bool,
}

impl RunCursor {
    /// The words the run has retired so far.
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Whether the run ended.
    pub const fn done(&self) -> bool {
        self.done
    }
}

/// What the Rust model knows of one instruction ([`instruction_facts`]).
#[derive(Clone, Copy, Debug)]
pub struct InstructionFacts {
    pub instruction: &'static InstructionSpec,
    /// It has a handler.
    pub ported: bool,
    /// It has a fault predicate for the check phase.
    pub has_check: bool,
    /// [`xmem_write`].
    pub xmem_write: Option<bool>,
}

/// Every instruction of the ISA once, in issue order, and what the Rust
/// model knows of it (for the tests that hold it to Python's).
pub fn instruction_facts() -> Vec<InstructionFacts> {
    let mut found: Vec<InstructionFacts> = Vec::new();
    for position in &ISSUE_ORDER {
        for &instruction in position.instructions {
            if !found
                .iter()
                .any(|f| std::ptr::eq(f.instruction, instruction))
            {
                found.push(InstructionFacts {
                    instruction,
                    ported: dispatch::ported(instruction),
                    has_check: dispatch::has_check(instruction),
                    xmem_write: xmem_write(instruction),
                });
            }
        }
    }
    found
}

impl Model {
    /// A model at reset with no program, whose runs fault F-9 after
    /// `cycle_limit` words (0: never; negative: before the first word, as in
    /// Python). As in Python, IMEM holds no program yet but is fetched to
    /// its end: every word is an idle word, and the fetch past IMEM faults
    /// F-2.
    pub fn new(cycle_limit: i64) -> Self {
        Model {
            ipu: Ipu::default(),
            program: vec![idle_word(); INST_MEM_WORDS as usize],
            imem: vec![None; INST_MEM_WORDS as usize],
            started: false,
            cycle_limit,
            next_record: 0,
            stats: Stats::default(),
            faults: Faults::default(),
            arith: 0,
            quit: false,
            debug: None,
            words_begun: 0,
            word_ops: Vec::new(),
            error_trace: None,
        }
    }

    /// Fails while a debug run is stopped: only reads and the host writes
    /// may be made then.
    pub fn check_not_at_stop(&self) -> Result<(), String> {
        if self.at_stop() {
            Err(AT_STOP.to_string())
        } else {
            Ok(())
        }
    }

    /// Whether a debug run is stopped (its callback runs).
    pub fn at_stop(&self) -> bool {
        self.debug.as_ref().is_some_and(|run| run.at_stop)
    }

    /// Return to reset (`IpuState.reset`): the registers, the PC, the
    /// statistics, the fault enables and flags and the arithmetic flags. IMEM,
    /// the program and the cycle limit are kept; record numbering restarts.
    pub fn reset(&mut self, element_bytes: usize) -> Result<(), String> {
        self.check_not_at_stop()?;
        let events = self.ipu.events.take();
        let profiling = self.profiling();
        self.ipu = Ipu::default();
        self.ipu.element_bytes = element_bytes;
        self.ipu.events = events;
        self.set_profiling(profiling);
        self.started = false;
        self.next_record = 0;
        self.stats = Stats::default();
        self.faults = Faults::default();
        self.arith = 0;
        self.quit = false;
        // A debug run its caller never finished (the caller raised between
        // its start and its first stop) ends here.
        self.debug = None;
        Ok(())
    }

    /// Set the element format's bytes per element (1: NX8, 4: FP32) of a
    /// model just made.
    pub fn set_element_bytes(&mut self, element_bytes: usize) {
        self.ipu.element_bytes = element_bytes;
    }

    /// Words begun since the model was made: idle words and words that fault
    /// after their first slot included (`ipu_emu.cycle.CycleObserver.begin`).
    pub fn words_begun(&self) -> u64 {
        self.words_begun
    }

    /// Start or stop keeping XMEM events for [`Model::take_events`].
    pub fn keep_events(&mut self, keep: bool) {
        if !keep {
            self.ipu.events = None;
        } else if self.ipu.events.is_none() {
            self.ipu.events = Some(Vec::new());
        }
    }

    /// Whether XMEM events are kept ([`Model::keep_events`]).
    pub fn events_kept(&self) -> bool {
        self.ipu.events.is_some()
    }

    /// Whether XMEM events wait for [`Model::take_events`].
    pub fn events_waiting(&self) -> bool {
        self.ipu
            .events
            .as_ref()
            .is_some_and(|events| !events.is_empty())
    }

    /// The XMEM events kept since the last take, oldest first.
    pub fn take_events(&mut self) -> Vec<XmemEvent> {
        self.ipu
            .events
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// `size` bytes of XMEM from `address`, written by `fill` into a buffer
    /// of that size (the host's read: no event).
    pub fn read_xmem(&self, address: u64, out: &mut [u8]) -> Result<(), String> {
        let size = out.len() as u64;
        if address.checked_add(size).is_none_or(|end| end > XMEM_BYTES) {
            return Err(bounds_error("read", address, size));
        }
        self.ipu.xmem.read_into(address as usize, out);
        Ok(())
    }

    /// Write `data` to XMEM from `address`, only while halted or at a debug run's stop.
    pub fn write_xmem(&mut self, address: u64, data: &[u8]) -> Result<(), String> {
        self.check_writable()?;
        let size = data.len() as u64;
        if address.checked_add(size).is_none_or(|end| end > XMEM_BYTES) {
            return Err(bounds_error("write", address, size));
        }
        self.ipu.xmem.write(address as usize, data);
        Ok(())
    }

    fn metadata_unit(address: u64) -> Result<usize, String> {
        let unit = METADATA_UNIT_BYTES as u64;
        if address.checked_add(unit).is_none_or(|end| end > XMEM_BYTES) {
            return Err(bounds_error("metadata access", address, unit));
        }
        if !address.is_multiple_of(unit) {
            return Err(format!(
                "XMEM metadata address {address} is not aligned to a {unit}-byte unit"
            ));
        }
        Ok(address as usize)
    }

    /// The metadata word of the unit at `address` (no event).
    pub fn read_xmem_metadata(&self, address: u64) -> Result<u16, String> {
        Ok(self.ipu.xmem.metadata(Self::metadata_unit(address)?))
    }

    /// Set the metadata word of the unit at `address`, only while halted or at a
    /// debug run's stop.
    pub fn write_xmem_metadata(&mut self, address: u64, word: u16) -> Result<(), String> {
        self.check_writable()?;
        let unit = Self::metadata_unit(address)?;
        self.ipu.xmem.set_metadata(unit, word);
        Ok(())
    }

    /// Bind a table set, checked by the caller: (table ID, first row, rows)
    /// each; `None` unbinds. Only while halted, not at a debug run's stop
    /// (`PythonModel.bind_tables`).
    pub fn bind_tables(&mut self, tables: Option<&[(u32, u32, u32)]>) -> Result<(), String> {
        self.check_not_at_stop()?;
        self.check_writable()?;
        if let Some(&(id, _, _)) = tables.into_iter().flatten().find(|e| e.0 >= TABLE_IDS) {
            return Err(format!("table ID {id} is not 0..{}", TABLE_IDS - 1));
        }
        self.ipu.tables = tables.map(|entries| {
            let len = entries.iter().map(|&(id, _, _)| id as usize + 1).max();
            let mut set = vec![None; len.unwrap_or(0)];
            for &(id, first, rows) in entries {
                set[id as usize] = Some((first, rows));
            }
            set
        });
        Ok(())
    }

    /// Set or clear F-`id`'s enable bit. Clearing F-2 to F-6 is refused: what
    /// a word does with one disabled is not decided (OQ-2).
    pub fn set_fault_enable(&mut self, id: u8, enabled: bool) -> Result<(), String> {
        self.check_not_at_stop()?;
        check_fault_id(id)?;
        if !enabled && UNDECIDED.contains(&id) {
            return Err(format!(
                "F-{id} cannot be disabled: what a word does with it disabled is not defined (OQ-2)"
            ));
        }
        if enabled {
            self.faults.disabled &= !(1 << id);
        } else {
            self.faults.disabled |= 1 << id;
        }
        Ok(())
    }

    /// F-`id`'s enable bit.
    pub fn fault_enabled(&self, id: u8) -> Result<bool, String> {
        check_fault_id(id)?;
        Ok(self.faults.enabled(id))
    }

    /// The faults whose sticky flag is set, by ID.
    pub fn fault_flags(&self) -> Vec<u8> {
        (0..16)
            .filter(|id| self.faults.sticky & (1 << id) != 0)
            .collect()
    }

    /// The arithmetic events whose sticky flag is set, by name.
    pub fn arith_flags(&self) -> Vec<&'static str> {
        (ARITH_EVENTS.iter().enumerate())
            .filter(|(bit, _)| self.arith & (1 << bit) != 0)
            .map(|(_, name)| *name)
            .collect()
    }

    /// Register `index` of bank `bank` (`machine::RegFile::bank`); `None`
    /// when there is none.
    pub fn read_register(&self, bank: &str, index: usize) -> Option<RegValue<'_>> {
        self.ipu.regs.read(RegFile::bank(bank)?, index)
    }

    /// Write `data` at byte `offset` of bank `bank`, only while halted. The
    /// caller checks the bank, the range and (for a CR) that it is writable.
    pub fn write_register_bytes(
        &mut self,
        bank: &str,
        offset: usize,
        data: &[u8],
    ) -> Result<(), String> {
        self.check_writable()?;
        let fits = RegFile::bank(bank).is_some_and(|b| self.ipu.regs.write_bytes(b, offset, data));
        if fits {
            Ok(())
        } else {
            Err(format!(
                "{bank}[{offset}:{}] is no register range",
                offset.saturating_add(data.len())
            ))
        }
    }

    /// Fails unless the host may write the PC: stopped in a debug run, or
    /// halted and not after a run that halted (reset or load first).
    pub fn check_pc_writable(&self) -> Result<(), String> {
        self.check_writable()?;
        if self.started && !self.at_stop() {
            return Err(
                "the PC of a model that halted after running is not written: \
                        reset or load a program first"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Set the PC; the caller has checked it ([`Model::check_pc_writable`]
    /// and the range).
    pub fn set_pc(&mut self, pc: u32) {
        self.ipu.pc = pc;
    }

    /// The word loaded at IMEM entry `pc`; `None` for an empty entry or a
    /// `pc` past IMEM.
    pub fn read_imem(&self, pc: usize) -> Option<&[u8; WORD_BYTES]> {
        self.imem.get(pc)?.as_ref()
    }

    /// The loaded program's IMEM entries (every entry before a program is
    /// loaded).
    pub fn program_words(&self) -> &[Option<[u8; WORD_BYTES]>] {
        &self.imem[..self.program.len()]
    }

    /// The run state, PC and fault.
    pub fn status(&self) -> Status {
        let (state, pc, fault) = match self.ipu.halt {
            Some(Halt::Faulted { pc, fault }) => (RunState::Faulted, pc, Some(fault)),
            Some(Halt::Halted { pc }) => (RunState::Halted, pc, None),
            // Before the first word, or a debugger quit that moved the PC past IMEM.
            None if !self.started || self.quit_past_imem() => (RunState::Halted, self.ipu.pc, None),
            None => (RunState::Running, self.ipu.pc, None),
        };
        Status { state, pc, fault }
    }

    /// The statistics since the program was loaded. While a debug run is in
    /// progress, `cycles` is still the count from before it (Python writes
    /// `total_cycles` when a run ends).
    pub fn stats(&self) -> Stats {
        let mut stats = self.stats;
        if let Some(run) = &self.debug {
            stats.cycles = run.base_cycles;
        }
        stats
    }

    /// A debugger's quit moved the PC past IMEM (`ipu_debug`'s quit). A
    /// program that runs off IMEM is not this: its next fetch faults F-2.
    fn quit_past_imem(&self) -> bool {
        self.quit && self.ipu.pc >= INST_MEM_WORDS
    }

    /// Fails unless the host may write: while halted, or stopped in a debug run.
    pub fn check_writable(&self) -> Result<(), String> {
        if self.at_stop() {
            return Ok(());
        }
        match self.status().state {
            RunState::Halted => Ok(()),
            state => Err(format!(
                "the host writes only while the model is halted; it is {}",
                state.name()
            )),
        }
    }

    /// Load a program file's bytes, only while halted. The PC goes to 0, the
    /// statistics clear and record numbering restarts.
    pub fn load_program(&mut self, bytes: &[u8]) -> Result<(), LoadError> {
        self.check_not_at_stop().map_err(LoadError::Config)?;
        self.check_writable().map_err(LoadError::Config)?;
        if !bytes.len().is_multiple_of(WORD_BYTES) {
            return Err(LoadError::Config(format!(
                "a program file is whole {WORD_BYTES}-byte words; this one has {} bytes",
                bytes.len()
            )));
        }
        let count = bytes.len() / WORD_BYTES;
        if count > INST_MEM_WORDS as usize {
            return Err(LoadError::Config(format!(
                "Program too large: {count} instructions (max {INST_MEM_WORDS})"
            )));
        }
        let (words, _) = bytes.as_chunks::<WORD_BYTES>();
        let program: Vec<DecodedWord> = words.iter().map(decode_word).collect();
        for (pc, word) in program.iter().enumerate() {
            if let Some(op) = word.ops.iter().find(|op| !dispatch::ported(op.instruction)) {
                return Err(LoadError::NotPorted(NotPorted {
                    slot: op.instruction.slot,
                    mnemonic: op.instruction.mnemonic,
                    pc: pc as u32,
                }));
            }
        }
        for (entry, word) in self.imem.iter_mut().zip(words) {
            *entry = Some(*word);
        }
        self.program = program;
        self.debug = None; // as in reset: an unfinished debug run ends
        self.ipu.pc = 0;
        self.ipu.halt = None;
        self.started = false;
        self.quit = false;
        self.next_record = 0;
        self.stats = Stats::default();
        Ok(())
    }

    /// Run one word; its record. A step has no cycle limit.
    pub fn step(&mut self) -> Result<CommitRecord, String> {
        self.check_steppable()?;
        self.begin();
        let mut records = Vec::with_capacity(1);
        if self.cycle(&mut records, false) == Cycle::Error {
            // As Python's step, which raises before it counts as started.
            return Err(self.word_error_message());
        }
        self.started = true;
        Ok(records.pop().expect("a cycle makes one record"))
    }

    /// Step until a HALT word, a fault, or `max_cycles` words (fault F-9;
    /// `None` keeps the model's limit, 0 is none), putting each record in
    /// `sink`. Returns the words the run retired.
    pub fn run<S: RecordSink>(
        &mut self,
        max_cycles: Option<i64>,
        sink: &mut S,
    ) -> Result<u64, String> {
        let mut cursor = self.run_start(max_cycles)?;
        self.run_some(&mut cursor, sink, u64::MAX);
        if self.ipu.error.is_some() {
            // As `step`: the word's error (also in `take_word_error`).
            return Err(self.word_error_message());
        }
        Ok(cursor.cycles)
    }

    /// Start a [`Model::run`] that the caller drives a chunk at a time with
    /// [`Model::run_some`], so that it can drain records and take signals
    /// between chunks. Nothing is held in the model: a cursor the caller
    /// drops leaves the model between words, as an interrupted run.
    pub fn run_start(&mut self, max_cycles: Option<i64>) -> Result<RunCursor, String> {
        self.check_steppable()?;
        self.begin();
        Ok(RunCursor {
            limit: max_cycles.unwrap_or(self.cycle_limit),
            cycles: 0,
            done: false,
        })
    }

    /// Run at most `budget` more words of the run `cursor` started; returns
    /// whether the run ended (a HALT word or a fault).
    pub fn run_some<S: RecordSink>(
        &mut self,
        cursor: &mut RunCursor,
        sink: &mut S,
        budget: u64,
    ) -> bool {
        let mut words: u64 = 0;
        while !cursor.done && self.ipu.halt.is_none() {
            if words == budget {
                return false;
            }
            words += 1;
            if cursor.limit != 0 && i128::from(cursor.cycles) >= i128::from(cursor.limit) {
                if self.faults.enabled(fault::F9) {
                    self.fault(fault::F9, sink);
                    break;
                }
                // Disabled: the run goes on past the limit, with F-9 sticky.
                self.faults.sticky |= 1 << fault::F9;
            }
            match self.cycle(sink, false) {
                Cycle::Retired => cursor.cycles += 1,
                // The run raises it ([`Model::take_word_error`]); as Python's
                // run, it does not count as started.
                Cycle::Error => {
                    cursor.done = true;
                    return true;
                }
                Cycle::Faulted | Cycle::Break => {}
            }
        }
        if !cursor.done {
            cursor.done = true;
            self.started = true;
        }
        true
    }

    /// [`Model::run`], keeping no record.
    pub fn run_quietly(&mut self, max_cycles: Option<i64>) -> Result<u64, String> {
        self.run(max_cycles, &mut Discard)
    }

    fn check_steppable(&self) -> Result<(), String> {
        self.check_not_at_stop()?;
        if self.debug.is_some() {
            return Err("a debug run is in progress".to_string());
        }
        if self.ipu.halt.is_none() && self.quit_past_imem() {
            return Err(format!(
                "PC {} is past IMEM: reset or load a program first",
                self.ipu.pc
            ));
        }
        match self.ipu.halt {
            Some(Halt::Faulted { pc, fault }) => Err(format!(
                "faulted (F-{fault} at PC {pc}): reset first (IPU-FLT-7)"
            )),
            Some(Halt::Halted { .. }) => {
                Err("halted after HALT: reset or load a program first".to_string())
            }
            None => Ok(()),
        }
    }

    /// Start a step or run: the first one after a load starts the
    /// statistics; no quit is pending.
    fn begin(&mut self) {
        if !self.started {
            self.stats = Stats::default();
        }
        self.quit = false;
        self.ipu.error = None;
        self.error_trace = None;
    }

    /// Run the word at the PC; whether it retired, faulted or (with
    /// `honour_break`) stopped at its BREAK slot. Without `honour_break` the
    /// BREAK slot is not evaluated (`honour_break=False`). As in
    /// `ipu_emu.cycle`: F-1 (or, disabled, its flag) before anything runs,
    /// the snapshot, the BREAK slot, then the other slots in issue order,
    /// F-3 before the first LR sub-slot writes.
    fn cycle<S: RecordSink>(&mut self, sink: &mut S, honour_break: bool) -> Cycle {
        let Some(word) = self.fetch(sink) else {
            return Cycle::Faulted;
        };
        let pc = self.ipu.pc;
        let word = &self.program[word];
        if honour_break && Self::break_fires(&mut self.ipu, word) {
            return Cycle::Break;
        }
        self.words_begun += 1;
        let mut lr_checked = false;
        let mut checked = false;
        for op in &word.ops {
            match op.instruction.slot {
                Slot::Break => continue,
                Slot::Lr if !lr_checked => {
                    lr_checked = true;
                    if word.lr_conflict {
                        self.fault(fault::F3, sink);
                        return Cycle::Faulted;
                    }
                }
                Slot::Lr => {}
                _ if !checked => {
                    checked = true;
                    match check::check_phase(&self.ipu, word) {
                        Ok(None) => {}
                        Ok(Some(id)) => {
                            self.ipu.undo_lr_writes();
                            self.fault(id, sink);
                            return Cycle::Faulted;
                        }
                        Err(error) => {
                            // An invalid CR content leaves the state as a
                            // fault does; any other error keeps the LR
                            // writes (`Cycle._check`). The word raises.
                            if matches!(error, WordError::CrContent(_)) {
                                self.ipu.undo_lr_writes();
                            }
                            self.ipu.error = Some(error);
                            self.keep_error_trace(pc, true);
                            return Cycle::Error;
                        }
                    }
                }
                _ => {}
            }
            if !op.is_nop() {
                Self::issue(&mut self.stats, &mut self.ipu, self.words_begun, op, pc);
            }
            let traced = self
                .ipu
                .traffic
                .as_ref()
                .map(|traffic| (traffic.len(), self.ipu.vector_writes.len()));
            dispatch::execute(&mut self.ipu, op);
            if let Some((traffic, writes)) = traced
                && !op.is_nop()
            {
                self.word_ops
                    .push(trace::op_trace(&self.ipu, op, traffic, writes));
            }
            let (lanes, identity) = std::mem::take(&mut self.ipu.mult_lanes);
            self.stats.mult_lane_ops += lanes;
            self.stats.mult_identity_lane_ops += identity;
            self.arith |= self.ipu.arith;
            if self.ipu.error.is_some() {
                self.keep_error_trace(pc, false);
                return Cycle::Error;
            }
        }
        self.stats.cycles += 1;
        let outcome = match self.ipu.halt {
            Some(Halt::Halted { .. }) => Outcome::Halt,
            _ => Outcome::Retired,
        };
        if S::KEEPS {
            let slots = word
                .ops
                .iter()
                .filter(|op| !op.is_nop() && op.instruction.slot != Slot::Break)
                .copied()
                .collect();
            let reg_writes = self.reg_writes();
            self.emit(sink, pc, slots, reg_writes, outcome, None);
        } else {
            self.next_record += 1;
        }
        Cycle::Retired
    }

    /// Fetch the word at the PC and start it: F-2 outside the program, F-1
    /// (or, disabled, its flag) for a reserved encoding, then the snapshot.
    /// Returns its index in the program; `None` when it faulted.
    fn fetch<S: RecordSink>(&mut self, sink: &mut S) -> Option<usize> {
        let index = self.ipu.pc as usize;
        let Some(word) = self.program.get(index) else {
            self.fault(fault::F2, sink);
            return None;
        };
        if word.reserved {
            if self.faults.enabled(fault::F1) {
                self.fault(fault::F1, sink);
                return None;
            }
            self.faults.sticky |= 1 << fault::F1;
        }
        self.ipu.begin_word();
        self.word_ops.clear();
        Some(index)
    }

    /// Evaluate `word`'s BREAK slot against the snapshot; whether it fired.
    /// It writes nothing.
    fn break_fires(ipu: &mut Ipu, word: &DecodedWord) -> bool {
        word.ops
            .iter()
            .filter(|op| op.instruction.slot == Slot::Break)
            .for_each(|op| dispatch::execute(ipu, op));
        ipu.broke
    }

    /// The error the last word met ([`Cycle::Error`]), taken: the caller
    /// raises it. `None` once taken, or when no word met one.
    pub fn take_word_error(&mut self) -> Option<WordError> {
        self.ipu.error.take()
    }

    /// The last word's error's message, for a caller that reads only text.
    fn word_error_message(&self) -> String {
        match &self.ipu.error {
            Some(
                WordError::CrContent(message)
                | WordError::Emulator(message)
                | WordError::RegisterIndex(message)
                | WordError::Overflow(message),
            ) => message.clone(),
            None => String::new(),
        }
    }

    /// An op issues: its statistic, and its row access for the observers
    /// (`ipu_emu.xmem_access.XmemAccessObserver.issued`), in word number
    /// `word`.
    fn issue(stats: &mut Stats, ipu: &mut Ipu, word: u64, op: &DecodedOp, pc: u32) {
        match op.instruction.slot {
            // `_SLOT_STAT`
            Slot::Mult => stats.mult_active_cycles += 1,
            Slot::Acc => stats.acc_active_cycles += 1,
            _ => {}
        }
        let Some(write) = xmem_write(op.instruction) else {
            return;
        };
        if write {
            stats.xmem_writes += 1;
        } else {
            stats.xmem_reads += 1;
        }
        if ipu.events.is_none() {
            return;
        }
        let Some((base, offset)) = address_pair(op) else {
            return;
        };
        let (cr, lr) = (op.operands[base], op.operands[offset]);
        let base_value = ipu.snapshot_cr(cr);
        let access = XmemEvent::Access {
            word,
            pc,
            mnemonic: op.instruction.mnemonic,
            write,
            cr,
            base: base_value,
            lr,
            offset: ipu.regs.lr[lr as usize],
            storage_row: ipu.storage_row(base_value),
        };
        if let Some(events) = &mut ipu.events {
            events.push(access);
        }
    }

    /// The registers the word wrote, at their values now, by bank name (LRs
    /// among the vector banks), LRs by index and vector banks as merged byte
    /// ranges
    /// (`ipu_emu.commit.CommitCollector`).
    fn reg_writes(&self) -> Vec<RegWrite> {
        let mut writes: Vec<RegWrite> = (0..LR_COUNT)
            .filter(|index| self.ipu.lr_written & (1 << index) != 0)
            .map(|index| RegWrite::Scalar {
                bank: "lr",
                index: index as u32,
                value: self.ipu.regs.lr[index],
            })
            .collect();
        let mut ranges = self.ipu.vector_writes.clone();
        ranges.sort_by_key(|&(bank, start, end)| (REGISTER_BANKS[bank].name, start, end));
        let mut merged: Vec<(usize, usize, usize)> = Vec::with_capacity(ranges.len());
        for (bank, start, end) in ranges {
            match merged.last_mut() {
                Some(last) if last.0 == bank && start <= last.2 => last.2 = last.2.max(end),
                _ => merged.push((bank, start, end)),
            }
        }
        for (bank, start, end) in merged {
            let data = match self.ipu.regs.read_bytes(bank, start, end) {
                Some(data) => data.to_vec(),
                None => continue,
            };
            writes.push(RegWrite::Vector {
                bank: REGISTER_BANKS[bank].name,
                offset: start as u32,
                data,
            });
        }
        // By bank name, scalar and vector banks alike, as Python sorts them
        // (stable: each bank's writes keep their index or offset order).
        writes.sort_by_key(|write| match write {
            RegWrite::Scalar { bank, .. } | RegWrite::Vector { bank, .. } => *bank,
        });
        writes
    }

    /// Fault F-`id` at the PC: nothing of the word retires.
    fn fault<S: RecordSink>(&mut self, id: u8, sink: &mut S) {
        let pc = self.ipu.pc;
        self.ipu.halt = Some(Halt::Faulted { pc, fault: id });
        self.faults.sticky |= 1 << id;
        let fault = Some(FaultInfo { id, pc });
        self.emit(sink, pc, Vec::new(), Vec::new(), Outcome::Fault, fault);
    }

    fn emit<S: RecordSink>(
        &mut self,
        sink: &mut S,
        pc_before: u32,
        slots: Vec<DecodedOp>,
        reg_writes: Vec<RegWrite>,
        outcome: Outcome,
        fault: Option<FaultInfo>,
    ) {
        // A fault record's word ran nothing; the word state may be stale.
        let (arith_events, xmem_writes, meta_writes, ops) = if fault.is_some() {
            (0, Vec::new(), Vec::new(), None)
        } else {
            (
                self.ipu.arith,
                trace::xmem_writes(&self.ipu),
                trace::meta_writes(&self.ipu),
                self.profiling().then(|| std::mem::take(&mut self.word_ops)),
            )
        };
        sink.push(CommitRecord {
            cycle: self.next_record,
            pc_before,
            pc_after: self.ipu.pc,
            slots,
            reg_writes,
            outcome,
            fault,
            arith_events,
            xmem_writes,
            meta_writes,
            ops,
        });
        self.next_record += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_no_program_imem_runs_as_idle_words_then_faults_f2() {
        let mut model = Model::new(0);
        let cycles = model.run_quietly(None).expect("a new model runs");
        assert_eq!(cycles, u64::from(INST_MEM_WORDS));
        let status = model.status();
        assert_eq!(status.state, RunState::Faulted);
        assert_eq!(status.pc, INST_MEM_WORDS);
        assert_eq!(status.fault, Some(fault::F2));
    }

    #[test]
    fn a_fault_id_past_the_enable_bits_is_an_error() {
        let mut model = Model::new(0);
        assert!(model.set_fault_enable(FAULT_IDS, true).is_err());
        assert!(model.set_fault_enable(u8::MAX, false).is_err());
        assert!(model.fault_enabled(FAULT_IDS).is_err());
        assert_eq!(model.fault_enabled(fault::F1), Ok(true));
    }

    #[test]
    fn a_register_range_past_usize_is_an_error() {
        let mut model = Model::new(0);
        let error = model.write_register_bytes("r", usize::MAX, &[1, 2]);
        assert!(error.is_err());
        assert!(model.write_register_bytes("lr", usize::MAX, &[1]).is_err());
    }

    #[test]
    fn a_run_in_chunks_is_the_run_in_one() {
        let mut whole = Model::new(0);
        let mut whole_records = Vec::new();
        let cycles = whole.run(Some(100), &mut whole_records);
        let mut chunked = Model::new(0);
        let mut cursor = chunked.run_start(Some(100)).expect("a new model runs");
        let (mut records, mut chunk) = (Vec::new(), Vec::new());
        let mut chunks = 0;
        while !chunked.run_some(&mut cursor, &mut chunk, 7) {
            assert!(chunk.len() <= 7, "a chunk keeps at most its budget");
            records.append(&mut chunk);
            chunks += 1;
        }
        records.append(&mut chunk);
        assert_eq!(chunks, 14);
        assert!(cursor.done());
        assert_eq!(cycles, Ok(cursor.cycles()));
        assert_eq!(format!("{records:?}"), format!("{whole_records:?}"));
        assert_eq!(chunked.status(), whole.status());
        assert_eq!(chunked.stats(), whole.stats());
    }

    #[test]
    fn a_words_register_writes_are_sorted_by_bank_name_scalar_or_vector() {
        let mut model = Model::new(0);
        let bank = |name| RegFile::bank(name).expect("a bank");
        model.ipu.lr_written = 1 << 3;
        model.ipu.vector_writes = vec![(bank("r_mask"), 0, 4), (bank("aaq_lut"), 0, 4)];
        let banks: Vec<&str> = model
            .reg_writes()
            .iter()
            .map(|write| match write {
                RegWrite::Scalar { bank, .. } | RegWrite::Vector { bank, .. } => *bank,
            })
            .collect();
        assert_eq!(banks, ["aaq_lut", "lr", "r_mask"]);
    }
}
