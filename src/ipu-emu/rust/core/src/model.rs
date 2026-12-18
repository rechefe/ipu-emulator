//! The reference model: host checks, run control, statistics and commit
//! records around the machine (`ipu_emu.reference.ReferenceModel`).

use crate::dispatch;
use crate::isa::{ARITH_EVENTS, INST_MEM_WORDS, LR_COUNT, Slot, WORD_BYTES, fault};
use crate::machine::{Halt, Ipu, RegFile, RegValue};
use crate::record::{CommitRecord, Discard, FaultInfo, Outcome, RecordSink, RegWrite};
use crate::word::{DecodedOp, DecodedWord, decode_word, idle_word};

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
    /// The sticky arithmetic flags, bit `n` for `ARITH_EVENTS[n]`. No ported
    /// instruction raises an arithmetic event yet (ACC and AAQ do).
    arith: u32,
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
        }
    }

    /// Return to reset (`IpuState.reset`): the registers, the PC, the
    /// statistics, the fault enables and flags and the arithmetic flags. IMEM,
    /// the program and the cycle limit are kept; record numbering restarts.
    pub fn reset(&mut self) {
        self.ipu = Ipu::default();
        self.started = false;
        self.next_record = 0;
        self.stats = Stats::default();
        self.faults = Faults::default();
        self.arith = 0;
    }

    /// Set or clear F-`id`'s enable bit. Clearing F-2 to F-6 is refused: what
    /// a word does with one disabled is not decided (OQ-2).
    pub fn set_fault_enable(&mut self, id: u8, enabled: bool) -> Result<(), String> {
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

    /// Fails unless the host may write the PC: halted, and not after a run
    /// that halted (reset or load first).
    pub fn check_pc_writable(&self) -> Result<(), String> {
        self.check_writable()?;
        if self.started {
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
            None if !self.started => (RunState::Halted, self.ipu.pc, None),
            None => (RunState::Running, self.ipu.pc, None),
        };
        Status { state, pc, fault }
    }

    /// The statistics since the program was loaded.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Fails unless the host may write: only while halted.
    pub fn check_writable(&self) -> Result<(), String> {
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
        self.ipu.pc = 0;
        self.ipu.halt = None;
        self.started = false;
        self.next_record = 0;
        self.stats = Stats::default();
        Ok(())
    }

    /// Run one word; its record. A step has no cycle limit.
    pub fn step(&mut self) -> Result<CommitRecord, String> {
        self.check_steppable()?;
        self.begin();
        let mut records = Vec::with_capacity(1);
        self.cycle(&mut records);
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
        self.check_steppable()?;
        self.begin();
        let limit = max_cycles.unwrap_or(self.cycle_limit);
        let mut cycles: u64 = 0;
        while self.ipu.halt.is_none() {
            if limit != 0 && i128::from(cycles) >= i128::from(limit) {
                if self.faults.enabled(fault::F9) {
                    self.fault(fault::F9, sink);
                    break;
                }
                // Disabled: the run goes on past the limit, with F-9 sticky.
                self.faults.sticky |= 1 << fault::F9;
            }
            if self.cycle(sink) {
                cycles += 1;
            }
        }
        self.started = true;
        Ok(cycles)
    }

    /// [`Model::run`], keeping no record.
    pub fn run_quietly(&mut self, max_cycles: Option<i64>) -> Result<u64, String> {
        self.run(max_cycles, &mut Discard)
    }

    fn check_steppable(&self) -> Result<(), String> {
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

    /// Start a step or run: the first one after a load starts the statistics.
    fn begin(&mut self) {
        if !self.started {
            self.stats = Stats::default();
        }
    }

    /// Run the word at the PC; whether it retired (else it faulted). The
    /// BREAK slot is not evaluated (`honour_break=False`). As in
    /// `ipu_emu.cycle`: F-1 (or, disabled, its flag) before anything runs,
    /// the snapshot, then the slots in issue order, F-3 before the first LR
    /// sub-slot writes.
    fn cycle<S: RecordSink>(&mut self, sink: &mut S) -> bool {
        let pc = self.ipu.pc;
        let Some(word) = self.program.get(pc as usize) else {
            self.fault(fault::F2, sink);
            return false;
        };
        if word.reserved {
            if self.faults.enabled(fault::F1) {
                self.fault(fault::F1, sink);
                return false;
            }
            self.faults.sticky |= 1 << fault::F1;
        }
        self.ipu.begin_word();
        let mut lr_checked = false;
        for op in &word.ops {
            match op.instruction.slot {
                Slot::Break => continue,
                Slot::Lr if !lr_checked => {
                    lr_checked = true;
                    if word.lr_conflict {
                        self.fault(fault::F3, sink);
                        return false;
                    }
                }
                _ => {}
            }
            dispatch::execute(&mut self.ipu, op);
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
        true
    }

    /// The registers the word wrote, at their values now, by bank then index.
    fn reg_writes(&self) -> Vec<RegWrite> {
        (0..LR_COUNT)
            .filter(|index| self.ipu.lr_written & (1 << index) != 0)
            .map(|index| RegWrite {
                bank: "lr",
                index: index as u32,
                value: self.ipu.regs.lr[index],
            })
            .collect()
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
        sink.push(CommitRecord {
            cycle: self.next_record,
            pc_before,
            pc_after: self.ipu.pc,
            slots,
            reg_writes,
            outcome,
            fault,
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
}
