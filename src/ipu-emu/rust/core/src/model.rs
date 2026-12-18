//! The reference model: host checks, run control, statistics and commit
//! records around the machine (`ipu_emu.reference.ReferenceModel`).

use crate::dispatch;
use crate::isa::{INST_MEM_WORDS, Slot, WORD_BYTES, fault};
use crate::machine::{Halt, Ipu};
use crate::record::{CommitRecord, Discard, FaultInfo, Outcome, RecordSink};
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

/// One IPU as the RTL verification sees it.
pub struct Model {
    ipu: Ipu,
    program: Vec<DecodedWord>,
    started: bool,
    cycle_limit: i64,
    next_record: u64,
    stats: Stats,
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
            started: false,
            cycle_limit,
            next_record: 0,
            stats: Stats::default(),
        }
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
        self.program = program;
        self.ipu = Ipu::default();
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
                self.fault(fault::F9, sink);
                break;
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

    /// Run the word at the PC; whether it retired (else it faulted).
    fn cycle<S: RecordSink>(&mut self, sink: &mut S) -> bool {
        let pc = self.ipu.pc;
        let Some(word) = self.program.get(pc as usize) else {
            self.fault(fault::F2, sink);
            return false;
        };
        if word.reserved {
            self.fault(fault::F1, sink);
            return false;
        }
        for op in &word.ops {
            dispatch::execute(&mut self.ipu, op);
        }
        self.stats.cycles += 1;
        let outcome = match self.ipu.halt {
            Some(Halt::Halted { .. }) => Outcome::Halt,
            _ => Outcome::Retired,
        };
        if S::KEEPS {
            let slots = word.ops.iter().filter(|op| !op.is_nop()).copied().collect();
            self.emit(sink, pc, slots, outcome, None);
        } else {
            self.next_record += 1;
        }
        true
    }

    /// Fault F-`id` at the PC: nothing of the word retires.
    fn fault<S: RecordSink>(&mut self, id: u8, sink: &mut S) {
        let pc = self.ipu.pc;
        self.ipu.halt = Some(Halt::Faulted { pc, fault: id });
        let fault = Some(FaultInfo { id, pc });
        self.emit(sink, pc, Vec::new(), Outcome::Fault, fault);
    }

    fn emit<S: RecordSink>(
        &mut self,
        sink: &mut S,
        pc_before: u32,
        slots: Vec<DecodedOp>,
        outcome: Outcome,
        fault: Option<FaultInfo>,
    ) {
        sink.push(CommitRecord {
            cycle: self.next_record,
            pc_before,
            pc_after: self.ipu.pc,
            slots,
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
}
