//! A debugger's run (`ipu_emu.emulator.run_with_debug`), a stop at a time.
//!
//! The run is driven from outside, so that no borrow of the model is held
//! while the debugger's callback runs: [`Model::debug_begin`] starts it,
//! [`Model::debug_next_stop`] runs to the next stop, the caller reports the
//! stop and calls back, [`Model::debug_resume`] carries on after the callback,
//! and [`Model::debug_finish`] ends it, however it ends. Between a stop and
//! the resume the model is stopped ([`Model::at_stop`]): the host may read
//! and write registers and the PC, and every other call is refused.
//!
//! The breakpoints and the run target are passed to each
//! [`Model::debug_next_stop`]: the caller reads them when the run starts and
//! after each callback, never per word.

use super::{Cycle, Model};
use crate::isa::{INST_MEM_WORDS, fault};
use crate::record::{CommitRecord, Discard};

/// Why a debug run stopped, in the order Python names the reasons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StopReasons(u8);

impl StopReasons {
    pub const ENTRY: u8 = 1;
    pub const BREAKPOINT: u8 = 1 << 1;
    pub const RUN_TARGET: u8 = 1 << 2;
    pub const STEP: u8 = 1 << 3;
    pub const BREAK_INSTRUCTION: u8 = 1 << 4;

    /// Each reason's name, in bit order (`RunControl.stop_reason`).
    const NAMES: [&'static str; 5] = [
        "entry",
        "breakpoint",
        "run target",
        "step",
        "BREAK instruction",
    ];

    /// No reason.
    pub const fn none() -> Self {
        StopReasons(0)
    }

    /// The reasons of `bits`.
    pub const fn from_bits(bits: u8) -> Self {
        StopReasons(bits)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn add(&mut self, reason: u8) {
        self.0 |= reason;
    }

    /// The reasons as `RunControl.report_stop` takes them: joined by ", ".
    pub fn describe(self) -> String {
        Self::NAMES
            .iter()
            .enumerate()
            .filter(|(bit, _)| self.0 & (1 << bit) != 0)
            .map(|(_, name)| *name)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// How a debug run ended ([`Model::debug_finish`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugEnd {
    /// The words the run retired.
    pub cycles: u64,
    /// The PC of the last word it retired; `None` before the first.
    pub last_pc: Option<u32>,
    /// Whether a debugger's quit ended it.
    pub quit: bool,
}

/// A debug run in progress.
/// What [`Model::debug_next_stop`] reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugProgress {
    /// A stop, for these reasons: report it, call back, resume.
    Stop(StopReasons),
    /// The run ended: a HALT word or a fault.
    Ended,
    /// The word budget ran out between words: call again to go on.
    Paused,
}

#[derive(Clone, Debug)]
pub(super) struct DebugRun {
    /// The cycle limit (0: none; negative: F-9 before the first word).
    limit: i64,
    /// The words retired so far.
    cycles: u64,
    /// `Stats::cycles` when the run began: what the statistics report until
    /// it ends.
    pub(super) base_cycles: u64,
    last_pc: Option<u32>,
    entry_pending: bool,
    stepping: bool,
    /// Stopped: the caller's callback runs.
    pub(super) at_stop: bool,
    /// The records of the words run, when the run keeps them (an alias
    /// profile reads them); taken with [`Model::debug_take_records`].
    records: Option<Vec<CommitRecord>>,
}

impl Model {
    /// Start a debug run: as a run starts, with the limit `max_cycles`
    /// (`None`: the model's), stopping first before the first word when
    /// `break_on_entry`.
    pub fn debug_begin(
        &mut self,
        max_cycles: Option<i64>,
        break_on_entry: bool,
        keep_records: bool,
    ) -> Result<(), String> {
        self.check_steppable()?;
        self.begin();
        self.debug = Some(DebugRun {
            limit: max_cycles.unwrap_or(self.cycle_limit),
            cycles: 0,
            base_cycles: self.stats.cycles,
            last_pc: None,
            entry_pending: break_on_entry,
            stepping: false,
            at_stop: false,
            records: keep_records.then(Vec::new),
        });
        Ok(())
    }

    /// Run to the next stop: at a PC in `breakpoints` (sorted), at
    /// `run_target`, after a step, at the entry, or at a BREAK slot that
    /// fires. Returns its reasons, the model then being stopped before the
    /// word at the PC; `None` once the run ended on a HALT or a fault.
    pub fn debug_next_stop(
        &mut self,
        breakpoints: &[u32],
        run_target: Option<u32>,
        budget: u64,
    ) -> Result<DebugProgress, String> {
        let mut run = self.debug.take().ok_or("no debug run is in progress")?;
        if run.at_stop {
            self.debug = Some(run);
            return Err("the debug run is stopped: resume it first".to_string());
        }
        let progress = self.run_to_stop(&mut run, breakpoints, run_target, budget);
        run.at_stop = matches!(progress, DebugProgress::Stop(_));
        self.debug = Some(run);
        Ok(progress)
    }

    /// The records the debug run in progress keeps now.
    pub fn debug_kept(&self) -> usize {
        self.debug
            .as_ref()
            .and_then(|run| run.records.as_ref())
            .map_or(0, Vec::len)
    }

    fn run_to_stop(
        &mut self,
        run: &mut DebugRun,
        breakpoints: &[u32],
        run_target: Option<u32>,
        budget: u64,
    ) -> DebugProgress {
        let mut words: u64 = 0;
        while self.ipu.halt.is_none() {
            if words == budget {
                return DebugProgress::Paused;
            }
            words += 1;
            if run.limit != 0 && i128::from(run.cycles) >= i128::from(run.limit) {
                if self.faults.enabled(fault::F9) {
                    match run.records.as_mut() {
                        Some(records) => self.fault(fault::F9, records),
                        None => self.fault(fault::F9, &mut Discard),
                    }
                    return DebugProgress::Ended;
                }
                self.faults.sticky |= 1 << fault::F9;
            }
            let pc = self.ipu.pc;
            let mut reasons = StopReasons::none();
            if run.entry_pending {
                reasons.add(StopReasons::ENTRY);
                run.entry_pending = false;
            }
            if breakpoints.binary_search(&pc).is_ok() {
                reasons.add(StopReasons::BREAKPOINT);
            }
            if run_target == Some(pc) {
                reasons.add(StopReasons::RUN_TARGET);
            }
            if run.stepping {
                reasons.add(StopReasons::STEP);
            }
            // A requested stop does not run the word, but still evaluates its
            // BREAK slot, so that simultaneous causes make one stop.
            let outcome = if reasons.is_empty() {
                self.debug_cycle(run, true)
            } else {
                let fetched = match run.records.as_mut() {
                    Some(records) => self.fetch(records),
                    None => self.fetch(&mut Discard),
                };
                match fetched {
                    None => Cycle::Faulted,
                    Some(index) if Self::break_fires(&mut self.ipu, &self.program[index]) => {
                        Cycle::Break
                    }
                    Some(_) => Cycle::Retired,
                }
            };
            match outcome {
                // An error ends the run too; the caller raises it
                // ([`Model::take_word_error`]).
                Cycle::Faulted | Cycle::Error => return DebugProgress::Ended,
                Cycle::Break => reasons.add(StopReasons::BREAK_INSTRUCTION),
                Cycle::Retired if reasons.is_empty() => {
                    run.last_pc = Some(pc);
                    run.cycles += 1;
                    continue;
                }
                Cycle::Retired => {}
            }
            return DebugProgress::Stop(reasons);
        }
        DebugProgress::Ended
    }

    /// One word of the debug run, its record kept when the run keeps them.
    fn debug_cycle(&mut self, run: &mut DebugRun, honour_break: bool) -> Cycle {
        match run.records.as_mut() {
            Some(records) => self.cycle(records, honour_break),
            None => self.cycle(&mut Discard, honour_break),
        }
    }

    /// The records the debug run in progress kept since the last take.
    pub fn debug_take_records(&mut self) -> Vec<CommitRecord> {
        self.debug
            .as_mut()
            .and_then(|run| run.records.as_mut())
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// The words the debug run retired so far (the callback's `cycles`).
    pub fn debug_cycles(&self) -> Option<u64> {
        self.debug.as_ref().map(|run| run.cycles)
    }

    /// The PC of the last word the debug run retired.
    pub fn debug_last_pc(&self) -> Option<u32> {
        self.debug.as_ref().and_then(|run| run.last_pc)
    }

    /// Carry on after the callback of a stop: quit there when `quit` (or
    /// when the callback moved the PC past IMEM), else run the paused word
    /// once, whatever PC the callback left, and step again after it when
    /// `step`. Returns whether the run ended (a quit); a word that faults
    /// ends it at the next [`Model::debug_next_stop`], and a word's error is
    /// the caller's to raise ([`Model::take_word_error`]).
    pub fn debug_resume(&mut self, quit: bool, step: bool) -> Result<bool, String> {
        let mut run = self.debug.take().ok_or("no debug run is in progress")?;
        if !run.at_stop {
            self.debug = Some(run);
            return Err("the debug run is not stopped".to_string());
        }
        run.at_stop = false;
        if quit || self.ipu.pc >= INST_MEM_WORDS {
            self.quit = quit;
            self.debug = Some(run);
            return Ok(true);
        }
        run.stepping = step;
        let pc = self.ipu.pc;
        if self.debug_cycle(&mut run, false) == Cycle::Retired {
            run.last_pc = Some(pc);
            run.cycles += 1;
        }
        self.debug = Some(run);
        Ok(false)
    }

    /// End the debug run, however it ended: `interrupted` when the caller's
    /// callback was interrupted (Ctrl-C), which quits it where it stopped.
    pub fn debug_finish(&mut self, interrupted: bool) -> Result<DebugEnd, String> {
        let run = self.debug.take().ok_or("no debug run is in progress")?;
        // An interrupt is a quit only while the run could go on: one that
        // arrives after a HALT word or a fault leaves the run as it ended.
        if interrupted && self.ipu.halt.is_none() {
            self.quit = true;
        }
        self.started = true;
        Ok(DebugEnd {
            cycles: run.cycles,
            last_pc: run.last_pc,
            quit: self.quit,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_read_as_python_joins_them() {
        let reasons = StopReasons::from_bits(StopReasons::ENTRY | StopReasons::BREAK_INSTRUCTION);
        assert_eq!(reasons.describe(), "entry, BREAK instruction");
        assert_eq!(StopReasons::none().describe(), "");
    }

    #[test]
    fn an_entry_stop_refuses_every_call_but_the_host_writes() {
        let mut model = Model::new(0);
        model
            .debug_begin(None, true, false)
            .expect("a new model debug-runs");
        let stop = model
            .debug_next_stop(&[], None, u64::MAX)
            .expect("in a run");
        assert_eq!(
            stop,
            DebugProgress::Stop(StopReasons::from_bits(StopReasons::ENTRY))
        );
        assert!(model.at_stop());
        assert!(model.reset(1).is_err());
        assert!(model.bind_tables(None).is_err());
        assert!(model.write_xmem(0, &[1]).is_ok());
        assert!(model.write_xmem_metadata(0, 1).is_ok());
        assert!(model.set_fault_enable(fault::F1, false).is_err());
        assert!(model.check_pc_writable().is_ok());
        assert!(model.write_register_bytes("lr", 0, &[1, 0, 0, 0]).is_ok());
        assert_eq!(model.debug_resume(true, false), Ok(true));
        let end = model.debug_finish(false).expect("in a run");
        assert_eq!((end.cycles, end.last_pc, end.quit), (0, None, true));
        assert!(!model.at_stop());
    }

    #[test]
    fn a_breakpoint_stops_before_its_word_and_a_step_after_it() {
        let mut model = Model::new(0);
        model
            .debug_begin(None, false, false)
            .expect("a new model debug-runs");
        let at = model
            .debug_next_stop(&[3], None, u64::MAX)
            .expect("in a run");
        assert_eq!(
            at,
            DebugProgress::Stop(StopReasons::from_bits(StopReasons::BREAKPOINT))
        );
        assert_eq!(
            (model.debug_cycles(), model.debug_last_pc()),
            (Some(3), Some(2))
        );
        assert_eq!(model.debug_resume(false, true), Ok(false));
        let next = model
            .debug_next_stop(&[3], None, u64::MAX)
            .expect("in a run");
        assert_eq!(
            next,
            DebugProgress::Stop(StopReasons::from_bits(StopReasons::STEP))
        );
        assert_eq!(model.debug_last_pc(), Some(3));
        assert_eq!(model.debug_resume(false, false), Ok(false));
        assert_eq!(
            model.debug_next_stop(&[3], None, u64::MAX),
            Ok(DebugProgress::Ended),
            "runs to F-2"
        );
        let end = model.debug_finish(false).expect("in a run");
        assert_eq!(end.cycles, u64::from(INST_MEM_WORDS));
        assert_eq!(model.status().fault, Some(fault::F2));
    }

    #[test]
    fn a_budget_pauses_between_words_and_a_reset_ends_the_run() {
        let mut model = Model::new(0);
        model
            .debug_begin(None, false, true)
            .expect("a new model debug-runs");
        let paused = model.debug_next_stop(&[], None, 5).expect("in a run");
        assert_eq!(paused, DebugProgress::Paused);
        assert!(!model.at_stop());
        assert_eq!((model.debug_cycles(), model.debug_kept()), (Some(5), 5));
        assert_eq!(model.debug_take_records().len(), 5);
        assert_eq!(model.debug_kept(), 0);
        // The caller never finishes the run: a reset ends it.
        model.reset(1).expect("not at a stop");
        assert_eq!(model.debug_cycles(), None);
        assert!(model.run_quietly(Some(3)).is_ok());
    }

    #[test]
    fn an_interrupt_after_the_run_ended_is_no_quit() {
        let mut model = Model::new(0);
        model
            .debug_begin(Some(2), false, false)
            .expect("a new model debug-runs");
        let end = model.debug_next_stop(&[], None, u64::MAX);
        assert_eq!(end, Ok(DebugProgress::Ended), "F-9");
        let end = model.debug_finish(true).expect("in a run");
        assert!(!end.quit);
    }
}
