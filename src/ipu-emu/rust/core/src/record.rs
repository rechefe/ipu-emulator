//! Commit records, kept as plain data: the Python side builds its
//! `CommitRecord` only from the ones it asks for.

use crate::word::DecodedOp;

/// How a word ended (`ipu_emu.commit.Outcome`, without `break`: the model's
/// step and run never stop at a BREAK slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Retired,
    Halt,
    Fault,
}

impl Outcome {
    /// The outcome as the commit record schema writes it.
    pub const fn name(self) -> &'static str {
        match self {
            Outcome::Retired => "retired",
            Outcome::Halt => "halt",
            Outcome::Fault => "fault",
        }
    }
}

/// The fault a word raised: F-`id` at `pc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultInfo {
    pub id: u8,
    pub pc: u32,
}

/// A scalar register write: register `index` of bank `bank` holds `value` at
/// the end of the word (`ipu_emu.commit.RegWrite`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegWrite {
    pub bank: &'static str,
    pub index: u32,
    pub value: u32,
}

/// One word, as the commit record schema describes it.
#[derive(Clone, Debug)]
pub struct CommitRecord {
    /// Records before this one since the program was loaded.
    pub cycle: u64,
    pub pc_before: u32,
    pub pc_after: u32,
    /// The word's non-NOP ops, in issue order.
    pub slots: Vec<DecodedOp>,
    /// The registers the word wrote, by bank name then index.
    pub reg_writes: Vec<RegWrite>,
    pub outcome: Outcome,
    pub fault: Option<FaultInfo>,
}

/// Where a run puts its records.
pub trait RecordSink {
    /// Whether records are kept at all; when not, none is built.
    const KEEPS: bool;

    /// Take one record.
    fn push(&mut self, record: CommitRecord);
}

impl RecordSink for Vec<CommitRecord> {
    const KEEPS: bool = true;

    fn push(&mut self, record: CommitRecord) {
        Vec::push(self, record);
    }
}

/// A sink that keeps nothing: a run builds no record.
pub struct Discard;

impl RecordSink for Discard {
    const KEEPS: bool = false;

    fn push(&mut self, _record: CommitRecord) {}
}
