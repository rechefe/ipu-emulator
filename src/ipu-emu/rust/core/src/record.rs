//! Commit records, kept as plain data: the Python side builds its
//! `CommitRecord` only from the ones it asks for.

use crate::isa::Slot;
use crate::machine::Traffic;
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

/// A register write, at its end-of-word value (`ipu_emu.commit.RegWrite`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegWrite {
    /// Register `index` of scalar bank `bank` holds `value`.
    Scalar {
        bank: &'static str,
        index: u32,
        value: u32,
    },
    /// Vector bank `bank` holds `data` from byte `offset`.
    Vector {
        bank: &'static str,
        offset: u32,
        data: Vec<u8>,
    },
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
    /// The arithmetic events the word raised, bit `n` for `ARITH_EVENTS[n]`
    /// (none for a fault record).
    pub arith_events: u32,
    /// The XMEM ranges the word wrote, merged, each from its first byte at
    /// its end-of-word bytes (`ipu_emu.commit.XmemWrite`; none for a fault
    /// record).
    pub xmem_writes: Vec<(u64, Vec<u8>)>,
    /// The XMEM metadata words the word wrote, by unit address, sorted, at
    /// their end-of-word values (`ipu_emu.commit.XmemMetaWrite`).
    pub meta_writes: Vec<(u64, u16)>,
    /// What each op the word ran did, while the alias profile asks for it
    /// ([`OpTrace`]); `None` otherwise, and for a fault record.
    pub ops: Option<Vec<OpTrace>>,
}

/// What one op of a word did, for the alias profile's replay
/// (`ipu_emu.rust_alias`): the register and XMEM events Python's observers
/// hear while its handler runs. Every op that runs has one, NOPs and the
/// BREAK slot aside, in the order the ops ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpTrace {
    pub slot: Slot,
    /// The vector register ranges it wrote, `(bank, start, end)` in bytes,
    /// in order.
    pub vector_writes: Vec<(&'static str, usize, usize)>,
    /// Its XMEM reads and writes, with their bytes, in order.
    pub traffic: Vec<Traffic>,
}

/// A word that raised an error that is no fault, for the alias profile's
/// replay: its PC and the ops that ran. In the check phase (`in_check`),
/// the ops are the LR sub-slots, which retired; otherwise the last op is the
/// one that raised, which issued and did not retire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorTrace {
    pub pc: u32,
    pub ops: Vec<OpTrace>,
    pub in_check: bool,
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
