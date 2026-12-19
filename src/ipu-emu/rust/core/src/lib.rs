//! The IPU emulator in Rust: the backend of `ipu_emu.reference.ReferenceModel`
//! (planning/rust-port, phase 1).
//!
//! The Python emulator is the reference: every behaviour here is checked against
//! it through the reference-model API, bit for bit (D2, D11). The ISA comes from
//! two generated modules, never from hand-written tables (D10): `isa` (the word
//! layout and every instruction) and `dispatch` (which instructions have a
//! handler in `slots`). An instruction without a handler is not yet ported:
//! [`Model::load_program`] refuses a program that uses one.

pub mod check;
pub mod cr_contents;
pub mod isa;
pub mod machine;
pub mod model;
pub mod numerics;
pub mod record;
pub mod word;
pub mod xmem;

mod dispatch;
mod slots;

pub use model::{
    DebugEnd, DebugProgress, InstructionFacts, LoadError, Model, NotPorted, RunCursor, RunState,
    Stats, Status, StopReasons, instruction_facts,
};
pub use record::{CommitRecord, Discard, FaultInfo, Outcome};
