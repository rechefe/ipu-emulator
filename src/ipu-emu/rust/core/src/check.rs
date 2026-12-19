//! What a word's check phase finds (`ipu_emu.cycle.Cycle._check`): a fault,
//! or a CR whose content no layout allows (`CrContentError`, ADR 0007).
//!
//! A fault halts the model in the word's record. Invalid CR content is no
//! fault: Python raises `CrContentError` (a `ConfigurationError`) from the
//! step or run, with the word's LR writes undone and nothing of it retired.

use crate::dispatch;
use crate::machine::Ipu;
use crate::word::DecodedWord;

/// What one op's predicate found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// Fault F-`n`.
    Fault(u8),
    /// Invalid CR content: `CrContentError`'s message, word for word.
    Content(String),
}

/// A predicate's result as the check phase reads it: a fault's ID
/// (`Option<u8>`) or a [`Found`].
pub trait IntoFound {
    /// The result as a [`Found`].
    fn found(self) -> Option<Found>;
}

impl IntoFound for Option<u8> {
    fn found(self) -> Option<Found> {
        self.map(Found::Fault)
    }
}

impl IntoFound for Option<Found> {
    fn found(self) -> Option<Found> {
        self
    }
}

/// The check phase (`ipu_emu.cycle.Cycle._check`): every op's predicate,
/// after the LR slot, in issue order. The first op that finds invalid CR
/// content raises at once, whatever faults were found; otherwise the lowest
/// fault found.
pub fn check_phase(ipu: &Ipu, word: &DecodedWord) -> Option<Found> {
    let mut lowest = None;
    for op in &word.ops {
        match dispatch::check(ipu, op) {
            Some(Found::Fault(id)) => lowest = Some(lowest.map_or(id, |low: u8| low.min(id))),
            Some(content) => return Some(content),
            None => {}
        }
    }
    lowest.map(Found::Fault)
}
