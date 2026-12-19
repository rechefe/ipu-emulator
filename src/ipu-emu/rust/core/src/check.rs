//! What a word's check phase finds (`ipu_emu.cycle.Cycle._check`): a fault,
//! or an error that is no fault, which Python raises from the step or run.
//!
//! A fault halts the model in the word's record. Invalid CR content
//! (`CrContentError`, ADR 0007) is no fault: the word's LR writes are undone
//! and nothing of it retires. Any other error a predicate meets (an operand
//! that names no register, `RegisterIndexError`) keeps the LR writes, as
//! Python's check phase undoes them for `CrContentError` alone.

use crate::cr_contents::ContentError;
use crate::dispatch;
use crate::machine::{Ipu, WordError};
use crate::word::DecodedWord;

/// What a check-phase predicate returns (`dispatch::check`): the fault's
/// ID, or `None`; a predicate that can raise returns a `Result` of that.
pub trait IntoCheck {
    /// The result as the check phase reads it.
    fn into_check(self) -> Result<Option<u8>, WordError>;
}

impl IntoCheck for Option<u8> {
    fn into_check(self) -> Result<Option<u8>, WordError> {
        Ok(self)
    }
}

impl IntoCheck for Result<Option<u8>, WordError> {
    fn into_check(self) -> Result<Option<u8>, WordError> {
        self
    }
}

impl From<ContentError> for WordError {
    fn from(error: ContentError) -> Self {
        WordError::CrContent(error.0)
    }
}

/// The check phase (`ipu_emu.cycle.Cycle._check`): every op's predicate,
/// after the LR slot, in issue order. The first op whose predicate raises
/// raises at once, whatever faults were found; otherwise the lowest fault
/// found.
///
/// # Errors
///
/// The error the first raising predicate met.
pub fn check_phase(ipu: &Ipu, word: &DecodedWord) -> Result<Option<u8>, WordError> {
    let mut lowest: Option<u8> = None;
    for op in &word.ops {
        if let Some(id) = dispatch::check(ipu, op)? {
            lowest = Some(lowest.map_or(id, |low| low.min(id)));
        }
    }
    Ok(lowest)
}
