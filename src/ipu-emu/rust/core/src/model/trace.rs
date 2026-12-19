//! What a word did beyond its register writes: the XMEM it wrote, for its
//! commit record, and each op's events, for the alias profile's replay
//! (`ipu_emu.rust_alias`), which shows Python's observers the events its
//! cycle would.

use super::Model;
use crate::isa::REGISTER_BANKS;
use crate::machine::Ipu;
use crate::record::{ErrorTrace, OpTrace};
use crate::word::DecodedOp;
use crate::xmem::METADATA_UNIT_BYTES;

/// The XMEM ranges the word wrote, sorted, overlapping and touching ones
/// joined, each with its bytes now (`ipu_emu.commit._merged`).
pub(super) fn xmem_writes(ipu: &Ipu) -> Vec<(u64, Vec<u8>)> {
    let mut ranges = ipu.xmem_written.clone();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
        .into_iter()
        .map(|(start, end)| {
            let mut data = vec![0; (end - start) as usize];
            ipu.xmem.read_into(start as usize, &mut data);
            (start, data)
        })
        .collect()
}

/// The metadata words the word wrote, by the address it wrote each at (a
/// unit's first byte), sorted and each once, with its value now.
pub(super) fn meta_writes(ipu: &Ipu) -> Vec<(u64, u16)> {
    let mut addresses = ipu.metadata_written.clone();
    addresses.sort_unstable();
    addresses.dedup();
    addresses
        .into_iter()
        .map(|address| {
            debug_assert_eq!(address as usize % METADATA_UNIT_BYTES, 0);
            (address, ipu.xmem.metadata(address as usize))
        })
        .collect()
}

/// What `op` did: the vector writes and XMEM traffic since `writes` and
/// `traffic` (their counts before its handler ran).
pub(super) fn op_trace(ipu: &Ipu, op: &DecodedOp, traffic: usize, writes: usize) -> OpTrace {
    OpTrace {
        slot: op.instruction.slot,
        vector_writes: ipu.vector_writes[writes..]
            .iter()
            .map(|&(bank, start, end)| (REGISTER_BANKS[bank].name, start, end))
            .collect(),
        traffic: ipu
            .traffic
            .as_ref()
            .map_or_else(Vec::new, |all| all[traffic..].to_vec()),
    }
}

impl Model {
    /// Start or stop tracing each word's ops for the alias profile
    /// ([`OpTrace`] in each record, [`Model::take_error_trace`]).
    pub fn set_profiling(&mut self, on: bool) {
        self.ipu.traffic = on.then(Vec::new);
        self.word_ops.clear();
        self.error_trace = None;
    }

    /// Whether each word's ops are traced ([`Model::set_profiling`]).
    pub fn profiling(&self) -> bool {
        self.ipu.traffic.is_some()
    }

    /// Keep the word in progress's ops as the last error's, while profiling.
    pub(super) fn keep_error_trace(&mut self, pc: u32, in_check: bool) {
        if self.profiling() {
            self.error_trace = Some(ErrorTrace {
                pc,
                ops: std::mem::take(&mut self.word_ops),
                in_check,
            });
        }
    }

    /// The last word error's ops ([`ErrorTrace`]), taken; `None` once taken
    /// or when not profiling.
    pub fn take_error_trace(&mut self) -> Option<ErrorTrace> {
        self.error_trace.take()
    }
}
