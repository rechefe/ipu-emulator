//! LOAD slot handlers: XMEM rows into the multiply stage, R_CYCLIC and R_MASK
//! (`ipu_emu.slots.load`).
//!
//! A row is `LANES` elements: 128 B in NX8 mode, 512 B in FP32 mode.
//! `offset` and `index` are LRs read forwarded (after the LR slot's writes),
//! `base` a CR read at cycle start. Each `check_*` predicate is the word's
//! check phase: a word whose predicate finds a fault runs no handler, so a
//! handler's row is always legal.

use crate::isa::{MULT_STAGE_INDEX, REGISTER_BANKS, fault};
use crate::machine::{Ipu, R_CYCLIC, R_CYCLIC_META, R_MASK, R_META, RA};

/// Bytes of one R register: one NX8 row, and one R_CYCLIC slot in elements
/// (`ipu_emu.geometry.R_REG_SIZE`).
fn r_reg_size() -> usize {
    REGISTER_BANKS[RA.narrow].size_bytes
}

/// The row `base` (a CR at cycle start) and `offset` (an LR, forwarded) name,
/// or `None` for F-6.
fn row(ipu: &Ipu, offset: u32, base: u32) -> Option<u64> {
    ipu.table_row(ipu.snapshot_cr(base), ipu.regs.lr[offset as usize])
}

/// F-6 for a row outside XMEM or its table set.
fn row_fault(ipu: &Ipu, offset: u32, base: u32) -> Option<u8> {
    row(ipu, offset, base).is_none().then_some(fault::F6)
}

/// Copy row `row`'s metadata word into register `index` of bank `bank`.
fn load_metadata(ipu: &mut Ipu, row: u64, bank: usize, index: usize) {
    let word = ipu.row_metadata(row).to_le_bytes();
    ipu.write_vector(bank, index * word.len(), &word);
}

/// The row of a checked word's op.
fn legal_row(ipu: &Ipu, offset: u32, base: u32) -> u64 {
    // The check phase faulted F-6 on any other row; 0 is never reached.
    row(ipu, offset, base).unwrap_or_default()
}

/// LD.MULT: F-6 for a row outside XMEM.
pub fn check_ld_mult(ipu: &Ipu, _dest: u32, offset: u32, base: u32) -> Option<u8> {
    row_fault(ipu, offset, base)
}

/// LD.MULT: load one XMEM row into R0 or R1 (Ra in the active element width)
/// and its metadata into `r_meta`.
pub fn execute_ld_mult(ipu: &mut Ipu, dest: u32, offset: u32, base: u32) {
    let row = legal_row(ipu, offset, base);
    let size = ipu.row_bytes();
    let index = MULT_STAGE_INDEX[dest as usize];
    let bank = ipu.bank(*RA);
    ipu.load_row(row, size, bank, index * size);
    load_metadata(ipu, row, R_META.narrow, index);
}

/// LD.MULT.CYCLIC: F-4 for an index off an R_CYCLIC slot boundary, else F-6
/// for a row outside XMEM (the lower number first).
pub fn check_ld_mult_cyclic(ipu: &Ipu, offset: u32, base: u32, index: u32) -> Option<u8> {
    let index = ipu.regs.lr[index as usize] as usize;
    let ring = REGISTER_BANKS[R_CYCLIC.narrow].size_bytes;
    if index >= ring || !index.is_multiple_of(r_reg_size()) {
        return Some(fault::F4);
    }
    row_fault(ipu, offset, base)
}

/// LD.MULT.CYCLIC: load one row into the R_CYCLIC slot that starts at
/// element `index`, and its metadata into that slot's `r_cyclic_meta`.
pub fn execute_ld_mult_cyclic(ipu: &mut Ipu, offset: u32, base: u32, index: u32) {
    let row = legal_row(ipu, offset, base);
    let index = ipu.regs.lr[index as usize] as usize;
    let size = ipu.row_bytes();
    let bank = ipu.bank(*R_CYCLIC);
    ipu.load_row(row, size, bank, index * ipu.element_bytes);
    load_metadata(ipu, row, R_CYCLIC_META.narrow, index / r_reg_size());
}

/// LD.MASK: F-6 for a row outside XMEM.
pub fn check_ld_mask(ipu: &Ipu, offset: u32, base: u32) -> Option<u8> {
    row_fault(ipu, offset, base)
}

/// LD.MASK: load the first 128 bytes of a row into R_MASK, in both modes (the
/// mask is one bit per element).
pub fn execute_ld_mask(ipu: &mut Ipu, offset: u32, base: u32) {
    let row = legal_row(ipu, offset, base);
    ipu.load_row(row, r_reg_size(), R_MASK.narrow, 0);
}

/// NOP: nothing.
pub fn execute_load_nop(_ipu: &mut Ipu) {}
