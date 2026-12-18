//! The machine state the slot handlers act on.

use crate::isa::{
    CR_COUNT, CR_READ_ONLY, DEFAULT_DS, LCR_HALF_CODES, LR_COUNT, LcrHalf, REGISTER_BANKS,
};

/// The CR half the default DS is kept in at reset: `CR15.L`
/// (`ipu_emu.ipu_config.DEFAULT_DS_CR`, `DEFAULT_DS_HIGH`; an emulator
/// convention, not an ISA fact). Written by hand: Python's value is pinned
/// by `test_reference_api_contract` (`DEFAULT_DS_CR`), Rust's against it by
/// `test_rust_scalar_slots` (every register compared after load and reset).
pub const DEFAULT_DS_CR: usize = 15;
pub const DEFAULT_DS_HIGH: bool = false;

/// The register bank every R_MASK byte starts at: all ones, every lane
/// active (`ipu_emu.regfile.RegFile`). Written by hand, with the `0xFF`
/// fill below: `test_rust_scalar_slots` compares every R_MASK register with
/// Python's after load and reset.
const MASK_BANK: &str = "r_mask";

/// Why the program stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halt {
    /// A HALT word retired at `pc`.
    Halted { pc: u32 },
    /// The word at `pc` faulted with `fault` (F-n is `n`).
    Faulted { pc: u32, fault: u8 },
}

/// The register file (`ipu_emu.regfile.RegFile`): LRs and CRs as words,
/// every vector bank as bytes.
#[derive(Clone, Debug)]
pub struct RegFile {
    pub lr: [u32; LR_COUNT],
    pub cr: [u32; CR_COUNT],
    /// Each bank's bytes, by `REGISTER_BANKS` index; empty for LR and CR.
    vectors: Vec<Vec<u8>>,
}

impl Default for RegFile {
    /// The reset values: zeros, the read-only CRs' values, R_MASK all ones
    /// and the default DS in `CR15.L`.
    fn default() -> Self {
        let vectors = REGISTER_BANKS
            .iter()
            .map(|bank| {
                let fill = if bank.name == MASK_BANK { 0xFF } else { 0 };
                let len = if bank.vector {
                    bank.count * bank.size_bytes
                } else {
                    0
                };
                vec![fill; len]
            })
            .collect();
        let mut regs = RegFile {
            lr: [0; LR_COUNT],
            cr: [0; CR_COUNT],
            vectors,
        };
        for &(index, value) in &CR_READ_ONLY {
            regs.cr[index] = value;
        }
        let shift = if DEFAULT_DS_HIGH { 16 } else { 0 };
        let word = regs.cr[DEFAULT_DS_CR] & !(0xFFFF << shift);
        regs.cr[DEFAULT_DS_CR] = word | (DEFAULT_DS << shift);
        regs
    }
}

/// A register's value: a scalar's word or a vector's bytes.
#[derive(Debug, PartialEq, Eq)]
pub enum RegValue<'a> {
    Scalar(u32),
    Vector(&'a [u8]),
}

impl RegFile {
    /// The `REGISTER_BANKS` index of bank `name`.
    pub fn bank(name: &str) -> Option<usize> {
        REGISTER_BANKS.iter().position(|bank| bank.name == name)
    }

    fn scalars_mut(&mut self, name: &str) -> Option<&mut [u32]> {
        match name {
            "lr" => Some(&mut self.lr),
            "cr" => Some(&mut self.cr),
            _ => None,
        }
    }

    /// Register `index` of bank `bank`; `None` outside the bank.
    pub fn read(&self, bank: usize, index: usize) -> Option<RegValue<'_>> {
        let spec = REGISTER_BANKS.get(bank)?;
        if index >= spec.count {
            return None;
        }
        Some(match spec.name {
            "lr" => RegValue::Scalar(self.lr[index]),
            "cr" => RegValue::Scalar(self.cr[index]),
            _ => {
                let start = index * spec.size_bytes;
                RegValue::Vector(&self.vectors[bank][start..start + spec.size_bytes])
            }
        })
    }

    /// Write `data` at byte `offset` of bank `bank` (a scalar bank's
    /// registers are little-endian words). Whether it fit.
    pub fn write_bytes(&mut self, bank: usize, offset: usize, data: &[u8]) -> bool {
        let Some(spec) = REGISTER_BANKS.get(bank) else {
            return false;
        };
        let Some(end) = offset.checked_add(data.len()) else {
            return false;
        };
        if end > spec.count * spec.size_bytes {
            return false;
        }
        if spec.vector {
            self.vectors[bank][offset..end].copy_from_slice(data);
            return true;
        }
        let Some(words) = self.scalars_mut(spec.name) else {
            return false;
        };
        for (at, byte) in (offset..end).zip(data) {
            let shift = 8 * (at % 4);
            let word = &mut words[at / 4];
            *word = (*word & !(0xFF << shift)) | (u32::from(*byte) << shift);
        }
        true
    }
}

/// One IPU: what its handlers read and write.
#[derive(Clone, Debug, Default)]
pub struct Ipu {
    /// The program counter.
    pub pc: u32,
    /// Set when a HALT word retires or a word faults; `None` while the program runs.
    pub halt: Option<Halt>,
    /// The live register file.
    pub regs: RegFile,
    /// The cycle-start LRs and CRs (the snapshot cycle-start reads come from).
    snapshot_lr: [u32; LR_COUNT],
    snapshot_cr: [u32; CR_COUNT],
    /// The LRs this word wrote (bit `n`: LR `n`), for its commit record.
    pub lr_written: u32,
    /// Set by a BREAK slot that fires.
    pub broke: bool,
}

impl Ipu {
    /// Start a word: take the snapshot; nothing written yet.
    pub fn begin_word(&mut self) {
        self.snapshot_lr = self.regs.lr;
        self.snapshot_cr = self.regs.cr;
        self.lr_written = 0;
        self.broke = false;
    }

    /// LR `index` at cycle start.
    pub fn snapshot_lr(&self, index: u32) -> u32 {
        self.snapshot_lr[index as usize]
    }

    /// An `LcrHalfIdx` operand's value at cycle start: an LR or CR word, or a
    /// CR half sign-extended to 32 bits (`ipu_emu.resolver.resolve_lcr_half`).
    pub fn lcr_half(&self, code: u32) -> u32 {
        match LCR_HALF_CODES[code as usize] {
            LcrHalf::Lr(index) => self.snapshot_lr[index],
            LcrHalf::Cr(index) => self.snapshot_cr[index],
            LcrHalf::CrHalf { index, high } => {
                let word = self.snapshot_cr[index];
                let half = if high { word >> 16 } else { word } as u16;
                half as i16 as i32 as u32
            }
        }
    }

    /// Write LR `index` (`RegFile.set_lr`).
    pub fn set_lr(&mut self, index: usize, value: u32) {
        self.regs.lr[index] = value;
        self.lr_written |= 1 << index;
    }
}
