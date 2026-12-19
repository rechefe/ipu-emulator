//! The machine state the slot handlers act on.

use std::sync::LazyLock;

use crate::isa::{
    CR_COUNT, CR_READ_ONLY, CYCLE_START_VECTOR_READS, DEFAULT_DS, LANES, LCR_HALF_CODES, LR_COUNT,
    LcrHalf, REGISTER_BANKS, XMEM_BYTES,
};
use crate::xmem::XMem;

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

/// The XMEM rows an NX8 program may address: the first 2 MB
/// (`ipu_emu.geometry.EIGHT_BIT_ROWS`; an emulator limit, not an ISA fact:
/// `test_rust_load_slot` compares the two).
pub const EIGHT_BIT_ROWS: u64 = 16384;

/// The suffix of the bank that holds a vector register in FP32 mode
/// (`ipu_emu.geometry.WIDE_REGISTERS`; `test_rust_load_slot` compares the
/// two).
pub const WIDE_SUFFIX: &str = "_wide_debug";

/// A bank's `REGISTER_BANKS` index, and its FP32 counterpart's (the bank
/// itself when it has none).
#[derive(Clone, Copy, Debug)]
pub struct BankPair {
    pub narrow: usize,
    pub wide: usize,
}

fn bank_pair(name: &str) -> BankPair {
    let narrow = RegFile::bank(name).unwrap_or_else(|| panic!("no register bank {name}"));
    let wide = RegFile::bank(&format!("{name}{WIDE_SUFFIX}")).unwrap_or(narrow);
    BankPair { narrow, wide }
}

/// Whether each bank's cycle-start bytes are kept when a word writes it: the
/// vector registers some instruction reads at cycle start, in both widths.
static CYCLE_START_KEPT: LazyLock<Vec<bool>> = LazyLock::new(|| {
    let mut kept = vec![false; REGISTER_BANKS.len()];
    for name in CYCLE_START_VECTOR_READS {
        let pair = bank_pair(name);
        kept[pair.narrow] = true;
        kept[pair.wide] = true;
    }
    kept
});

/// The banks the LOAD slot writes (`ipu_emu.geometry.vector_registers`).
pub static RA: LazyLock<BankPair> = LazyLock::new(|| bank_pair("r"));
pub static R_CYCLIC: LazyLock<BankPair> = LazyLock::new(|| bank_pair("r_cyclic"));
pub static R_META: LazyLock<BankPair> = LazyLock::new(|| bank_pair("r_meta"));
pub static R_CYCLIC_META: LazyLock<BankPair> = LazyLock::new(|| bank_pair("r_cyclic_meta"));
pub static R_MASK: LazyLock<BankPair> = LazyLock::new(|| bank_pair(MASK_BANK));

/// An XMEM event a program caused, for the host's observers
/// (`ReferenceModel.observe_xmem_reads`, `observe_xmem_accesses`), in the
/// order Python reports them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XmemEvent {
    /// An op that addresses a row issued (`ipu_emu.xmem_access`), in word
    /// number `word` (`Model::words_begun` counting it).
    Access {
        word: u64,
        pc: u32,
        mnemonic: &'static str,
        write: bool,
        cr: u32,
        base: u32,
        lr: u32,
        offset: u32,
        storage_row: Option<u32>,
    },
    /// `size` bytes read from `address`.
    Read { address: u64, size: u64 },
    /// `size` bytes written at `address`.
    Write { address: u64, size: u64 },
}

/// An XMEM read or write an op made, with its bytes (the data a Python
/// memory observer hears: `ipu_emu.xmem.MemoryObserver`), kept for the alias
/// profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traffic {
    pub write: bool,
    pub address: u64,
    pub data: Vec<u8>,
}

/// An error a word meets that is no fault (Python raises it out of the
/// word): the word stops where it met it, nothing after it runs, and the
/// model's step or run raises it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WordError {
    /// `ipu_emu.errors.CrContentError`: a check-phase predicate found a CR
    /// half that holds no valid content (ADR 0007). Its message.
    CrContent(String),
    /// `ipu_emu.errors.EmulatorError`: an op the ISA leaves undefined. Its
    /// message.
    Emulator(String),
    /// `ipu_emu.errors.RegisterIndexError`: an operand names a register
    /// past its bank (an ACC.RESHAPE mask code past the LRs). Its message.
    RegisterIndex(String),
    /// Python's `OverflowError`, which no model error wraps: `ACTIVATE.EXACT`
    /// met `math.exp`'s range error, or a result too large to store as FP32.
    /// Its message.
    Overflow(String),
}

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

    /// Bytes `[start, end)` of vector bank `bank`; `None` outside it.
    pub fn read_bytes(&self, bank: usize, start: usize, end: usize) -> Option<&[u8]> {
        self.vectors.get(bank)?.get(start..end)
    }

    /// Bank `bank`'s bytes (empty for a scalar bank).
    pub fn vector(&self, bank: usize) -> &[u8] {
        &self.vectors[bank]
    }

    /// Bank `bank`'s bytes (empty for a scalar bank).
    pub fn vector_mut(&mut self, bank: usize) -> &mut [u8] {
        &mut self.vectors[bank]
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
#[derive(Clone, Debug)]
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
    /// XMEM: its bytes and metadata.
    pub xmem: XMem,
    /// Bytes of one element: 1 (NX8) or 4 (FP32).
    pub element_bytes: usize,
    /// The bound table set (`ReferenceModel.bind_tables`), by table ID:
    /// (first row, rows); `None` when none is bound.
    pub tables: Option<Vec<Option<(u32, u32)>>>,
    /// The vector ranges this word wrote: (bank, start, end).
    pub vector_writes: Vec<(usize, usize, usize)>,
    /// The XMEM events not yet taken; `None` while no host observes them.
    pub events: Option<Vec<XmemEvent>>,
    /// Each vector bank's bytes at cycle start, saved before this word's
    /// first write to it (`saved`): what a cycle-start read of it sees. Only
    /// the banks some instruction reads at cycle start are kept.
    cycle_start: Vec<Vec<u8>>,
    saved: Vec<bool>,
    /// The lanes the MULT slot retired this word, and those of them that
    /// were identities (`RunStats.mult_lane_ops`, `mult_identity_lane_ops`):
    /// the model moves them into its statistics.
    pub mult_lanes: (u64, u64),
    /// The arithmetic events this word raised, bit `n` for `ARITH_EVENTS[n]`.
    pub arith: u32,
    /// The error a handler of this word met; the word stops after it.
    pub error: Option<WordError>,
    /// The XMEM byte ranges this word wrote, `[start, end)`, and the units
    /// whose metadata word it wrote (by address), for its commit record.
    pub xmem_written: Vec<(u64, u64)>,
    pub metadata_written: Vec<u64>,
    /// This word's XMEM reads and writes with their bytes, in order, while
    /// the alias profile asks for them; `None` otherwise.
    pub traffic: Option<Vec<Traffic>>,
}

impl Default for Ipu {
    /// An IPU at reset, in NX8 mode, with XMEM zero and no table set bound.
    fn default() -> Self {
        Ipu {
            pc: 0,
            halt: None,
            regs: RegFile::default(),
            snapshot_lr: [0; LR_COUNT],
            snapshot_cr: [0; CR_COUNT],
            lr_written: 0,
            broke: false,
            xmem: XMem::default(),
            element_bytes: 1,
            tables: None,
            vector_writes: Vec::new(),
            events: None,
            cycle_start: vec![Vec::new(); REGISTER_BANKS.len()],
            saved: vec![false; REGISTER_BANKS.len()],
            mult_lanes: (0, 0),
            arith: 0,
            error: None,
            xmem_written: Vec::new(),
            metadata_written: Vec::new(),
            traffic: None,
        }
    }
}

impl Ipu {
    /// Start a word: take the snapshot; nothing written yet.
    pub fn begin_word(&mut self) {
        self.snapshot_lr = self.regs.lr;
        self.snapshot_cr = self.regs.cr;
        self.lr_written = 0;
        self.broke = false;
        self.vector_writes.clear();
        self.saved.fill(false);
        self.arith = 0;
        self.error = None;
        self.xmem_written.clear();
        self.metadata_written.clear();
        if let Some(traffic) = &mut self.traffic {
            traffic.clear();
        }
    }

    /// Save vector bank `bank`'s cycle-start bytes before this word's first
    /// write to it.
    fn save_cycle_start(&mut self, bank: usize) {
        if self.saved[bank] || !CYCLE_START_KEPT[bank] {
            return;
        }
        let live = self.regs.vector_mut(bank);
        let saved = &mut self.cycle_start[bank];
        saved.clear();
        saved.extend_from_slice(live);
        self.saved[bank] = true;
    }

    /// Vector bank `bank`'s bytes at cycle start (a `cycle_start` read: the
    /// MULT slot's reads of what the LOAD slot of its word writes). `bank`
    /// is one of `CYCLE_START_VECTOR_READS`, else this is its live bytes.
    pub fn cycle_start_bank(&self, bank: usize) -> &[u8] {
        debug_assert!(
            CYCLE_START_KEPT[bank],
            "bank {bank} is not read at cycle start"
        );
        if self.saved[bank] {
            &self.cycle_start[bank]
        } else {
            self.regs.vector(bank)
        }
    }

    /// Put the LRs back to their cycle-start values (the check phase's undo).
    pub fn undo_lr_writes(&mut self) {
        self.regs.lr = self.snapshot_lr;
        self.lr_written = 0;
    }

    /// CR `index` at cycle start.
    pub fn snapshot_cr(&self, index: u32) -> u32 {
        self.snapshot_cr[index as usize]
    }

    /// Whether the model runs in FP32 mode (`ipu_emu.geometry.fp32_mode`).
    pub fn wide(&self) -> bool {
        self.element_bytes != 1
    }

    /// `pair`'s bank in the active element width.
    pub fn bank(&self, pair: BankPair) -> usize {
        if self.wide() { pair.wide } else { pair.narrow }
    }

    /// Bytes of one XMEM row in the active format.
    pub fn row_bytes(&self) -> usize {
        LANES * self.element_bytes
    }

    /// Whether `row` is no XMEM row of the active mode
    /// (`ipu_emu.geometry.xmem_row_fault`).
    pub fn row_faults(&self, row: u64) -> bool {
        if !self.wide() && row >= EIGHT_BIT_ROWS {
            return true;
        }
        row * self.row_bytes() as u64 >= XMEM_BYTES
    }

    /// The bound table `table`'s (first row, rows), if it is bound.
    fn table(&self, table: u32) -> Option<(u32, u32)> {
        let tables = self.tables.as_ref()?;
        tables.get(table as usize).copied().flatten()
    }

    /// The first row of the bound table `table`, when a set is bound and
    /// names it (`XmemAccess.storage_row`).
    pub fn storage_row(&self, table: u32) -> Option<u32> {
        self.table(table).map(|(first, _)| first)
    }

    /// The row `table` and `offset` name: `table + offset` with no table set
    /// bound, else the table's first row plus `offset`; `None` when that is
    /// no legal row (fault F-6, `ipu_emu.geometry.table_row_check`).
    pub fn table_row(&self, table: u32, offset: u32) -> Option<u64> {
        let row = if self.tables.is_none() {
            u64::from(table) + u64::from(offset)
        } else {
            let (first, rows) = self.table(table)?;
            if offset >= rows {
                return None;
            }
            u64::from(first) + u64::from(offset)
        };
        (!self.row_faults(row)).then_some(row)
    }

    /// The first XMEM byte of row `row` in the active format.
    pub fn row_address(&self, row: u64) -> u64 {
        row * self.row_bytes() as u64
    }

    /// Report a program's XMEM read or write of `data` at `address` to the
    /// host's observers and the alias profile, as they hear it.
    fn observe(&mut self, write: bool, address: u64, data: &[u8]) {
        if let Some(events) = &mut self.events {
            let size = data.len() as u64;
            events.push(if write {
                XmemEvent::Write { address, size }
            } else {
                XmemEvent::Read { address, size }
            });
        }
        if let Some(traffic) = &mut self.traffic {
            traffic.push(Traffic {
                write,
                address,
                data: data.to_vec(),
            });
        }
    }

    /// Read `size` bytes of XMEM row `row` into bank `bank` from byte
    /// `start`, as a program reads (an observed read).
    pub fn load_row(&mut self, row: u64, size: usize, bank: usize, start: usize) {
        let address = self.row_address(row);
        self.save_cycle_start(bank);
        let dest = &mut self.regs.vector_mut(bank)[start..start + size];
        self.xmem.read_into(address as usize, dest);
        self.vector_writes.push((bank, start, start + size));
        if self.events.is_some() || self.traffic.is_some() {
            let data = self.regs.vector(bank)[start..start + size].to_vec();
            self.observe(false, address, &data);
        }
    }

    /// The first `size` bytes of XMEM row `row`, as a program reads them
    /// (an observed read).
    pub fn read_row(&mut self, row: u64, size: usize) -> Vec<u8> {
        let address = self.row_address(row);
        let mut data = vec![0; size];
        self.xmem.read_into(address as usize, &mut data);
        self.observe(false, address, &data);
        data
    }

    /// Write `data` from the start of XMEM row `row`, as a program writes (an
    /// observed write, in the word's commit record).
    pub fn store_row(&mut self, row: u64, data: &[u8]) {
        let address = self.row_address(row);
        self.xmem.write(address as usize, data);
        self.xmem_written
            .push((address, address + data.len() as u64));
        self.observe(true, address, data);
    }

    /// Set the metadata word of XMEM row `row` (an NX8 row: one metadata
    /// unit), in the word's commit record. Python reports no write of it to
    /// the host's write observers.
    pub fn store_row_metadata(&mut self, row: u64, word: u16) {
        let address = self.row_address(row);
        self.xmem.set_metadata(address as usize, word);
        self.metadata_written.push(address);
    }

    /// The metadata word a load copies beside row `row`: the side store's in
    /// NX8 mode, 0 in FP32 mode. Python reports no read of it to the host.
    pub fn row_metadata(&self, row: u64) -> u16 {
        if self.wide() {
            0
        } else {
            self.xmem.metadata(row as usize * self.row_bytes())
        }
    }

    /// Write `data` at byte `start` of vector bank `bank` (a slot's write).
    pub fn write_vector(&mut self, bank: usize, start: usize, data: &[u8]) {
        self.save_cycle_start(bank);
        self.regs.vector_mut(bank)[start..start + data.len()].copy_from_slice(data);
        self.vector_writes.push((bank, start, start + data.len()));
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
