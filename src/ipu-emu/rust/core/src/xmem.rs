//! External memory (`ipu_emu.xmem.XMem`): `XMEM_BYTES` bytes, allocated a
//! page at a time, and one metadata word per `LANES`-byte unit.
//!
//! The callers check every range and alignment first (the host through
//! `ipu_emu.xmem`'s own checks, the LOAD slot through its F-6 predicate), so
//! nothing here can fail; an access outside XMEM is a caller's bug and panics.

use std::collections::HashMap;

use crate::isa::{LANES, METADATA_WORD_BYTES, XMEM_BYTES};

// A metadata word is held as a `u16`.
const _: () = assert!(METADATA_WORD_BYTES == 2);

/// Bytes of one storage page (`ipu_emu.xmem.PAGE_BYTES`): a multiple of the
/// widest row, so an aligned row never crosses a page.
pub const PAGE_BYTES: usize = 1 << 16;
const PAGES: usize = (XMEM_BYTES as usize) / PAGE_BYTES;

/// The XMEM bytes one metadata word describes: one NX8 row
/// (`ipu_emu.xmem.METADATA_UNIT_BYTES`; `test_rust_load_slot` compares the
/// two).
pub const METADATA_UNIT_BYTES: usize = LANES;

/// XMEM: a missing page reads as zeros, a missing metadata word as 0.
#[derive(Clone, Debug)]
pub struct XMem {
    pages: Vec<Option<Box<[u8]>>>,
    /// Nonzero metadata words, by unit (address / `METADATA_UNIT_BYTES`).
    metadata: HashMap<u32, u16>,
}

impl Default for XMem {
    fn default() -> Self {
        XMem {
            pages: vec![None; PAGES],
            metadata: HashMap::new(),
        }
    }
}

/// Each page-sized piece of `[address, address + size)`: (page, offset in
/// it, offset in the range, length).
fn pieces(address: usize, size: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        if pos >= size {
            return None;
        }
        let at = address + pos;
        let (page, offset) = (at / PAGE_BYTES, at % PAGE_BYTES);
        let len = (PAGE_BYTES - offset).min(size - pos);
        let piece = (page, offset, pos, len);
        pos += len;
        Some(piece)
    })
}

impl XMem {
    /// Zero every byte and every metadata word.
    pub fn clear(&mut self) {
        self.pages.iter_mut().for_each(|page| *page = None);
        self.metadata.clear();
    }

    /// Copy `out.len()` bytes from `address` into `out`.
    pub fn read_into(&self, address: usize, out: &mut [u8]) {
        for (page, offset, pos, len) in pieces(address, out.len()) {
            let dest = &mut out[pos..pos + len];
            match &self.pages[page] {
                Some(buf) => dest.copy_from_slice(&buf[offset..offset + len]),
                None => dest.fill(0),
            }
        }
    }

    /// Write `data` from `address`. Zeros into an absent page store nothing.
    pub fn write(&mut self, address: usize, data: &[u8]) {
        for (page, offset, pos, len) in pieces(address, data.len()) {
            let chunk = &data[pos..pos + len];
            let slot = &mut self.pages[page];
            if slot.is_none() && chunk.iter().all(|&byte| byte == 0) {
                continue;
            }
            let buf = slot.get_or_insert_with(|| vec![0; PAGE_BYTES].into_boxed_slice());
            buf[offset..offset + len].copy_from_slice(chunk);
        }
    }

    /// The metadata word of the unit at `address` (aligned).
    pub fn metadata(&self, address: usize) -> u16 {
        let unit = (address / METADATA_UNIT_BYTES) as u32;
        self.metadata.get(&unit).copied().unwrap_or(0)
    }

    /// Set the metadata word of the unit at `address` (aligned).
    pub fn set_metadata(&mut self, address: usize, word: u16) {
        let unit = (address / METADATA_UNIT_BYTES) as u32;
        if word == 0 {
            self.metadata.remove(&unit);
        } else {
            self.metadata.insert(unit, word);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_across_pages_reads_back_and_the_rest_is_zero() {
        let mut xmem = XMem::default();
        let data: Vec<u8> = (0..=255).cycle().take(PAGE_BYTES + 10).collect();
        xmem.write(PAGE_BYTES - 5, &data);
        let mut out = vec![0xAA; data.len() + 10];
        xmem.read_into(PAGE_BYTES - 10, &mut out);
        assert_eq!(&out[..5], &[0; 5]);
        assert_eq!(&out[5..5 + data.len()], &data[..]);
        assert_eq!(&out[5 + data.len()..], &[0; 5]);
    }

    #[test]
    fn zeros_into_an_absent_page_allocate_nothing() {
        let mut xmem = XMem::default();
        xmem.write(0, &[0; 64]);
        assert!(xmem.pages.iter().all(Option::is_none));
    }

    #[test]
    fn metadata_reads_back_and_zero_forgets_it() {
        let mut xmem = XMem::default();
        xmem.set_metadata(256, 0xBEEF);
        assert_eq!(xmem.metadata(256), 0xBEEF);
        assert_eq!(xmem.metadata(128), 0);
        xmem.set_metadata(256, 0);
        assert!(xmem.metadata.is_empty());
    }
}
