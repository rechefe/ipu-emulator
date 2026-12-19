//! AAQ slot handlers: `LD.LUT` and `ACTIVATE.QUANTIZE` (`ipu_emu.slots.aaq`,
//! ADR 0007).
//!
//! `ACTIVATE.QUANTIZE` activates the forwarded R_ACC (read live: ACC runs
//! before AAQ and writes it in place) with the ARCH function
//! (`numerics::activations::apply_aaq_activation`), rounds each value to FP32
//! and stores one row at `CR[table_id] + LR[table_offset]`. In NX8 mode the
//! active elements (the DS half) are quantized to one NX8 row in the QF
//! half's format (`numerics::nx8::encode_row`), and the row's 128 bytes and
//! its metadata word are written; a saturation sets the `QUANT_SATURATION`
//! arithmetic event. In FP32 mode the row is 128 FP32 values (512 bytes).
//! Inactive elements are written 0 in both modes.
//!
//! `LD.LUT` loads the first 128 bytes of a row into one segment of the AaQ
//! LUT (`aaq_lut`, `ipu_isa.lut`), in both modes.
//!
//! The DS and QF halves and `table_id` are CRs read at cycle start;
//! `table_offset` is an LR read forwarded. The check predicates fault F-6 on
//! a row outside XMEM and refuse an invalid DS or QF (`CrContentError`).

use std::sync::LazyLock;

use crate::cr_contents::{Ds, half_cr, half_of, qf_of};
use crate::isa::{
    ACC_LANE_BYTES, LANES, LUT_METADATA_BITS, LUT_METADATA_PAYLOAD_BYTE, LUT_SEGMENT_BYTES,
    LUT_SEGMENTS, LUT_TABLE_BYTES, QUANT_SATURATION_BIT, fault,
};
use crate::machine::{Ipu, RegFile, WordError};
use crate::numerics::activations::apply_aaq_activation;
use crate::numerics::lanes;
use crate::numerics::nx8::{Nx8Format, encode_row};

fn bank(name: &str) -> usize {
    RegFile::bank(name).unwrap_or_else(|| panic!("no register bank {name}"))
}

static R_ACC: LazyLock<usize> = LazyLock::new(|| bank("r_acc"));
static AAQ_LUT: LazyLock<usize> = LazyLock::new(|| bank("aaq_lut"));

/// The row `table_id` (a CR at cycle start) and `table_offset` (an LR,
/// forwarded) name, or `None` for F-6 (`ipu_emu.geometry.table_row`).
fn row(ipu: &Ipu, table_id: u32, table_offset: u32) -> Option<u64> {
    ipu.table_row(
        ipu.snapshot_cr(table_id),
        ipu.regs.lr[table_offset as usize],
    )
}

/// The row of a checked word's op.
fn legal_row(ipu: &Ipu, table_id: u32, table_offset: u32) -> u64 {
    // The check phase faulted F-6 on any other row; 0 is never reached.
    row(ipu, table_id, table_offset).unwrap_or_default()
}

/// F-6 for a row outside XMEM or its table set.
fn row_fault(ipu: &Ipu, table_id: u32, table_offset: u32) -> Option<u8> {
    row(ipu, table_id, table_offset)
        .is_none()
        .then_some(fault::F6)
}

/// A DS half, read at cycle start.
pub(crate) fn ds_of(ipu: &Ipu, ds: u32) -> Result<Ds, WordError> {
    Ok(Ds::of(half_of(ds, ipu.snapshot_cr(half_cr(ds))))?)
}

/// A QF half, read at cycle start.
fn qf_format(ipu: &Ipu, qf: u32) -> Result<Nx8Format, WordError> {
    Ok(qf_of(half_of(qf, ipu.snapshot_cr(half_cr(qf))))?)
}

/// Which of the `LANES` elements `shape` makes active, in lane order.
pub(crate) fn active(shape: &Ds) -> Vec<bool> {
    let mask = shape.active_mask();
    (0..LANES).map(|lane| mask >> lane & 1 == 1).collect()
}

/// R_ACC's lanes, live (forwarded), widened (`LaneCodec.load_acc`).
pub(crate) fn r_acc(ipu: &Ipu) -> Vec<f64> {
    let (words, _) =
        ipu.regs.vector(*R_ACC)[..LANES * ACC_LANE_BYTES].as_chunks::<ACC_LANE_BYTES>();
    words
        .iter()
        .map(|word| lanes::widen(u32::from_le_bytes(*word)))
        .collect()
}

/// NOP: nothing.
pub fn execute_aaq_nop(_ipu: &mut Ipu) {}

/// LD.LUT: F-6 for a row outside XMEM (`lut_addr` 5-7 is F-1 at fetch).
pub fn check_ld_lut(ipu: &Ipu, _lut_addr: u32, table_id: u32, table_offset: u32) -> Option<u8> {
    row_fault(ipu, table_id, table_offset)
}

/// The AaQ LUT image after loading `payload` (a row's first
/// `LUT_SEGMENT_BYTES`) into segment `lut_addr` (`ipu_isa.lut.load_segment`).
/// Segments before the last replace their bytes of the table. The last one
/// replaces the table's tail and the whole metadata block: the bits above
/// its `LUT_METADATA_BITS` become 0.
fn load_segment(lut: &mut [u8], lut_addr: u32, payload: &[u8]) {
    let start = lut_addr as usize * LUT_SEGMENT_BYTES;
    if lut_addr + 1 < LUT_SEGMENTS {
        lut[start..start + LUT_SEGMENT_BYTES].copy_from_slice(payload);
        return;
    }
    let tail = LUT_TABLE_BYTES - start;
    lut[start..LUT_TABLE_BYTES].copy_from_slice(&payload[..tail]);
    let metadata = &payload[LUT_METADATA_PAYLOAD_BYTE..];
    let whole = LUT_METADATA_BITS / 8;
    let rest = LUT_METADATA_BITS % 8;
    for (i, byte) in lut[LUT_TABLE_BYTES..].iter_mut().enumerate() {
        *byte = match i.cmp(&whole) {
            std::cmp::Ordering::Less => metadata[i],
            std::cmp::Ordering::Equal => metadata[i] & ((1 << rest) - 1),
            std::cmp::Ordering::Greater => 0,
        };
    }
}

/// LD.LUT: one row's first 128 bytes into LUT segment `lut_addr`.
pub fn execute_ld_lut(ipu: &mut Ipu, lut_addr: u32, table_id: u32, table_offset: u32) {
    let row = legal_row(ipu, table_id, table_offset);
    let payload = ipu.read_row(row, LUT_SEGMENT_BYTES);
    let mut lut = ipu.regs.vector(*AAQ_LUT).to_vec();
    load_segment(&mut lut, lut_addr, &payload);
    // Python writes the whole register through its `mutable` export.
    ipu.write_vector(*AAQ_LUT, 0, &lut);
}

/// ACTIVATE.QUANTIZE: the DS (and in NX8 mode the QF) must be valid; F-6 for
/// a row outside XMEM.
pub fn check_activate_quantize(
    ipu: &Ipu,
    _activation_fn: u32,
    ds: u32,
    qf: u32,
    table_id: u32,
    table_offset: u32,
) -> Result<Option<u8>, WordError> {
    ds_of(ipu, ds)?;
    if !ipu.wide() {
        qf_format(ipu, qf)?;
    }
    Ok(row_fault(ipu, table_id, table_offset))
}

/// The activated R_ACC row, each value rounded to FP32, and which elements
/// are active; inactive elements are 0.0. The first lane whose activation
/// raises is the word's `EmulatorError`.
fn activated(
    ipu: &Ipu,
    activation_fn: u32,
    shape: &Ds,
) -> Result<(Vec<f64>, Vec<bool>), WordError> {
    let active = active(shape);
    let values = r_acc(ipu)
        .into_iter()
        .zip(&active)
        .map(|(x, &on)| {
            if !on {
                return Ok(0.0);
            }
            let value = apply_aaq_activation(activation_fn, x)
                .map_err(|error| WordError::Emulator(error.message()))?;
            Ok(lanes::widen(lanes::narrow(value)))
        })
        .collect::<Result<Vec<f64>, WordError>>()?;
    Ok((values, active))
}

/// ACTIVATE.QUANTIZE: activate R_ACC, quantize (NX8) and store one row. An
/// activation that raises (`exp2` of a positive input, `generic`, no
/// function), or in NX8 mode a NaN element (NX8 has no NaN), is the word's
/// `EmulatorError`, and nothing is written.
pub fn execute_activate_quantize(
    ipu: &mut Ipu,
    activation_fn: u32,
    ds: u32,
    qf: u32,
    table_id: u32,
    table_offset: u32,
) {
    if let Err(error) = quantize(ipu, activation_fn, ds, qf, table_id, table_offset) {
        ipu.error = Some(error);
    }
}

fn quantize(
    ipu: &mut Ipu,
    activation_fn: u32,
    ds: u32,
    qf: u32,
    table_id: u32,
    table_offset: u32,
) -> Result<(), WordError> {
    let (values, active) = activated(ipu, activation_fn, &ds_of(ipu, ds)?)?;
    let row = legal_row(ipu, table_id, table_offset);
    if ipu.wide() {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&value| lanes::narrow(value).to_le_bytes())
            .collect();
        ipu.store_row(row, &bytes);
        return Ok(());
    }
    let format = qf_format(ipu, qf)?;
    let encoded = encode_row(&values, &format, Some(&active))
        .map_err(|error| WordError::Emulator(format!("ACTIVATE.QUANTIZE: {}", error.0)))?;
    ipu.store_row(row, &encoded.elements);
    let metadata = u16::try_from(encoded.metadata()).expect("an NX8 metadata word fits 16 bits");
    ipu.store_row_metadata(row, metadata);
    if encoded.saturated {
        ipu.arith |= 1 << QUANT_SATURATION_BIT;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_before_the_last_replace_their_bytes() {
        let mut lut = vec![0xAA; 550];
        load_segment(&mut lut, 1, &[0x11; LUT_SEGMENT_BYTES]);
        assert!(lut[..128].iter().all(|&b| b == 0xAA));
        assert!(lut[128..256].iter().all(|&b| b == 0x11));
        assert!(lut[256..].iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn the_last_segment_replaces_the_tail_and_the_metadata_block() {
        let mut lut = vec![0xAA; 550];
        let payload: Vec<u8> = (0..LUT_SEGMENT_BYTES as u8).collect();
        load_segment(&mut lut, 4, &payload);
        assert!(lut[..512].iter().all(|&b| b == 0xAA));
        assert_eq!(&lut[512..544], &payload[..32]);
        assert_eq!(&lut[544..549], &payload[32..37]);
        // 46 bits: six of byte 549, its top two cleared.
        assert_eq!(lut[549], payload[37] & 0x3F);
    }

    #[test]
    fn active_follows_the_mask_in_lane_order() {
        let shape = Ds::of(crate::isa::DEFAULT_DS).expect("valid");
        let flags = active(&shape);
        assert_eq!(flags.len(), LANES);
        let mask = shape.active_mask();
        for (lane, on) in flags.iter().enumerate() {
            assert_eq!(*on, mask >> lane & 1 == 1);
        }
    }
}
