//! MULT slot handlers: 128 products into MULT_RES, then the R_MASK lane mask
//! (`ipu_emu.slots.mult`).
//!
//! Every vector operand is read at cycle start (ADR 0002, rule 2): R0, R1,
//! R_CYCLIC, R_MASK and their row metadata as the word began, whatever its
//! LOAD slot wrote. The LR operands (`rc_idx`, `ra_idx`, `mask_shift`, an LR
//! `src`) are read forwarded, the CRs at cycle start. In NX8 mode an element
//! is decoded with the QF half `qf` and the metadata of its row, rounded to
//! FP32; in FP32 mode it is its FP32 bits. Products are computed in double
//! and rounded once to FP32 at the store, first-NaN-wins
//! ([`crate::numerics::lanes`]). MULT reports no arithmetic event.
//!
//! Each `check_*` predicate is the word's check phase: the DS half (and, in
//! NX8 mode, the QF half and a CR constant) must be valid, else the word
//! raises `CrContentError` before anything of it retires. A handler's halves
//! are therefore always valid.

use std::sync::LazyLock;

use crate::check::Found;
use crate::cr_contents::{
    ContentError, Ds, constant_value, fp32_constant_value, half_cr, half_of, qf_of,
};
use crate::isa::{LANES, LR_COUNT, LR_CR_SCALAR_BITS, METADATA_WORD_BYTES, MULT_STAGE_INDEX};
use crate::machine::{BankPair, Ipu, R_CYCLIC, R_CYCLIC_META, R_MASK, R_META, RA, RegFile};
use crate::numerics::lanes;
use crate::numerics::nx8::{Nx8Format, mult_element};

/// MULT_RES: 128 FP32 products in both modes.
static MULT_RES: LazyLock<usize> =
    LazyLock::new(|| RegFile::bank("mult_res").expect("the spec defines mult_res"));

/// Ra (R0 ++ R1): two rows of lanes.
const RA_LANES: usize = 2 * LANES;

/// Bytes of one R_MASK slot: one bit per lane (`geometry._MASK_SLOT_BYTES`).
const MASK_SLOT_BYTES: usize = LANES / 8;

/// The furthest a mask shifts, either way (`geometry.effective_mult_mask`).
const MAX_MASK_SHIFT: i64 = 3;

/// Every lane of a mask.
const ALL_LANES: u128 = u128::MAX >> (128 - LANES);

/// A vector register read at cycle start, in the active element width, with
/// the row metadata of its rows.
struct Vector<'a> {
    bytes: &'a [u8],
    meta: &'a [u8],
    /// The QF format in NX8 mode; `None` in FP32 mode.
    nx8: Option<Nx8Format>,
}

impl<'a> Vector<'a> {
    /// `pair`'s bank and its metadata bank `meta`, as the word began.
    fn of(ipu: &'a Ipu, pair: BankPair, meta: BankPair, nx8: Option<Nx8Format>) -> Self {
        Vector {
            bytes: ipu.cycle_start_bank(ipu.bank(pair)),
            meta: ipu.cycle_start_bank(meta.narrow),
            nx8,
        }
    }

    /// Elements in the register.
    fn len(&self) -> usize {
        match self.nx8 {
            Some(_) => self.bytes.len(),
            None => self.bytes.len() / 4,
        }
    }

    /// Element `e` in the compute domain (`LaneCodec.decode`): an FP32 lane
    /// widened, or an NX8 code decoded with its row's metadata and rounded to
    /// FP32 (`nx8_table`).
    fn get(&self, e: usize) -> f64 {
        match &self.nx8 {
            None => {
                let at = 4 * e;
                let bits = u32::from_le_bytes([
                    self.bytes[at],
                    self.bytes[at + 1],
                    self.bytes[at + 2],
                    self.bytes[at + 3],
                ]);
                lanes::widen(bits)
            }
            Some(format) => {
                let at = (e / LANES) * METADATA_WORD_BYTES;
                let metadata = u16::from_le_bytes([self.meta[at], self.meta[at + 1]]);
                mult_element(self.bytes[e], format, u32::from(metadata))
            }
        }
    }
}

/// The DS half `ds` and, in NX8 mode, the QF half `qf`, at cycle start.
fn halves(ipu: &Ipu, ds: u32, qf: u32) -> Result<(Ds, Option<Nx8Format>), ContentError> {
    let shape = Ds::of(half_of(ds, ipu.snapshot_cr(half_cr(ds))))?;
    if ipu.wide() {
        return Ok((shape, None));
    }
    let format = qf_of(half_of(qf, ipu.snapshot_cr(half_cr(qf))))?;
    Ok((shape, Some(format)))
}

/// CR `cr_idx` at cycle start as a MULT constant (`geometry.cr_scalar`).
fn cr_scalar(ipu: &Ipu, cr_idx: u32) -> Result<f64, ContentError> {
    let word = ipu.snapshot_cr(cr_idx);
    if ipu.wide() {
        Ok(fp32_constant_value(cr_idx as usize, word))
    } else {
        constant_value(cr_idx as usize, word)
    }
}

/// The CR an `LcrIdx` operand names, or `None` for an LR.
fn lcr_cr(src: u32) -> Option<u32> {
    (src as usize >= LR_COUNT).then(|| src - LR_COUNT as u32)
}

/// What a predicate finds: invalid content, else nothing (MULT never faults).
fn found(result: Result<(), ContentError>) -> Option<Found> {
    result.err().map(|error| Found::Content(error.0))
}

/// The halves, then (for a CR scalar) the constant, as `check_mult_*` checks them.
fn validate_halves(ipu: &Ipu, ds: u32, qf: u32, constant: Option<u32>) -> Option<Found> {
    found(halves(ipu, ds, qf).and_then(|_| match constant {
        Some(cr_idx) => cr_scalar(ipu, cr_idx).map(|_| ()),
        None => Ok(()),
    }))
}

/// MULT.RC.VV faults on nothing; its DS and QF must be valid.
pub fn check_mult_rc_vv(
    ipu: &Ipu,
    _rc_idx: u32,
    _ra: u32,
    _mask_offset: u32,
    _mask_shift: u32,
    ds: u32,
    qf: u32,
) -> Option<Found> {
    validate_halves(ipu, ds, qf, None)
}

/// MULT.RC.VE faults on nothing; its DS, QF and a CR constant must be valid.
pub fn check_mult_rc_ve(
    ipu: &Ipu,
    _rc_idx: u32,
    src: u32,
    _mask_offset: u32,
    _mask_shift: u32,
    ds: u32,
    qf: u32,
) -> Option<Found> {
    validate_halves(ipu, ds, qf, lcr_cr(src))
}

/// MULT.RC.VS faults on nothing; its DS and QF must be valid.
pub fn check_mult_rc_vs(
    ipu: &Ipu,
    _rc_idx: u32,
    _mask_offset: u32,
    _mask_shift: u32,
    ds: u32,
    qf: u32,
) -> Option<Found> {
    validate_halves(ipu, ds, qf, None)
}

/// MULT.VE faults on nothing; its DS, QF and constant must be valid.
pub fn check_mult_ve(
    ipu: &Ipu,
    _ra_idx: u32,
    cr_idx: u32,
    _mask_offset: u32,
    _mask_shift: u32,
    ds: u32,
    qf: u32,
) -> Option<Found> {
    validate_halves(ipu, ds, qf, Some(cr_idx))
}

/// MULT.EE faults on nothing; its DS, QF and constant must be valid.
pub fn check_mult_ee(
    ipu: &Ipu,
    _ra_idx: u32,
    cr_idx: u32,
    _mask_offset: u32,
    _mask_shift: u32,
    ds: u32,
    qf: u32,
) -> Option<Found> {
    validate_halves(ipu, ds, qf, Some(cr_idx))
}

/// The left-shift partition vector: 0 at the start of each group
/// (`geometry.partition_vector`); the right-shift one (`end`) is 0 at the end.
fn partition_vector(num_partitions: u32, end: bool) -> u128 {
    if num_partitions == 1 {
        return ALL_LANES;
    }
    let step = LANES as u32 / num_partitions;
    let edge = if end { step - 1 } else { 0 };
    (0..LANES as u32)
        .filter(|i| i % step != edge)
        .fold(0, |mask, i| mask | (1 << i))
}

/// The lane mask the MULT applies (`geometry.effective_mult_mask`): R_MASK
/// slot `mask_offset` (mod the slots) at cycle start, shifted by the LR value
/// `shift` (signed, clamped to ±3) one lane a step, each step ANDed with the
/// DS's partition vector.
fn lane_mask(ipu: &Ipu, shape: &Ds, mask_offset: u32, shift: u32) -> u128 {
    let bits = i64::from(shift as i32);
    debug_assert_eq!(
        LR_CR_SCALAR_BITS, 32,
        "an LR value is an i32 once sign-extended"
    );
    let shift = bits.clamp(-MAX_MASK_SHIFT, MAX_MASK_SHIFT);
    let slots = LANES / MASK_SLOT_BYTES;
    let start = (mask_offset as usize % slots) * MASK_SLOT_BYTES;
    let bytes = &ipu.cycle_start_bank(R_MASK.narrow)[start..start + MASK_SLOT_BYTES];
    let mut mask = bytes
        .iter()
        .rev()
        .fold(0u128, |mask, &byte| (mask << 8) | u128::from(byte))
        & ALL_LANES;
    let pv = partition_vector(shape.num_partitions, shift < 0);
    for _ in 0..shift.unsigned_abs() {
        mask = if shift < 0 {
            (mask >> 1) & pv
        } else {
            (mask << 1) & pv & ALL_LANES
        };
    }
    mask
}

/// Store `products` in MULT_RES, rounded once to FP32, with every lane the
/// mask leaves inactive set to the DS's pad; count the lanes retired
/// (`_mult_mask_and_shift`, `_count_mult_lanes`): the mask's lanes, capped
/// at the DS's active count, as identity lanes too when `identity`.
fn store(
    ipu: &mut Ipu,
    products: &[f64; LANES],
    shape: &Ds,
    mask_offset: u32,
    shift: u32,
    identity: bool,
) {
    let mask = lane_mask(ipu, shape, mask_offset, shift);
    let pad = shape.pad_bits();
    let mut bytes = [0u8; 4 * LANES];
    for (lane, (out, &product)) in bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(products)
        .enumerate()
    {
        let bits = if (mask >> lane) & 1 == 1 {
            lanes::narrow(product)
        } else {
            pad
        };
        *out = bits.to_le_bytes();
    }
    ipu.write_vector(*MULT_RES, 0, &bytes);
    let retired = u64::from(mask.count_ones().min(shape.active_mask().count_ones()));
    ipu.mult_lanes.0 += retired;
    if identity {
        ipu.mult_lanes.1 += retired;
    }
}

/// Whether CR `cr_idx` is the scalar 1.0 (`mult.scalar_is_one`): a MAC
/// identity. An LR scalar (an element of Ra) never is. A declared ONES vector
/// (`mult.vector_is_one`) never is either: its provenance comes from
/// `IpuState.write_constant_ones`, which the reference API does not offer.
fn is_one(ipu: &Ipu, cr_idx: Option<u32>) -> bool {
    cr_idx.is_some_and(|cr_idx| cr_scalar(ipu, cr_idx) == Ok(1.0))
}

/// The halves of a checked word. The check phase refuses any other word, so
/// `None` (the handler then does nothing) is a bug: a debug build panics.
fn checked(ipu: &Ipu, ds: u32, qf: u32) -> Option<(Ds, Option<Nx8Format>)> {
    let halves = halves(ipu, ds, qf).ok();
    debug_assert!(
        halves.is_some(),
        "the check phase let invalid MULT halves through"
    );
    halves
}

/// CR `cr_idx` as a checked word's constant. The check phase refuses an
/// invalid one, so an error is a bug: a debug build panics, a release build
/// multiplies by 0.0.
fn checked_scalar(ipu: &Ipu, cr_idx: u32) -> f64 {
    let scalar = cr_scalar(ipu, cr_idx);
    debug_assert!(
        scalar.is_ok(),
        "the check phase let an invalid MULT constant through"
    );
    scalar.unwrap_or_default()
}

/// R_CYCLIC as the word began.
fn ring(ipu: &Ipu, nx8: Option<Nx8Format>) -> Vector<'_> {
    Vector::of(ipu, *R_CYCLIC, *R_CYCLIC_META, nx8)
}

/// Ra (R0 ++ R1) as the word began.
fn ra(ipu: &Ipu, nx8: Option<Nx8Format>) -> Vector<'_> {
    Vector::of(ipu, *RA, *R_META, nx8)
}

/// The 128 R_CYCLIC elements from element `rc_idx` (the LR value), wrapping
/// at the ring's end.
fn ring_window(ring: &Vector<'_>, rc_idx: u32) -> [f64; LANES] {
    let len = ring.len();
    let start = rc_idx as usize % len;
    std::array::from_fn(|i| ring.get((start + i) % len))
}

/// `a[i] * b(i)` for every lane, first-NaN-wins (`LaneCodec.mult`).
fn mult(a: &[f64; LANES], b: impl Fn(usize) -> f64) -> [f64; LANES] {
    std::array::from_fn(|i| lanes::mul(a[i], b(i)))
}

/// NOP: nothing.
pub fn execute_mult_nop(_ipu: &mut Ipu) {}

/// MULT.RC.VV: R_CYCLIC window × R0 or R1, element-wise.
pub fn execute_mult_rc_vv(
    ipu: &mut Ipu,
    rc_idx: u32,
    ra: u32,
    mask_offset: u32,
    mask_shift: u32,
    ds: u32,
    qf: u32,
) {
    let Some((shape, nx8)) = checked(ipu, ds, qf) else {
        return;
    };
    let rc_idx = ipu.regs.lr[rc_idx as usize];
    let row = MULT_STAGE_INDEX[ra as usize] * LANES;
    let products = {
        let window = ring_window(&ring(ipu, nx8), rc_idx);
        let ra = self::ra(ipu, nx8);
        mult(&window, |i| ra.get(row + i))
    };
    let shift = ipu.regs.lr[mask_shift as usize];
    store(ipu, &products, &shape, mask_offset, shift, false);
}

/// MULT.RC.VE: R_CYCLIC window × a scalar: an element of Ra (the LR `src`'s
/// value, mod 256) or a CR constant.
pub fn execute_mult_rc_ve(
    ipu: &mut Ipu,
    rc_idx: u32,
    src: u32,
    mask_offset: u32,
    mask_shift: u32,
    ds: u32,
    qf: u32,
) {
    let Some((shape, nx8)) = checked(ipu, ds, qf) else {
        return;
    };
    let cr = lcr_cr(src);
    let scalar = match cr {
        // The LR holds an index into Ra; the Ra data is a separate read.
        None => ra(ipu, nx8).get(ipu.regs.lr[src as usize] as usize % RA_LANES),
        Some(cr_idx) => checked_scalar(ipu, cr_idx),
    };
    let rc_idx = ipu.regs.lr[rc_idx as usize];
    let products = mult(&ring_window(&ring(ipu, nx8), rc_idx), |_| scalar);
    let identity = is_one(ipu, cr);
    let shift = ipu.regs.lr[mask_shift as usize];
    store(ipu, &products, &shape, mask_offset, shift, identity);
}

/// MULT.RC.VS: the R_CYCLIC window squared, element-wise.
pub fn execute_mult_rc_vs(
    ipu: &mut Ipu,
    rc_idx: u32,
    mask_offset: u32,
    mask_shift: u32,
    ds: u32,
    qf: u32,
) {
    let Some((shape, nx8)) = checked(ipu, ds, qf) else {
        return;
    };
    let rc_idx = ipu.regs.lr[rc_idx as usize];
    let window = ring_window(&ring(ipu, nx8), rc_idx);
    let products = mult(&window, |i| window[i]);
    let shift = ipu.regs.lr[mask_shift as usize];
    store(ipu, &products, &shape, mask_offset, shift, false);
}

/// MULT.VE: the Ra window from element `ra_idx` (the LR value, mod 256) × a
/// CR constant, element-wise.
pub fn execute_mult_ve(
    ipu: &mut Ipu,
    ra_idx: u32,
    cr_idx: u32,
    mask_offset: u32,
    mask_shift: u32,
    ds: u32,
    qf: u32,
) {
    let Some((shape, nx8)) = checked(ipu, ds, qf) else {
        return;
    };
    let scalar = checked_scalar(ipu, cr_idx);
    let start = ipu.regs.lr[ra_idx as usize] as usize;
    let products = {
        let ra = ra(ipu, nx8);
        let window: [f64; LANES] = std::array::from_fn(|i| ra.get((start + i) % RA_LANES));
        mult(&window, |_| scalar)
    };
    let identity = is_one(ipu, Some(cr_idx));
    let shift = ipu.regs.lr[mask_shift as usize];
    store(ipu, &products, &shape, mask_offset, shift, identity);
}

/// MULT.EE: one Ra element (the LR `ra_idx`'s value, mod 256) × a CR
/// constant, broadcast to every lane.
pub fn execute_mult_ee(
    ipu: &mut Ipu,
    ra_idx: u32,
    cr_idx: u32,
    mask_offset: u32,
    mask_shift: u32,
    ds: u32,
    qf: u32,
) {
    let Some((shape, nx8)) = checked(ipu, ds, qf) else {
        return;
    };
    let scalar = checked_scalar(ipu, cr_idx);
    let element = ra(ipu, nx8).get(ipu.regs.lr[ra_idx as usize] as usize % RA_LANES);
    let product = lanes::mul(element, scalar);
    let identity = is_one(ipu, Some(cr_idx));
    let shift = ipu.regs.lr[mask_shift as usize];
    store(ipu, &[product; LANES], &shape, mask_offset, shift, identity);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_vectors_clear_each_groups_first_or_last_lane() {
        assert_eq!(partition_vector(1, false), ALL_LANES);
        let left = partition_vector(2, false);
        assert_eq!(left & 1, 0);
        assert_eq!(left >> 64 & 1, 0);
        assert_eq!(left.count_ones(), 126);
        let right = partition_vector(8, true);
        assert_eq!(right >> 15 & 1, 0);
        assert_eq!(right >> 127 & 1, 0);
        assert_eq!(right.count_ones(), 120);
    }

    #[test]
    fn a_shift_is_clamped_to_three_lanes_and_stays_in_its_group() {
        let mut ipu = Ipu::default();
        ipu.begin_word();
        let shape = Ds::of(crate::isa::DEFAULT_DS).expect("valid");
        // All ones, shifted left by 1000 (clamped to 3): lanes 0..3 clear.
        assert_eq!(lane_mask(&ipu, &shape, 0, 1000), ALL_LANES & !0b111);
        // Shifted right by -1: the top lane clears.
        assert_eq!(lane_mask(&ipu, &shape, 9, u32::MAX), ALL_LANES >> 1);
    }

    #[test]
    fn a_load_in_the_same_word_is_not_seen_at_cycle_start() {
        let mut ipu = Ipu::default();
        ipu.begin_word();
        ipu.write_vector(R_MASK.narrow, 0, &[0; MASK_SLOT_BYTES]);
        let shape = Ds::of(crate::isa::DEFAULT_DS).expect("valid");
        assert_eq!(lane_mask(&ipu, &shape, 0, 0), ALL_LANES);
        ipu.begin_word();
        assert_eq!(lane_mask(&ipu, &shape, 0, 0), 0);
    }
}
