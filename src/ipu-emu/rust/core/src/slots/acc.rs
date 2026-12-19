//! ACC slot handlers: accumulate (ACC.*), reduce (AGG.*), ACC.STRIDE and
//! ACC.RESHAPE (`ipu_emu.slots.acc`).
//!
//! An accumulator lane is FP32 in both modes: it is widened to a double,
//! computed with `numerics::lanes` (first-NaN-wins) and rounded once at the
//! store, which records the arithmetic events (accumulator overflow, NaN
//! result) and never halts. MULT_RES is read live: MULT runs before ACC and
//! writes it in place, so that is its forwarded value. R_ACC is read through
//! the cycle-start snapshot (`Ipu::cycle_start_bank`), as the spec declares.
//! LR operands are read live, after the LR slot's writes (forwarded); the DS
//! of AGG.* is read at cycle start.

use std::sync::LazyLock;

use crate::cr_contents::{Ds, half_cr, half_of};
use crate::isa::{
    ACC_ELEMENTS_IN_ROW, ACC_HORIZONTAL_STRIDE, ACC_OVERFLOW_BIT, ACC_VERTICAL_STRIDE, LANES,
    LRD_PAIRS, NAN_RESULT_BIT, RESHAPE_ELEMENT_COUNT, RESHAPE_MASK_LR_OFFSET, fault,
};
use crate::machine::{Ipu, RegFile, WordError};
use crate::numerics::lanes;

/// Bytes of one accumulator lane (FP32) in both modes.
const LANE_BYTES: usize = 4;

fn bank(name: &str) -> usize {
    RegFile::bank(name).unwrap_or_else(|| panic!("no register bank {name}"))
}

static R_ACC: LazyLock<usize> = LazyLock::new(|| bank("r_acc"));
static MULT_RES: LazyLock<usize> = LazyLock::new(|| bank("mult_res"));

/// The raw words of lanes `[first, first + count)` of a bank's `bytes`.
fn lane_words(bytes: &[u8], first: usize, count: usize) -> Vec<u32> {
    // Every caller's lanes lie within `LANES`: a whole bank, an AGG lane
    // taken modulo `LANES`, or a stride checked against R_ACC's end.
    let bytes = bytes
        .get(first * LANE_BYTES..(first + count) * LANE_BYTES)
        .expect("an accumulator lane range within the bank");
    let (lanes, _) = bytes.as_chunks::<LANE_BYTES>();
    lanes.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

/// The raw words of lanes `[first, first + count)` of `bank`, live.
fn words(ipu: &Ipu, bank: usize, first: usize, count: usize) -> Vec<u32> {
    lane_words(ipu.regs.vector(bank), first, count)
}

/// Lanes `[first, first + count)` of `bank`, live, widened
/// (`LaneCodec.load_acc`).
fn load(ipu: &Ipu, bank: usize, first: usize, count: usize) -> Vec<f64> {
    words(ipu, bank, first, count)
        .into_iter()
        .map(lanes::widen)
        .collect()
}

/// Lanes `[first, first + count)` of R_ACC at cycle start, widened.
fn load_acc(ipu: &Ipu, first: usize, count: usize) -> Vec<f64> {
    lane_words(ipu.cycle_start_bank(*R_ACC), first, count)
        .into_iter()
        .map(lanes::widen)
        .collect()
}

/// Store `values` into R_ACC from lane `first`, each rounded once to FP32,
/// and record their events (`LaneCodec.store_acc_events`). The word's write
/// covers `[first, end)` lanes, as Python's `mutable` export does.
fn store(ipu: &mut Ipu, first: usize, values: &[f64], end: usize) {
    let mut bytes = Vec::with_capacity(values.len() * LANE_BYTES);
    for &value in values {
        let bits = lanes::narrow(value);
        let narrowed = f32::from_bits(bits);
        if narrowed.is_infinite() && value.is_finite() {
            ipu.arith |= 1 << ACC_OVERFLOW_BIT;
        }
        if narrowed.is_nan() {
            ipu.arith |= 1 << NAN_RESULT_BIT;
        }
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    ipu.write_vector(*R_ACC, first * LANE_BYTES, &bytes);
    // `write_vector` recorded `[first, first + values.len())`; the export
    // covers `[first, end)`, so record that too only when it is wider.
    if end != first + values.len() {
        ipu.vector_writes
            .push((*R_ACC, first * LANE_BYTES, end * LANE_BYTES));
    }
}

/// R_ACC = op(R_ACC, MULT_RES), lane by lane, over every lane.
fn accumulate(ipu: &mut Ipu, op: fn(f64, f64) -> f64) {
    let acc = load_acc(ipu, 0, LANES);
    let res = load(ipu, *MULT_RES, 0, LANES);
    let out: Vec<f64> = acc.iter().zip(&res).map(|(&a, &b)| op(a, b)).collect();
    store(ipu, 0, &out, LANES);
}

/// R_ACC = op(0.0, MULT_RES): `0 - x`, not `-x`, so `+0.0` stays `+0.0`.
fn from_mult_res(ipu: &mut Ipu, op: fn(f64, f64) -> f64) {
    let res = load(ipu, *MULT_RES, 0, LANES);
    let out: Vec<f64> = res.iter().map(|&b| op(0.0, b)).collect();
    store(ipu, 0, &out, LANES);
}

/// MULT_RES itself, through the load and store (a NaN comes back quiet).
fn keep(_acc: f64, res: f64) -> f64 {
    res
}

/// ACC.ADD: R_ACC += MULT_RES.
pub fn execute_acc_add(ipu: &mut Ipu) {
    accumulate(ipu, lanes::add);
}

/// ACC.ADD.FIRST: R_ACC = MULT_RES.
pub fn execute_acc_add_first(ipu: &mut Ipu) {
    from_mult_res(ipu, keep);
}

/// ACC.MAX: R_ACC = max(R_ACC, MULT_RES).
pub fn execute_acc_max(ipu: &mut Ipu) {
    accumulate(ipu, lanes::max);
}

/// ACC.MAX.FIRST: R_ACC = MULT_RES.
pub fn execute_acc_max_first(ipu: &mut Ipu) {
    from_mult_res(ipu, keep);
}

/// ACC.SUB: R_ACC -= MULT_RES.
pub fn execute_acc_sub(ipu: &mut Ipu) {
    accumulate(ipu, lanes::sub);
}

/// ACC.SUB.FIRST: R_ACC = 0 - MULT_RES.
pub fn execute_acc_sub_first(ipu: &mut Ipu) {
    from_mult_res(ipu, lanes::sub);
}

/// NOP: nothing.
pub fn execute_acc_nop(_ipu: &mut Ipu) {}

/// The MULT_RES lane ACC.STRIDE writes to each R_ACC lane, in order
/// (`ipu_emu.slots.acc._stride_indices`).
fn stride_indices(elements_in_row: u32, horizontal: u32, vertical: u32) -> Vec<usize> {
    // The codes are checked (F-1) before any handler runs.
    let per_row = (ACC_ELEMENTS_IN_ROW.get(elements_in_row as usize).copied())
        .unwrap_or(LANES)
        .max(1);
    let (h_enabled, h_inverted) =
        (ACC_HORIZONTAL_STRIDE.get(horizontal as usize).copied()).unwrap_or_default();
    let (v_enabled, v_inverted) =
        (ACC_VERTICAL_STRIDE.get(vertical as usize).copied()).unwrap_or_default();
    let (after_h, row_len): (Vec<usize>, usize) = if h_enabled {
        let half = per_row / 2;
        let indices = (0..LANES / per_row)
            .flat_map(|row| (0..half).map(move |j| row * per_row + usize::from(h_inverted) + 2 * j))
            .collect();
        (indices, half)
    } else {
        ((0..LANES).collect(), per_row)
    };
    if !v_enabled || row_len == 0 {
        return after_h;
    }
    after_h
        .chunks(row_len)
        .skip(usize::from(v_inverted))
        .step_by(2)
        .flatten()
        .copied()
        .collect()
}

/// ACC.STRIDE: decimate MULT_RES by the strides and write it into R_ACC from
/// lane `(LR[offset] % 4) * 32`. A result that runs past R_ACC's last lane
/// is an `EmulatorError` before any lane is written (the ISA leaves it
/// undefined).
pub fn execute_acc_stride(
    ipu: &mut Ipu,
    elements_in_row: u32,
    horizontal_stride: u32,
    vertical_stride: u32,
    offset: u32,
) {
    let indices = stride_indices(elements_in_row, horizontal_stride, vertical_stride);
    let base = (ipu.regs.lr[offset as usize] % 4) as usize * 32;
    if indices.len() > LANES - base {
        ipu.error = Some(WordError::Emulator(format!(
            "ACC.STRIDE writes {} elements from lane {base}, past the end of R_ACC ({LANES} lanes)",
            indices.len()
        )));
        return;
    }
    let res = load(ipu, *MULT_RES, 0, LANES);
    let values: Vec<f64> = indices.iter().map(|&i| res[i]).collect();
    store(ipu, base, &values, LANES);
}

/// ACC.RESHAPE's source and destination index bytes (LRD pairs, forwarded)
/// and its mask (an immediate, or an LR, forwarded). A mask code that names
/// no LR is Python's `RegisterIndexError` from its LR read.
fn reshape_operands(
    ipu: &Ipu,
    source: u32,
    dest: u32,
    reshape_mask: u32,
) -> Result<([u8; 8], [u8; 8], u32), WordError> {
    let lrd = |n: u32| {
        let (low, high) = LRD_PAIRS[n as usize];
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&ipu.regs.lr[low].to_le_bytes());
        bytes[4..].copy_from_slice(&ipu.regs.lr[high].to_le_bytes());
        bytes
    };
    let mask = if reshape_mask >= RESHAPE_MASK_LR_OFFSET {
        let index = reshape_mask - RESHAPE_MASK_LR_OFFSET;
        *ipu.regs.lr.get(index as usize).ok_or_else(|| {
            WordError::RegisterIndex(format!(
                "lr[{index}] out of range (count={})",
                ipu.regs.lr.len()
            ))
        })?
    } else {
        reshape_mask
    };
    Ok((lrd(source), lrd(dest), mask))
}

/// ACC.RESHAPE: F-5 for a mask above `RESHAPE_ELEMENT_COUNT`, or a
/// participating source or destination index of `LANES` or more.
pub fn check_acc_reshape(
    ipu: &Ipu,
    source: u32,
    dest: u32,
    reshape_mask: u32,
) -> Result<Option<u8>, WordError> {
    let (src, dst, mask) = reshape_operands(ipu, source, dest, reshape_mask)?;
    let Some(first) = usize::try_from(mask)
        .ok()
        .filter(|&m| m <= RESHAPE_ELEMENT_COUNT)
    else {
        return Ok(Some(fault::F5));
    };
    let outside = (first..RESHAPE_ELEMENT_COUNT)
        .any(|i| usize::from(src[i]) >= LANES || usize::from(dst[i]) >= LANES);
    Ok(outside.then_some(fault::F5))
}

/// ACC.RESHAPE: copy MULT_RES[source[i]] to R_ACC[dest[i]] for the elements
/// `mask..RESHAPE_ELEMENT_COUNT`, as raw words, in order.
pub fn execute_acc_reshape(ipu: &mut Ipu, source: u32, dest: u32, reshape_mask: u32) {
    // The check phase raised, or faulted F-5, on any other mask or index.
    let Ok((src, dst, mask)) = reshape_operands(ipu, source, dest, reshape_mask) else {
        return;
    };
    let first = usize::try_from(mask).unwrap_or(RESHAPE_ELEMENT_COUNT);
    let res = words(ipu, *MULT_RES, 0, LANES);
    let writes: Vec<(usize, u32)> = (first..RESHAPE_ELEMENT_COUNT)
        .filter_map(|i| Some((usize::from(dst[i]), *res.get(usize::from(src[i]))?)))
        .collect();
    for (lane, value) in writes {
        ipu.write_vector(*R_ACC, lane * LANE_BYTES, &value.to_le_bytes());
    }
}

/// AGG.*'s DS half, read at cycle start.
fn agg_ds(ipu: &Ipu, ds: u32) -> Result<Ds, WordError> {
    Ok(Ds::of(half_of(ds, ipu.snapshot_cr(half_cr(ds))))?)
}

/// AGG.*: its DS half must hold a valid DS (`CrContentError`).
fn agg_ds_valid(ipu: &Ipu, ds: u32) -> Result<Option<u8>, WordError> {
    agg_ds(ipu, ds)?;
    Ok(None)
}

/// AGG.SUM.FIRST faults on nothing; its DS must be valid.
pub fn check_agg_sum_first(ipu: &Ipu, _dest_slot: u32, ds: u32) -> Result<Option<u8>, WordError> {
    agg_ds_valid(ipu, ds)
}

/// AGG.SUM faults on nothing; its DS must be valid.
pub fn check_agg_sum(ipu: &Ipu, _dest_slot: u32, ds: u32) -> Result<Option<u8>, WordError> {
    agg_ds_valid(ipu, ds)
}

/// AGG.MAX.FIRST faults on nothing; its DS must be valid.
pub fn check_agg_max_first(ipu: &Ipu, _dest_slot: u32, ds: u32) -> Result<Option<u8>, WordError> {
    agg_ds_valid(ipu, ds)
}

/// AGG.MAX faults on nothing; its DS must be valid.
pub fn check_agg_max(ipu: &Ipu, _dest_slot: u32, ds: u32) -> Result<Option<u8>, WordError> {
    agg_ds_valid(ipu, ds)
}

/// The first `valid_elements` MULT_RES lanes (at most `LANES`) and the R_ACC
/// lane written, `LR[dest_slot] % LANES`.
fn agg_inputs(ipu: &Ipu, dest_slot: u32, ds: u32) -> (Vec<f64>, usize) {
    let ds = agg_ds(ipu, ds);
    debug_assert!(ds.is_ok(), "the check phase let an invalid AGG DS through");
    let valid = ds.map_or(0, |ds| ds.valid_elements);
    let active = (valid as usize).min(LANES);
    let dest = ipu.regs.lr[dest_slot as usize] as usize % LANES;
    (load(ipu, *MULT_RES, 0, active), dest)
}

/// R_ACC[dest] at cycle start, widened.
fn acc_lane(ipu: &Ipu, dest: usize) -> f64 {
    load_acc(ipu, dest, 1)[0]
}

/// Summed in lane order, one lane at a time from `+0.0`, as Python's float
/// fold: a pairwise sum would round differently.
fn fold_sum(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0, |total, &value| lanes::add(total, value))
}

/// Python's max fold: a lane replaces the best only when strictly greater,
/// so a NaN seed stays and the first of equal values wins.
fn fold_max(values: &[f64], seed: f64) -> f64 {
    values
        .iter()
        .fold(seed, |best, &value| lanes::max(best, value))
}

/// AGG.SUM.FIRST: R_ACC[dest] = the sum of the active MULT_RES lanes.
pub fn execute_agg_sum_first(ipu: &mut Ipu, dest_slot: u32, ds: u32) {
    let (values, dest) = agg_inputs(ipu, dest_slot, ds);
    store(ipu, dest, &[fold_sum(&values)], dest + 1);
}

/// AGG.SUM: R_ACC[dest] += the sum of the active MULT_RES lanes.
pub fn execute_agg_sum(ipu: &mut Ipu, dest_slot: u32, ds: u32) {
    let (values, dest) = agg_inputs(ipu, dest_slot, ds);
    let total = lanes::add(fold_sum(&values), acc_lane(ipu, dest));
    store(ipu, dest, &[total], dest + 1);
}

/// AGG.MAX.FIRST: R_ACC[dest] = the max of the active MULT_RES lanes, from
/// `-inf` (written as is when none is active).
pub fn execute_agg_max_first(ipu: &mut Ipu, dest_slot: u32, ds: u32) {
    let (values, dest) = agg_inputs(ipu, dest_slot, ds);
    store(ipu, dest, &[fold_max(&values, f64::NEG_INFINITY)], dest + 1);
}

/// AGG.MAX: R_ACC[dest] = the max of R_ACC[dest] and the active MULT_RES lanes.
pub fn execute_agg_max(ipu: &mut Ipu, dest_slot: u32, ds: u32) {
    let (values, dest) = agg_inputs(ipu, dest_slot, ds);
    let seed = acc_lane(ipu, dest);
    store(ipu, dest, &[fold_max(&values, seed)], dest + 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_without_strides_is_every_lane_in_order() {
        assert_eq!(stride_indices(0, 0, 0), (0..LANES).collect::<Vec<_>>());
    }

    #[test]
    fn stride_takes_every_other_column_then_every_other_row() {
        // 16 per row: even columns are 8 per row, 8 rows; odd rows of those.
        let indices = stride_indices(0, 1, 2);
        assert_eq!(indices.len(), 32);
        assert_eq!(&indices[..3], &[16, 18, 20]);
        assert_eq!(indices[8], 48);
    }

    #[test]
    fn a_sum_folds_left_to_right_and_keeps_the_first_nan() {
        let first = f64::from_bits(0x7FF8_0000_0000_0001);
        let second = f64::from_bits(0x7FF8_0000_0000_0002);
        assert_eq!(fold_sum(&[first, second]).to_bits(), first.to_bits());
        assert_eq!(fold_sum(&[1e16, 1.0, -1e16]), 0.0);
    }

    #[test]
    fn a_max_keeps_a_nan_seed_and_the_first_of_equal_zeros() {
        assert!(fold_max(&[1.0], f64::NAN).is_nan());
        assert!(fold_max(&[-0.0], 0.0).is_sign_positive());
        assert_eq!(fold_max(&[], f64::NEG_INFINITY), f64::NEG_INFINITY);
    }

    #[test]
    fn an_overflowing_store_is_an_infinity_and_its_flag() {
        let mut ipu = Ipu::default();
        store(&mut ipu, 3, &[f64::MAX, f64::NAN], 5);
        assert_eq!(ipu.arith, (1 << ACC_OVERFLOW_BIT) | (1 << NAN_RESULT_BIT));
        assert_eq!(words(&ipu, *R_ACC, 3, 1), [f32::INFINITY.to_bits()]);
    }

    #[test]
    fn a_stride_past_r_acc_is_an_error_and_writes_nothing() {
        let mut ipu = Ipu::default();
        ipu.regs.lr[2] = 1;
        execute_acc_stride(&mut ipu, 0, 0, 0, 2);
        assert!(matches!(ipu.error, Some(WordError::Emulator(_))));
        assert!(ipu.vector_writes.is_empty());
    }
}
