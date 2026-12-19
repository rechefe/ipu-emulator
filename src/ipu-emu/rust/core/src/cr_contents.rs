//! The contents of the CRs a MULT reads, decoded as `ipu_emu.cr_contents`
//! decodes them (ADR 0007): a DS half (the vector's shape and mask pad), a QF
//! half (the NX8 format of its elements) and a MULT constant.
//!
//! The layouts come from the generated tables (`ipu_isa.cr_halves`). Content
//! no layout allows is a [`ContentError`] with `CrContentError`'s message,
//! word for word, which the check phase reports before the word runs.

use crate::isa::{
    CR_ONE, CR_ZERO, DS_PARTITIONS, Field, LANES, MASK_TYPES, MaskType, constant_field, ds_field,
    qf_field,
};
use crate::numerics::lanes;
use crate::numerics::nx8::{Nx8Format, decode_element};

/// Invalid CR content: `CrContentError`'s message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentError(pub String);

/// Field `field` of `word` (`ipu_isa.cr_halves.Field.get`).
fn get(field: Field, word: u32) -> u32 {
    (word >> field.shift) & ((1 << field.bits) - 1)
}

/// The 16-bit half a `HalfCrIdx` operand `code` selects from `cr_word`
/// (`ipu_emu.cr_contents.half_of`): `CR(code / 2)`, its high half when `code`
/// is odd.
pub fn half_of(code: u32, cr_word: u32) -> u32 {
    let shift = if code & 1 == 1 { 16 } else { 0 };
    (cr_word >> shift) & 0xFFFF
}

/// The CR a `HalfCrIdx` operand `code` reads.
pub fn half_cr(code: u32) -> u32 {
    code >> 1
}

/// A valid DS half (`ipu_isa.cr_halves.DataStructure`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ds {
    pub valid_elements: u32,
    pub num_partitions: u32,
    /// `MaskType`'s value: an index into `MASK_TYPES`.
    pub mask_type: u32,
    pub valid_partitions: u32,
}

impl Ds {
    /// The half `value` as a DS, or `CrContentError("DS half ... is invalid: ...")`
    /// (`ipu_emu.cr_contents.ds_of`).
    ///
    /// # Errors
    ///
    /// The half is no valid DS.
    pub fn of(value: u32) -> Result<Ds, ContentError> {
        let ds = Ds {
            valid_elements: get(ds_field::VALID_ELEMENTS, value),
            num_partitions: DS_PARTITIONS[get(ds_field::NUM_PARTITIONS, value) as usize],
            mask_type: get(ds_field::MASK_TYPE, value),
            valid_partitions: get(ds_field::VALID_PARTITIONS, value),
        };
        match ds.invalid_reason() {
            None => Ok(ds),
            Some(reason) => Err(ContentError(format!(
                "DS half {value:#06x} is invalid: invalid DS {}: {reason}",
                ds.repr()
            ))),
        }
    }

    /// `DataStructure.invalid_reason` (`num_partitions` is one of
    /// `DS_PARTITIONS` by construction).
    fn invalid_reason(&self) -> Option<String> {
        if !(1..=self.num_partitions).contains(&self.valid_partitions) {
            return Some("valid_partitions must be 1..num_partitions".to_string());
        }
        if self.valid_elements > self.group_size() {
            return Some(format!(
                "valid_elements must be 0..{} (the group size)",
                self.group_size()
            ));
        }
        if MASK_TYPES[self.mask_type as usize].0 == MaskType::Nan {
            return Some("mask_type NaN: NX8 has no NaN (OQ-37)".to_string());
        }
        None
    }

    /// The dataclass's `repr`.
    fn repr(&self) -> String {
        format!(
            "DataStructure(valid_elements={}, num_partitions={}, mask_type=<MaskType.{}: {}>, \
             valid_partitions={})",
            self.valid_elements,
            self.num_partitions,
            MASK_TYPES[self.mask_type as usize].1,
            self.mask_type,
            self.valid_partitions
        )
    }

    /// Elements per group.
    pub fn group_size(&self) -> u32 {
        LANES as u32 / self.num_partitions
    }

    /// The active elements as a 128-bit mask (`ds_active_mask`).
    pub fn active_mask(&self) -> u128 {
        let g = self.group_size();
        (0..LANES as u32)
            .filter(|i| i / g < self.valid_partitions && i % g < self.valid_elements)
            .fold(0, |mask, i| mask | (1 << i))
    }

    /// What MULT writes into a masked-out element, as FP32 bits
    /// (`mask_pad_value`; an emulator fact, `cr_contents._PAD`).
    pub fn pad_bits(&self) -> u32 {
        match MASK_TYPES[self.mask_type as usize].0 {
            MaskType::Zero => 0.0f32.to_bits(),
            MaskType::PosInf => f32::INFINITY.to_bits(),
            MaskType::NegInf => f32::NEG_INFINITY.to_bits(),
            MaskType::Nan => unreachable!("`Ds::of` refuses a NaN mask type"),
        }
    }
}

/// The NX8 format a QF half names, or `CrContentError("QF half ... is
/// invalid: ...")` (`ipu_emu.cr_contents.qf_of`).
///
/// # Errors
///
/// The half is no valid format.
pub fn qf_of(value: u32) -> Result<Nx8Format, ContentError> {
    let invalid = |error: String| ContentError(format!("QF half {value:#06x} is invalid: {error}"));
    let dynamic = get(qf_field::DYNAMIC, value);
    if dynamic > 1 {
        return Err(invalid(format!("QF dynamic field {dynamic} is not 0 or 1")));
    }
    Nx8Format::new(
        get(qf_field::SIGN, value),
        get(qf_field::EXP_FORMAT, value),
        get(qf_field::NUM_BITS, value),
        dynamic == 1,
    )
    .map_err(|error| invalid(error.0))
}

/// CR `cr_index`, holding `word`, as an NX8-mode MULT constant
/// (`ipu_emu.cr_contents.constant_value`): 0.0 and 1.0 for the read-only CRs,
/// else one NX8 element in the constant layout, rounded to FP32.
///
/// # Errors
///
/// The constant's type is invalid.
pub fn constant_value(cr_index: usize, word: u32) -> Result<f64, ContentError> {
    if cr_index == CR_ZERO {
        return Ok(0.0);
    }
    if cr_index == CR_ONE {
        return Ok(1.0);
    }
    let format = Nx8Format::new(
        get(constant_field::SIGN, word),
        get(constant_field::EXP_FORMAT, word),
        8,
        false,
    )
    .map_err(|error| {
        ContentError(format!(
            "CR{cr_index} holds no valid MULT constant: {}",
            error.0
        ))
    })?;
    let value = decode_element(
        get(constant_field::VALUE, word) as u8,
        &format,
        get(constant_field::SCALE, word),
        0,
    );
    Ok(f64::from(value as f32))
}

/// CR `cr_index` as an FP32-mode MULT constant (`fp32_constant_value`): 0.0
/// and 1.0 for the read-only CRs, else its FP32 bits.
pub fn fp32_constant_value(cr_index: usize, word: u32) -> f64 {
    match cr_index {
        CR_ZERO => 0.0,
        CR_ONE => 1.0,
        _ => lanes::widen(word),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_ds_is_every_element_with_a_zero_pad() {
        let ds = Ds::of(crate::isa::DEFAULT_DS).expect("the default DS is valid");
        assert_eq!(ds.active_mask(), u128::MAX);
        assert_eq!(ds.pad_bits(), 0);
    }

    #[test]
    fn an_invalid_ds_reads_as_python_reports_it() {
        // valid_partitions 0 (bits 12..16), one group of 128.
        let error = Ds::of(0x0080).expect_err("no valid partition");
        assert_eq!(
            error.0,
            "DS half 0x0080 is invalid: invalid DS DataStructure(valid_elements=128, \
             num_partitions=1, mask_type=<MaskType.ZERO: 0>, valid_partitions=0): \
             valid_partitions must be 1..num_partitions"
        );
    }

    #[test]
    fn a_partitioned_ds_activates_its_first_groups() {
        // 2 elements of each of 4 groups of 32, the first 2 groups active.
        let ds = Ds::of(0x2000 | (2 << 8) | 2).expect("valid");
        assert_eq!(ds.active_mask(), 0b11 | (0b11 << 32));
    }

    #[test]
    fn a_qf_with_a_dynamic_field_above_one_is_refused() {
        let error = qf_of(0x2000).expect_err("dynamic 2");
        assert_eq!(
            error.0,
            "QF half 0x2000 is invalid: QF dynamic field 2 is not 0 or 1"
        );
    }

    #[test]
    fn the_read_only_crs_are_zero_and_one_whatever_they_hold() {
        assert_eq!(constant_value(CR_ZERO, u32::MAX), Ok(0.0));
        assert_eq!(constant_value(CR_ONE, 0), Ok(1.0));
        assert_eq!(fp32_constant_value(CR_ONE, 0), 1.0);
        assert_eq!(fp32_constant_value(5, 2.5f32.to_bits()), 2.5);
    }
}
