//! NX8, the hardware's 8-bit element family with a per-row scale, as
//! `ipu_isa.nx8` codes it (ADR 0007): [`encode_row`] is the AaQ quantizer
//! (`ARCH-stage-aaq-str.md` §4.3.2, with the dynamic rule of §4.3.2.3) and
//! [`decode_element`] the MULT expansion (`ARCH-stage-mult.md` §3.2.1).
//!
//! Python computes the dynamic rule's errors with `fractions.Fraction`. Every
//! quantity in it is a dyadic rational (an integer over a power of two), so
//! here it is an integer over one common power of two, and the arithmetic is
//! exact: the same integers, so the same rounding.

use std::fmt;

/// The `e8m0` bias of the scale.
pub const SCALE_BIAS: i32 = 127;
/// Elements per row.
pub const ROW_ELEMENTS: usize = 128;
const FP32_MANTISSA_BITS: i32 = 23;

/// `IsaValueError`: its message, word for word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nx8Error(pub String);

impl fmt::Display for Nx8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// One NX8 format: the fields of a QF half-CR (`Nx8Format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Nx8Format {
    sign: u32,
    exp_format: u32,
    num_bits: u32,
    dynamic: bool,
}

fn py_bool(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

impl Nx8Format {
    /// A valid format, or `IsaValueError("invalid NX8 format ...: <reason>")`.
    ///
    /// # Errors
    ///
    /// The format is invalid (`Nx8Format.invalid_reason`).
    pub fn new(sign: u32, exp_format: u32, num_bits: u32, dynamic: bool) -> Result<Self, Nx8Error> {
        let format = Nx8Format {
            sign,
            exp_format,
            num_bits,
            dynamic,
        };
        match format.invalid_reason() {
            None => Ok(format),
            Some(reason) => Err(Nx8Error(format!("invalid NX8 format {format}: {reason}"))),
        }
    }

    fn invalid_reason(&self) -> Option<&'static str> {
        if self.sign > 1 {
            return Some("sign must be 0 or 1");
        }
        if !(1..=8).contains(&self.num_bits) {
            return Some("num_bits must be 1-8");
        }
        if self.dynamic {
            if self.sign != 1 || self.num_bits != 8 {
                return Some("a dynamic format is signed and 8 bits wide");
            }
            return None;
        }
        if !(1..=7).contains(&self.exp_format) {
            return Some("exp_format (fe) must be 1-7");
        }
        if self.exp_format + self.sign > self.num_bits {
            return Some("fe + sign exceeds num_bits");
        }
        None
    }

    /// Whether elements carry a sign bit.
    pub fn signed(&self) -> bool {
        self.sign == 1
    }

    /// Whether the row chooses `fe` (`dynamic_exponent`).
    pub fn dynamic(&self) -> bool {
        self.dynamic
    }

    /// `fe` for a row: the static width, or 1/2 from `dynamic_exponent`.
    pub fn exp_bits(&self, dynamic_exponent: u32) -> u32 {
        if self.dynamic {
            if dynamic_exponent != 0 { 2 } else { 1 }
        } else {
            self.exp_format
        }
    }

    /// `fm = num_bits - fe - sign`.
    pub fn man_bits(&self, dynamic_exponent: u32) -> u32 {
        self.num_bits - self.exp_bits(dynamic_exponent) - self.sign
    }
}

impl fmt::Display for Nx8Format {
    /// The dataclass's `repr`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Nx8Format(sign={}, exp_format={}, num_bits={}, dynamic={})",
            self.sign,
            self.exp_format,
            self.num_bits,
            py_bool(self.dynamic)
        )
    }
}

/// `(scale, dynamic_exponent)` of a metadata word; other bits are ignored.
pub fn split_metadata(word: u32) -> (u32, u32) {
    (word & 0xFF, (word >> 8) & 1)
}

/// The 16-bit metadata word of a row: `scale[7:0]`, `dynamic_exponent[8]`.
pub fn metadata_word(scale: u32, dynamic_exponent: u32) -> u32 {
    debug_assert!(scale <= 0xFF && dynamic_exponent <= 1);
    scale | (dynamic_exponent << 8)
}

/// One quantized row (`EncodedRow`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedRow {
    pub elements: [u8; ROW_ELEMENTS],
    pub scale: u32,
    pub dynamic_exponent: u32,
    /// Some element saturated: the `QUANT_SATURATION` event.
    pub saturated: bool,
}

impl EncodedRow {
    /// The row's metadata word.
    pub fn metadata(&self) -> u32 {
        metadata_word(self.scale, self.dynamic_exponent)
    }
}

/// An element's FP32 fields (`_Fp32`), "treated as normalized": a zero or a
/// subnormal gets the implicit leading 1.
#[derive(Clone, Copy, Debug)]
struct Fp32 {
    sign: u32,
    exp: i32,
    sig: u64,
    inf: bool,
    zero: bool,
}

fn fp32_fields(value: f64) -> Result<Fp32, Nx8Error> {
    if value.is_nan() {
        return Err(Nx8Error("NX8 has no NaN encoding (OQ-37)".to_string()));
    }
    // struct.pack(">f", value): beyond FP32's range is an OverflowError,
    // which Python takes as an infinity of the value's sign.
    let narrowed = value as f32;
    if narrowed.is_infinite() {
        return Ok(Fp32 {
            sign: u32::from(value < 0.0),
            exp: 0xFF,
            sig: 0,
            inf: true,
            zero: false,
        });
    }
    let bits = narrowed.to_bits();
    let exp = ((bits >> FP32_MANTISSA_BITS) & 0xFF) as i32;
    let frac = u64::from(bits & 0x7F_FFFF);
    Ok(Fp32 {
        sign: bits >> 31,
        exp,
        sig: frac | (1 << FP32_MANTISSA_BITS),
        inf: false,
        zero: exp == 0 && frac == 0,
    })
}

/// `RTN(value / 2^shift)` for `shift > 0`, an exact half rounding up.
fn round_shift(value: u64, shift: i32) -> u64 {
    debug_assert!(shift > 0 && value < 1 << 24);
    if shift >= 26 {
        return 0; // value + 2^(shift-1) < 2^shift
    }
    (value + (1 << (shift - 1))) >> shift
}

/// `(Exp, M, saturated)` of one finite element (§4.3.2.2).
fn encode_fields(p: &Fp32, scale: i32, fe: u32, fm: u32) -> (u32, u32, bool) {
    let clamp_exp = (1i32 << fe) - 1;
    let fm_i = fm as i32;
    let distance = scale - p.exp;
    if distance < clamp_exp {
        // The direct branch: the round can carry into fm + 1 bits.
        let man = round_shift(p.sig, FP32_MANTISSA_BITS - fm_i) - (1 << fm);
        if man == 1 << fm {
            if distance > 0 {
                return ((distance - 1) as u32, 0, false);
            }
            return (0, (1 << fm) - 1, true); // no binade above the scale: saturate
        }
        return (distance as u32, man as u32, false);
    }
    // The clamp branch: keep the magnitude.
    let shift = distance - clamp_exp + 1;
    let man = round_shift(p.sig, FP32_MANTISSA_BITS - fm_i + shift);
    if man == 1 << fm {
        return ((clamp_exp - 1) as u32, 0, false);
    }
    (clamp_exp as u32, man as u32, false)
}

fn pack(sign: u32, exp: u32, man: u32, format: &Nx8Format, fe: u32, fm: u32) -> u8 {
    let mut code = (exp << fm) | man;
    if format.signed() {
        code |= sign << (fe + fm);
    }
    (code << (8 - format.num_bits)) as u8
}

fn active_flags(active: Option<&[bool]>, n: usize) -> Result<Vec<bool>, Nx8Error> {
    match active {
        None => Ok(vec![true; n]),
        Some(flags) if flags.len() == n => Ok(flags.to_vec()),
        Some(flags) => Err(Nx8Error(format!(
            "active mask has {} entries for {n} values",
            flags.len()
        ))),
    }
}

fn scale_of(fields: &[Fp32], flags: &[bool]) -> i32 {
    fields
        .iter()
        .zip(flags)
        .filter(|(p, on)| **on && !p.inf)
        .map(|(p, _)| p.exp)
        .max()
        .unwrap_or(0)
}

fn all_fields(values: &[f64]) -> Result<Vec<Fp32>, Nx8Error> {
    values.iter().map(|v| fp32_fields(*v)).collect()
}

/// The row's scale: the largest raw exponent among active finite elements
/// (§4.3.2.1; `row_scale`).
///
/// # Errors
///
/// A NaN value, or an `active` mask of another length.
pub fn row_scale(values: &[f64], active: Option<&[bool]>) -> Result<u32, Nx8Error> {
    let flags = active_flags(active, values.len())?;
    Ok(scale_of(&all_fields(values)?, &flags) as u32)
}

/// The common denominator of the dynamic rule, `2^S`: an element's magnitude
/// in units of its row's scale is `sig / 2^(23 + distance)` with
/// `distance <= fm1 + 2 <= 8`, and every step is `2^-k` with `k <= 7`.
const SCORE_SHIFT: i32 = 31;

/// `(sum(A), sum(B))` of the dynamic rule (§4.3.2.3) for a signed width
/// `num_bits` (`dynamic_scores`): Python's `Fraction` arithmetic, done on
/// integers over `2^31` (`2^62` for the squares). Python allows any width; a
/// dynamic format is 8 bits wide and the spec's example uses 6, so this takes
/// 2 to 8.
///
/// # Errors
///
/// A NaN value, an `active` mask of another length, or `num_bits` outside 2-8.
pub fn dynamic_scores(
    values: &[f64],
    num_bits: u32,
    active: Option<&[bool]>,
) -> Result<(u64, u64), Nx8Error> {
    if !(2..=8).contains(&num_bits) {
        return Err(Nx8Error(format!(
            "dynamic_scores takes a width of 2-8 bits, got {num_bits}"
        )));
    }
    let fm1 = num_bits as i32 - 2;
    let flags = active_flags(active, values.len())?;
    let fields = all_fields(values)?;
    let scale = scale_of(&fields, &flags);
    let (mut sum_a, mut sum_b) = (0u64, 0u64);
    for (p, on) in fields.iter().zip(&flags) {
        if !on || p.inf {
            continue;
        }
        let distance = scale - p.exp;
        let weight_log2 = if distance == 0 {
            2 * fm1
        } else if 1 < distance && distance <= fm1 + 2 {
            2 * (fm1 + 1)
        } else {
            continue;
        };
        // mag = sig * 2^(exp - scale - 23), over 2^S.
        let mag = u128::from(p.sig) << (SCORE_SHIFT - FP32_MANTISSA_BITS - distance);
        // Steps 2^-(min(d, 1) + fm1) and 2^-(min(d, 3) + fm1 - 1), over 2^S.
        let step1 = 1u128 << (SCORE_SHIFT - distance.min(1) - fm1);
        let step2 = 1u128 << (SCORE_SHIFT - distance.min(3) - fm1 + 1);
        let err1 = mag % step1;
        let err2 = mag % step2;
        // |err2^2 - err1^2| * weight, over 2^2S; RTN = floor(v + 1/2).
        let diff = (err2 * err2).abs_diff(err1 * err1) << weight_log2;
        let half = 1u128 << (2 * SCORE_SHIFT - 1);
        let term = ((diff + half) >> (2 * SCORE_SHIFT)) as u64;
        if distance == 0 {
            sum_a += term;
        } else {
            sum_b += term;
        }
    }
    Ok((sum_a, sum_b))
}

/// `dynamic_exponent` for a dynamic row: 0 (E1M6) or 1 (E2M5), §4.3.2.3.
///
/// # Errors
///
/// A NaN value, or an `active` mask of another length.
pub fn choose_dynamic_exponent(values: &[f64], active: Option<&[bool]>) -> Result<u32, Nx8Error> {
    let (sum_a, sum_b) = dynamic_scores(values, 8, active)?;
    Ok(if (sum_b as i128) - 4 * (sum_a as i128) < 0 {
        0
    } else {
        1
    })
}

/// Quantize up to 128 values to one NX8 row (§4.3.2; `encode_row`). Values
/// are rounded to FP32 first; inactive elements and the tail are the value 0.
///
/// # Errors
///
/// More than 128 values, a NaN value, or an `active` mask of another length.
pub fn encode_row(
    values: &[f64],
    format: &Nx8Format,
    active: Option<&[bool]>,
) -> Result<EncodedRow, Nx8Error> {
    if values.len() > ROW_ELEMENTS {
        return Err(Nx8Error(format!(
            "an NX8 row holds {ROW_ELEMENTS} elements, got {}",
            values.len()
        )));
    }
    let flags = active_flags(active, values.len())?;
    let fields = all_fields(values)?;
    let scale = scale_of(&fields, &flags);
    let dynamic_exponent = if format.dynamic() {
        choose_dynamic_exponent(values, active)?
    } else {
        0
    };
    let fe = format.exp_bits(dynamic_exponent);
    let fm = format.man_bits(dynamic_exponent);
    let clamp_exp = (1 << fe) - 1;
    let mut elements = [pack(0, clamp_exp, 0, format, fe, fm); ROW_ELEMENTS];
    let mut saturated = false;
    for (i, (p, on)) in fields.iter().zip(&flags).enumerate() {
        if !on {
            continue;
        }
        let (exp, man, sat) = if !format.signed() && p.sign == 1 && !p.zero {
            (clamp_exp, 0, true) // negative into unsigned: 0
        } else if p.inf {
            (0, (1 << fm) - 1, true)
        } else {
            encode_fields(p, scale, fe, fm)
        };
        saturated |= sat;
        elements[i] = pack(p.sign, exp, man, format, fe, fm);
    }
    Ok(EncodedRow {
        elements,
        scale: scale as u32,
        dynamic_exponent,
        saturated,
    })
}

/// `2^n` for `-1022 <= n <= 1023`, exactly.
fn pow2(n: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&n));
    f64::from_bits(((n + 1023) as u64) << 52)
}

/// The value of one NX8 element (§3.2.1; `decode_element`), exact in a double.
pub fn decode_element(code: u8, format: &Nx8Format, scale: u32, dynamic_exponent: u32) -> f64 {
    let fe = format.exp_bits(dynamic_exponent);
    let fm = format.man_bits(dynamic_exponent);
    let bits = u32::from(code) >> (8 - format.num_bits);
    let man = bits & ((1 << fm) - 1);
    let exp = (bits >> fm) & ((1 << fe) - 1);
    let sign = if format.signed() {
        (bits >> (fe + fm)) & 1
    } else {
        0
    };
    let clamp_exp = (1 << fe) - 1;
    let unbiased = scale as i32 - SCALE_BIAS;
    // ldexp(1 + man/2^fm, unbiased - exp), or ldexp(man/2^fm, unbiased -
    // (clamp - 1)): an integer below 2^8 times a power of two, so exact.
    let (significand, power) = if exp < clamp_exp {
        ((1 << fm) + man, unbiased - exp as i32)
    } else {
        (man, unbiased - (clamp_exp as i32 - 1))
    };
    let magnitude = f64::from(significand) * pow2(power - fm as i32);
    if sign == 1 { -magnitude } else { magnitude }
}

/// Every code's value in `format` for one row's metadata word, rounded to FP32
/// as MULT expands an element (`nx8_table`).
pub fn nx8_table(format: &Nx8Format, metadata: u32) -> [f64; 256] {
    std::array::from_fn(|code| mult_element(code as u8, format, metadata))
}

/// One code's value in `format` for its row's metadata word, rounded to FP32
/// as MULT expands an element: one entry of [`nx8_table`].
pub fn mult_element(code: u8, format: &Nx8Format, metadata: u32) -> f64 {
    let (scale, dynamic_exponent) = split_metadata(metadata);
    let value = decode_element(code, format, scale, dynamic_exponent);
    f64::from(value as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e4() -> Nx8Format {
        Nx8Format::new(1, 4, 8, false).unwrap()
    }

    #[test]
    fn decodes_the_hand_worked_codes() {
        // ipu-emu test_numerics.py's hand-worked E4 values (ARCH-stage-mult §3.2.1).
        let cases = [
            (0x00, 127, 1.0),
            (0x08, 127, 0.5),
            (0x0C, 127, 0.75),
            (0x80, 127, -1.0),
            (0x78, 127, 0.0),
            (0x00, 130, 8.0),
            (0x79, 127, 2.0f64.powi(-17)),
        ];
        for (code, scale, value) in cases {
            assert_eq!(decode_element(code, &e4(), scale, 0), value, "{code:#x}");
        }
    }

    #[test]
    fn dynamic_scores_takes_widths_2_to_8() {
        assert!(dynamic_scores(&[1.0], 1, None).is_err());
        assert!(dynamic_scores(&[1.0], 9, None).is_err());
        assert_eq!(dynamic_scores(&[1.0], 8, None).unwrap(), (0, 0));
    }

    #[test]
    fn rejects_what_python_rejects() {
        let err = Nx8Format::new(1, 4, 4, false).unwrap_err();
        assert_eq!(
            err.0,
            "invalid NX8 format Nx8Format(sign=1, exp_format=4, num_bits=4, dynamic=False): \
             fe + sign exceeds num_bits"
        );
        assert!(encode_row(&[f64::NAN], &e4(), None).is_err());
    }
}
