//! Lane arithmetic as `ipu_emu.numerics.codecs` does it: FP32 storage,
//! float64 computation, one rounding at the store, first-NaN-wins.

/// An FP32 lane widened to the compute domain (numpy's `astype(np.float64)`).
/// A signalling NaN comes back quiet, as the hardware conversion makes it.
pub fn widen(bits: u32) -> f64 {
    f64::from(f32::from_bits(bits))
}

/// A double rounded to FP32 the way numpy's `astype(np.float32)` does it under
/// `np.errstate(all="ignore")`: to nearest, ties to even; an overflow is an
/// infinity; a NaN keeps its sign and the top of its payload.
pub fn narrow(x: f64) -> u32 {
    (x as f32).to_bits()
}

/// `struct.pack_into("<f", ...)` refused the value: a finite double that
/// rounds to an FP32 infinity (`OverflowError: float too large to pack with
/// f format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackOverflow;

/// `struct.pack("<f", x)`: [`narrow`], but a finite value that rounds to an
/// infinity raises.
///
/// # Errors
///
/// [`PackOverflow`] for a finite `x` beyond FP32's range.
pub fn pack_f32(x: f64) -> Result<u32, PackOverflow> {
    let y = x as f32;
    if y.is_infinite() && !x.is_infinite() {
        return Err(PackOverflow);
    }
    Ok(y.to_bits())
}

/// `a + b` with first-NaN-wins (`_first_nan_wins`): a NaN `a` is the result,
/// whatever `b` is; otherwise the IEEE sum (whose NaN, if any, is `b`'s or the
/// default NaN). The order matters because the hardware's choice between two
/// NaN operands follows operand order, which a compiler may swap.
pub fn add(a: f64, b: f64) -> f64 {
    if a.is_nan() { a } else { a + b }
}

/// `a - b`, first-NaN-wins.
pub fn sub(a: f64, b: f64) -> f64 {
    if a.is_nan() { a } else { a - b }
}

/// `a * b`, first-NaN-wins.
pub fn mul(a: f64, b: f64) -> f64 {
    if a.is_nan() { a } else { a * b }
}

/// Python's `max(a, b)` per lane (`LaneCodec.max`): `b` only where `b > a`.
pub fn max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
