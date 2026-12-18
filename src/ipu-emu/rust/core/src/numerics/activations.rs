//! The activations, as `ipu_emu.activations` computes them (ADR 0007).
//!
//! Each function is the Python one transcribed operation by operation: the
//! same IEEE double operations in the same order (Rust neither reassociates
//! nor contracts them into FMAs), the same comparisons (so a NaN or a signed
//! zero takes the same branch), and the C math library through
//! [`super::libm`], which calls what CPython's `math` calls. The inputs are
//! doubles (an R_ACC lane widened from FP32); the results are doubles, which
//! the caller rounds to FP32 as the Python emulator does.

use super::libm::{MathError, py_erf, py_exp, py_log1p, py_pow2_nonpositive, py_tanh};
use super::repr::py_float_repr;
use crate::isa::{AaqActivationFn, ActivationFn};

/// The activation parameters `ACTIVATE.EXACT` reads (`ActivationParams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivationParams {
    pub elu_alpha: f64,
    pub window_a: f64,
    pub window_b: f64,
}

impl Default for ActivationParams {
    /// `DEFAULT_ELU_ALPHA`, `DEFAULT_WINDOW_A` and `DEFAULT_WINDOW_B`.
    fn default() -> Self {
        ActivationParams {
            elu_alpha: 1.0,
            window_a: 0.0,
            window_b: 0.1,
        }
    }
}

/// Python's `max(a, b)`: `b` only when `b > a`, so a NaN `a` stays, and of
/// `-0.0` and `0.0` the first wins.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's `min(a, b)`: `b` only when `b < a`.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn relu(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

fn relu6(x: f64) -> f64 {
    py_min(py_max(x, 0.0), 6.0)
}

fn sigmoid(x: f64) -> Result<f64, MathError> {
    if x >= 0.0 {
        let z = py_exp(-x)?;
        return Ok(1.0 / (1.0 + z));
    }
    let z = py_exp(x)?;
    Ok(z / (1.0 + z))
}

fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + py_erf(x / 2.0f64.sqrt()))
}

fn softplus(x: f64) -> Result<f64, MathError> {
    if x > 20.0 {
        return Ok(x);
    }
    if x < -20.0 {
        return py_exp(x);
    }
    Ok(py_log1p(py_exp(x)?))
}

/// `math.log(2.0)`: the double nearest ln 2.
const LOG_2: f64 = std::f64::consts::LN_2;

/// `apply_activation(fn_id, x, ...)`, the emulator-only `ACTIVATE.EXACT`'s
/// fifteen functions. An id that names no function is the identity.
///
/// # Errors
///
/// [`MathError::Overflow`] where Python's `math.exp` raises `OverflowError`
/// (`exp2` of an input above about 1024).
pub fn apply_activation(fn_id: u32, x: f64, params: &ActivationParams) -> Result<f64, MathError> {
    let Some(function) = ActivationFn::from_id(fn_id) else {
        return Ok(x);
    };
    Ok(match function {
        ActivationFn::Identity => x,
        ActivationFn::Relu => relu(x),
        ActivationFn::Relu6 => relu6(x),
        ActivationFn::Sigmoid => sigmoid(x)?,
        ActivationFn::Tanh => py_tanh(x),
        ActivationFn::Gelu => x * norm_cdf(x),
        ActivationFn::Softplus => softplus(x)?,
        ActivationFn::Elu => {
            if x >= 0.0 {
                x
            } else {
                params.elu_alpha * (py_exp(x)? - 1.0)
            }
        }
        ActivationFn::Exp2 => py_exp(x * LOG_2)?,
        ActivationFn::Reciprocal => {
            if x != 0.0 {
                1.0 / x
            } else {
                0.0
            }
        }
        ActivationFn::Rsqrt => {
            if x > 0.0 {
                1.0 / x.sqrt()
            } else {
                0.0
            }
        }
        ActivationFn::Silu => x * sigmoid(x)?,
        ActivationFn::Window => {
            if params.window_a <= x && x < params.window_b {
                1.0
            } else {
                0.0
            }
        }
        ActivationFn::Mish => x * py_tanh(softplus(x)?),
        ActivationFn::GeluTanh => {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + py_tanh(c * (x + 0.044715 * (x * x * x))))
        }
    })
}

/// Why `ACTIVATE.QUANTIZE`'s activation raised `EmulatorError`.
#[derive(Clone, Debug, PartialEq)]
pub enum AaqError {
    /// `exp2` of a positive input (ARCH §4.3.1).
    Exp2Positive(f64),
    /// `generic`: the function is a Python callable the test declares, which
    /// the caller evaluates (`AaqOptions.generic`).
    Generic,
    /// An encoding with no function (7).
    NoFunction(u32),
}

impl AaqError {
    /// The `EmulatorError` message Python raises, word for word.
    pub fn message(&self) -> String {
        match self {
            AaqError::Exp2Positive(x) => format!(
                "exp2 of a positive input ({}) is not supported (ARCH §4.3.1)",
                py_float_repr(*x)
            ),
            AaqError::Generic => "ACTIVATE.QUANTIZE generic: no function is declared as loaded \
                 (IpuState.aaq = AaqOptions(generic=...))"
                .to_string(),
            AaqError::NoFunction(id) => {
                format!("ACTIVATE.QUANTIZE activation_fn {id} names no function")
            }
        }
    }
}

/// The ARCH special-case epsilon of `reciprocal` and `rsqrt` (§4.3.1): 2^-127.
const AAQ_EPSILON: f64 = 5.877471754111438e-39;
/// FP32's smallest normal magnitude, 2^-126.
const SMALLEST_NORMAL: f64 = 1.1754943508222875e-38;

fn is_subnormal(x: f64) -> bool {
    x.abs() < SMALLEST_NORMAL
}

fn aaq_reciprocal(x: f64) -> f64 {
    if x.is_infinite() {
        return 0.0;
    }
    let x = if !is_subnormal(x) {
        x
    } else if x.is_sign_negative() {
        x - AAQ_EPSILON
    } else {
        x + AAQ_EPSILON
    };
    1.0 / x
}

fn aaq_rsqrt(x: f64) -> f64 {
    if x.is_infinite() && x > 0.0 {
        return 0.0;
    }
    if x < 0.0 {
        return f64::NAN; // math.nan
    }
    let x = if is_subnormal(x) { x + AAQ_EPSILON } else { x };
    1.0 / x.sqrt()
}

fn aaq_exp2(x: f64) -> Result<f64, AaqError> {
    if x > 0.0 {
        return Err(AaqError::Exp2Positive(x));
    }
    if x.is_infinite() {
        return Ok(0.0);
    }
    Ok(py_pow2_nonpositive(x))
}

/// `apply_aaq_activation(fn_id, x)`: `ACTIVATE.QUANTIZE`'s functions with the
/// architecture's special cases (`ARCH-stage-aaq-str.md` §4.3.1). A NaN input
/// is returned as it is.
///
/// # Errors
///
/// The [`AaqError`] for which Python raises `EmulatorError`.
pub fn apply_aaq_activation(fn_id: u32, x: f64) -> Result<f64, AaqError> {
    if x.is_nan() {
        return Ok(x);
    }
    match AaqActivationFn::from_id(fn_id) {
        Some(AaqActivationFn::Identity) => Ok(x),
        Some(AaqActivationFn::Relu) => Ok(relu(x)),
        Some(AaqActivationFn::Relu6) => Ok(relu6(x)),
        Some(AaqActivationFn::Reciprocal) => Ok(aaq_reciprocal(x)),
        Some(AaqActivationFn::Rsqrt) => Ok(aaq_rsqrt(x)),
        Some(AaqActivationFn::Exp2) => aaq_exp2(x),
        Some(AaqActivationFn::Generic) => Err(AaqError::Generic),
        None => Err(AaqError::NoFunction(fn_id)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_the_powers_of_two_python_uses() {
        assert_eq!(AAQ_EPSILON, 2.0f64.powi(-127));
        assert_eq!(SMALLEST_NORMAL, 2.0f64.powi(-126));
        assert_eq!(LOG_2.to_bits(), 0x3FE6_2E42_FEFA_39EF);
    }

    #[test]
    fn relu6_keeps_python_max_and_min_semantics() {
        // max(-0.0, 0.0) is -0.0 in Python: 0.0 is not greater.
        assert_eq!(relu6(-0.0).to_bits(), (-0.0f64).to_bits());
        let nan = f64::from_bits(0x7FF8_0000_0000_1234);
        assert_eq!(relu6(nan).to_bits(), nan.to_bits());
        assert_eq!(relu(nan).to_bits(), 0.0f64.to_bits());
    }
}
