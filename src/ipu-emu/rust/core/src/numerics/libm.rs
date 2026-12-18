//! The C math library's functions, called exactly as CPython's `math` calls them.
//!
//! The Python emulator computes its activations with `math.exp`, `math.tanh`,
//! `math.erf`, `math.log1p` and `2.0 ** x`; CPython (3.10 and later) computes
//! each with the platform's libm function of the same name. So does this
//! module: Python and Rust load the extension into one process, where both
//! resolve to the same libm code, and get the same bits (D11).
//!
//! Two traps it avoids:
//!
//! - Rust's `f64::exp`, `f64::powf` and the like are LLVM intrinsics, which
//!   LLVM may evaluate or rewrite on its own; and LLVM recognises a call to a
//!   libm function by its name even when it is declared here, and may rewrite
//!   it (`pow(2.0, x)` becomes `exp2(x)`, a different function). Every call
//!   therefore goes through a function pointer hidden behind
//!   [`std::hint::black_box`], which LLVM cannot see through.
//! - CPython adds its own error checks around the libm call (`math_1` in
//!   `Modules/mathmodule.c`, `float_pow` in `Objects/floatobject.c`). The
//!   callers in [`super::activations`] reproduce them where an input can
//!   reach them; [`MathError`] is the exception Python raises.
//!
//! `sqrt` is not here: IEEE 754 requires it correctly rounded, so `f64::sqrt`
//! (one `sqrtsd`) and libm's `sqrt` agree on every input.

use std::hint::black_box;

#[cfg_attr(target_os = "linux", link(name = "m"))]
unsafe extern "C" {
    fn exp(x: f64) -> f64;
    fn tanh(x: f64) -> f64;
    fn erf(x: f64) -> f64;
    fn log1p(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
}

/// An exception CPython's `math` raises where libm returns a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathError {
    /// `OverflowError("math range error")`: a finite input whose result is infinite.
    Overflow,
}

fn call1(f: unsafe extern "C" fn(f64) -> f64, x: f64) -> f64 {
    let f = black_box(f);
    // SAFETY: a libm function of one double: pure, defined for every input.
    unsafe { f(x) }
}

/// `math.exp(x)`: libm `exp`, and CPython's overflow check (`math_1`,
/// `can_overflow`): an infinite result of a finite input raises.
pub fn py_exp(x: f64) -> Result<f64, MathError> {
    let r = call1(exp, x);
    if r.is_infinite() && x.is_finite() {
        return Err(MathError::Overflow);
    }
    Ok(r)
}

/// `math.tanh(x)`: libm `tanh` (bounded, so CPython's checks never fire).
pub fn py_tanh(x: f64) -> f64 {
    call1(tanh, x)
}

/// `math.erf(x)`: libm `erf` (bounded, so CPython's checks never fire).
pub fn py_erf(x: f64) -> f64 {
    call1(erf, x)
}

/// `math.log1p(x)` for `x > -1`: libm `log1p`. CPython's `m_log1p` returns a
/// zero argument itself (keeping its sign), as libm does; its domain checks
/// (`x <= -1`) cannot fire for the arguments the activations pass (`exp(x) >= 0`).
pub fn py_log1p(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    call1(log1p, x)
}

/// `2.0 ** x` for a finite `x <= 0`, as CPython's `float_pow` computes it: 1
/// for a zero exponent, else libm `pow(2, x)`. The result is in `[0, 1]`, so
/// `float_pow`'s range check never fires (an underflow to 0 clears its errno).
pub fn py_pow2_nonpositive(x: f64) -> f64 {
    debug_assert!(x.is_finite() && x <= 0.0);
    if x == 0.0 {
        return 1.0;
    }
    let f: unsafe extern "C" fn(f64, f64) -> f64 = black_box(pow);
    // SAFETY: libm `pow`: pure, defined for every input.
    unsafe { f(2.0, x) }
}
