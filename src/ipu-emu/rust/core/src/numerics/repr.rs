//! Python's `repr(float)`, for messages that quote a value (`{x!r}`).

/// `repr(x)` as CPython writes it: the shortest digits that read back as `x`,
/// in fixed notation for decimal exponents from -4 to 16 (`0.0001`,
/// `1000000000000000.0`), else in exponent notation (`1e-05`, `1.5e+16`).
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}inf");
    }
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    let (digits, exponent) = shortest_digits(x.abs());
    let n = digits.len() as i32;
    // The value is 0.<digits> * 10^decpt.
    let decpt = exponent + 1;
    let body = if decpt <= -4 || decpt > 16 {
        let (first, rest) = digits.split_at(1);
        let dot = if rest.is_empty() { "" } else { "." };
        let esign = if exponent < 0 { '-' } else { '+' };
        format!("{first}{dot}{rest}e{esign}{:02}", exponent.abs())
    } else if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat((-decpt) as usize))
    } else if decpt >= n {
        format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        let (int, frac) = digits.split_at(decpt as usize);
        format!("{int}.{frac}")
    };
    format!("{sign}{body}")
}

/// `d[.ddd]e<exp>` split into its digits and its exponent.
fn split_sci(sci: &str) -> (String, i32) {
    let (mantissa, exponent) = sci.split_once('e').expect("{:e} writes an exponent");
    let digits = mantissa.chars().filter(|c| *c != '.').collect();
    (
        digits,
        exponent.parse().expect("{:e} writes an integer exponent"),
    )
}

/// The shortest digits that read back as `x > 0`, and the decimal exponent
/// of the first, as CPython's `repr` chooses them (David Gay's `dtoa`, mode 0).
///
/// Rust's `{:e}` finds the same length, but where two strings of that length
/// are equally near `x` it can take the upper one (`709.7825317382813` for
/// 709.78253173828125), where `dtoa` rounds half to even (`...812`). So the
/// digits are `x`'s exact decimal expansion rounded half to even to that
/// length, when they read back as `x`.
fn shortest_digits(x: f64) -> (String, i32) {
    let (rust_digits, exponent) = split_sci(&format!("{x:e}"));
    let n = rust_digits.len();
    // A double's exact decimal expansion has at most 767 significant digits.
    let (exact, exact_exponent) = split_sci(&format!("{x:.767e}"));
    let exact = exact.as_bytes();
    let mut kept: Vec<u8> = exact[..n].to_vec();
    let rest = &exact[n..];
    let round_up = match rest.first() {
        Some(b'5') if rest[1..].iter().all(|d| *d == b'0') => (kept[n - 1] - b'0') % 2 == 1,
        Some(d) => *d >= b'5',
        None => false,
    };
    let mut exponent_even = exact_exponent;
    if round_up {
        let mut i = n;
        loop {
            if i == 0 {
                kept.insert(0, b'1');
                kept.pop();
                exponent_even += 1;
                break;
            }
            i -= 1;
            if kept[i] == b'9' {
                kept[i] = b'0';
            } else {
                kept[i] += 1;
                break;
            }
        }
    }
    let even = String::from_utf8(kept).expect("ASCII digits");
    let trimmed = even.trim_end_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    let reads_back = format!("{trimmed}e{}", exponent_even - (trimmed.len() as i32 - 1))
        .parse::<f64>()
        .is_ok_and(|y| y == x);
    if reads_back && trimmed.len() <= n {
        (trimmed.to_string(), exponent_even)
    } else {
        (rust_digits, exponent)
    }
}

#[cfg(test)]
mod tests {
    use super::py_float_repr;

    #[test]
    fn matches_cpython_on_hand_checked_values() {
        // Each expected string is CPython 3.10's repr of the value.
        let cases = [
            (1.0, "1.0"),
            (-2.5, "-2.5"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123456.789, "123456.789"),
            (709.782_531_738_281_2, "709.7825317382812"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (3.4028234663852886e38, "3.4028234663852886e+38"),
            (1.401298464324817e-45, "1.401298464324817e-45"),
            (-0.0, "-0.0"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
        ];
        for (x, expected) in cases {
            assert_eq!(py_float_repr(x), expected, "{x:e}");
        }
    }
}
