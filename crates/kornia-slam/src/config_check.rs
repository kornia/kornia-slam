//! Checks that the configurations of the pose graph and its front ends share.

/// `Err` with the name of the first field whose check is false.
pub(crate) fn check_fields(checks: &[(bool, &'static str)]) -> Result<(), &'static str> {
    match checks.iter().find(|(ok, _)| !ok) {
        Some((_, name)) => Err(name),
        None => Ok(()),
    }
}

/// Finite, and zero or more.
pub(crate) fn is_not_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Finite and above zero.
pub(crate) fn is_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
