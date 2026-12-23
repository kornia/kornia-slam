//! Checks that the configurations of the pose graph and its front ends share.

/// Finite and above zero.
pub(crate) fn is_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
