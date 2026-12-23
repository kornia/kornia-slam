use crate::config_check::{is_not_negative, is_positive};

/// Error of one range measurement, standard deviations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeNoise {
    /// Along the ray at any range, metres.
    pub floor: f64,
    /// Growth along the ray with the square of the range, 1/metres. Zero for a
    /// lidar.
    pub quadratic: f64,
}

impl RangeNoise {
    /// Stereo depth: `σ = r² · σ_disparity / (focal · baseline)` along the
    /// ray.
    pub fn stereo(focal_px: f64, baseline_m: f64, disparity_sigma_px: f64) -> Self {
        Self {
            floor: 0.002,
            quadratic: disparity_sigma_px / (focal_px * baseline_m),
        }
    }

    /// Standard deviation along the ray at `range`, metres.
    pub fn along(&self, range: f64) -> f64 {
        self.floor.hypot(self.quadratic * range * range)
    }

    pub(super) fn is_valid(&self) -> bool {
        is_positive(self.floor) && is_not_negative(self.quadratic)
    }
}
