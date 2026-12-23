//! Reprojection noise measured on a solve's own residuals. The solve starts
//! from 1 px at octave 0; a sub-pixel keypoint is several times better. With
//! 1 px, an observation a few px off sits inside the kernel's knee and pulls
//! at full weight, though it is many sigmas out, and the images weigh several
//! times too little against the IMU.

use std::f64::consts::SQRT_2;

use super::problem::{Problem, State};
use crate::mapping::ba::calibration_states::Layout;

/// Cauchy scale, in sigmas, that keeps 95 % efficiency on Gaussian residuals
/// (Holland and Welsch 1977).
pub(super) const CAUCHY_SIGMAS: f64 = 2.385;
/// Median of the norm of two independent unit Gaussians: `sqrt(2 ln 2)`.
const MEDIAN_NORM: f64 = 1.177_41;
/// The same for one Gaussian with their summed variance: `0.6745 sqrt(2)`.
/// The point of two views takes up all but the error across the epipolar
/// line, so their residuals lie on one line. At equal sigmas.
const MEDIAN_NORM_TWO_VIEWS: f64 = 0.953_87;
/// Residual rows of one observation, and the DoF of a landmark.
const ROWS: f64 = 2.0;
const LANDMARK_DOF: f64 = 3.0;

impl Problem<'_> {
    /// Sigma (px at octave 0, per axis) of the reprojection noise of the
    /// active observations at `state`; `None` without a positive noise.
    ///
    /// A landmark takes 3 of the `2n` residuals of its `n` observations, so
    /// they come out small by `sqrt(1 - 3 / 2n)`: half of the noise with two
    /// views. Each residual is divided by that and by its median at unit
    /// noise, so the median of all of them is the noise at any mix of track
    /// lengths (three views read about 5 % low), and the few mismatches do
    /// not move it. A stereo depth holds the point as well, which makes the
    /// pixel residuals larger, so a track with one is left out.
    pub(super) fn measured_noise_px(&self, state: &State, layout: &Layout) -> Option<f64> {
        let mut errors = Vec::new();
        for list in &self.by_landmark {
            let views: Vec<usize> = (list.iter().copied())
                .filter(|&o| self.is_active(o))
                .collect();
            let has_depth = |&o: &usize| self.observations[o].depth.is_some();
            if views.len() < 2 || views.iter().any(has_depth) {
                continue;
            }
            let share = (1.0 - LANDMARK_DOF / (ROWS * views.len() as f64)).sqrt();
            let inv_sigma = |o: usize| self.observations[o].inv_sigma;
            errors.extend(views.iter().map(|&o| {
                let median = match views[..] {
                    // The point follows the finer view, whose residual is
                    // the smaller one in sigmas.
                    [a, b] => {
                        let other = inv_sigma(a + b - o);
                        MEDIAN_NORM_TWO_VIEWS * (SQRT_2 * other / inv_sigma(o).hypot(other))
                    }
                    _ => MEDIAN_NORM,
                };
                // `inv_sigma` holds the image scale too.
                let error = self.pixel_error(o, state, layout) / self.observations[o].image_scale;
                error * inv_sigma(o) / (share * median)
            }));
        }
        if errors.is_empty() {
            return None;
        }
        let middle = errors.len() / 2;
        let (_, &mut sigma, _) = errors.select_nth_unstable_by(middle, f64::total_cmp);
        (sigma.is_finite() && sigma > 0.0).then_some(sigma)
    }
}
