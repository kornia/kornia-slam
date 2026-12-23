//! Reprojection noise measured on a solve's own residuals. The solve starts
//! from 1 px at octave 0; a sub-pixel keypoint is several times better. With
//! 1 px, an observation a few px off sits inside the kernel's knee and pulls
//! at full weight, though it is many sigmas out, and the images weigh several
//! times too little against the IMU.

use kornia_algebra::SMatF64;

use super::problem::{Problem, State};
use crate::mapping::ba::calibration_states::Layout;

/// Cauchy scale, in sigmas, that keeps 95 % efficiency on Gaussian residuals
/// (Holland and Welsch 1977).
pub(super) const CAUCHY_SIGMAS: f64 = 2.385;
/// Below this share of its length a column says nothing new: the views do not
/// constrain that direction of the point.
const DEPENDENT_COLUMN: f64 = 1e-9;

impl Problem<'_> {
    /// Sigma (px at octave 0, per axis) of the reprojection noise of the
    /// active observations at `state`; `None` without a positive noise.
    ///
    /// Each residual is divided by the median it would have at unit noise
    /// ([`unit_medians`]), so the median of all of them is the noise at any
    /// mix of track lengths, sigmas and geometry, and the few mismatches do
    /// not move it. A stereo depth holds the point as well, by a sigma that is
    /// not measured here, so a track with one is left out.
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
            let jacobians: Vec<_> = (views.iter())
                .map(|&o| self.linearize_observation(o, state, layout).j_point)
                .collect();
            for (&o, median) in views.iter().zip(unit_medians(&jacobians)) {
                // `inv_sigma` holds the image scale too.
                let obs = &self.observations[o];
                let error = self.pixel_error(o, state, layout) / obs.image_scale * obs.inv_sigma;
                if median > 0.0 {
                    errors.push(error / median);
                }
            }
        }
        if errors.is_empty() {
            return None;
        }
        let middle = errors.len() / 2;
        let (_, &mut sigma, _) = errors.select_nth_unstable_by(middle, f64::total_cmp);
        (sigma.is_finite() && sigma > 0.0).then_some(sigma)
    }
}

/// Per view of one track, the median norm of its whitened pixel residual at
/// unit noise, from the views' whitened Jacobians by the point (rows `u`, `v`).
///
/// The fitted point absorbs the part of the noise that lies in the span of the
/// Jacobian's columns: `I - Q Qᵀ` is left, for an orthonormal basis `Q` of it.
/// Two views keep one direction of their four, split between them by their
/// sigmas and distances to the point.
pub(super) fn unit_medians(views: &[SMatF64<3, 3>]) -> Vec<f64> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(3);
    for d in 0..3 {
        let mut column: Vec<f64> = (views.iter())
            .flat_map(|j| [j[(0, d)], j[(1, d)]])
            .collect();
        let length = dot(&column, &column).sqrt();
        // Twice: a far point's columns are nearly dependent.
        for q in basis.iter().chain(&basis) {
            let along = dot(&column, q);
            (column.iter_mut().zip(q)).for_each(|(c, q)| *c -= along * q);
        }
        let left = dot(&column, &column).sqrt();
        if left > DEPENDENT_COLUMN * length {
            column.iter_mut().for_each(|c| *c /= left);
            basis.push(column);
        }
    }
    (0..views.len())
        .map(|i| {
            let (mut uu, mut uv, mut vv) = (1.0, 0.0, 1.0);
            for q in &basis {
                let (u, v) = (q[2 * i], q[2 * i + 1]);
                uu -= u * u;
                uv -= u * v;
                vv -= v * v;
            }
            let (mean, spread) = (0.5 * (uu + vv), (0.5 * (uu - vv)).hypot(uv));
            median_norm(mean + spread, mean - spread)
        })
        .collect()
}

/// Median norm of a 2D Gaussian with the variances `large >= small` along its
/// axes. Exact on a line (`0.6745²`) and for a circle (`2 ln 2`); the parabola
/// between them is within 0.7 % of the numeric median.
fn median_norm(large: f64, small: f64) -> f64 {
    if large <= DEPENDENT_COLUMN {
        return 0.0;
    }
    let t = (small / large).max(0.0);
    (large * (0.454_94 + t * (0.931_36 + 0.329_29 * (1.0 - t)))).sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
