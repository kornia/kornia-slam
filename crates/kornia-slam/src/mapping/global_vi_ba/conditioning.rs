//! Conditioning gate: landmarks whose rays barely converge, or that sit at a
//! camera, carry almost no structure but can veto every LM step (their
//! depth direction is undamped until λ exceeds their parallax squared).
//! The gate follows ORB-SLAM3's triangulation test (`cosParallaxRays <
//! 0.9998`, `LocalMapping.cc`) and the reference's 1° rule (`ba.py`
//! `MIN_PARALLAX`).

use kornia_algebra::Vec3F64;

use super::problem::{Problem, State};
use crate::mapping::ba::calibration_states::Layout;

/// What the gate removed: landmarks, and their observations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Dropped {
    pub(super) landmarks: usize,
    pub(super) observations: usize,
}

impl Problem<'_> {
    /// Deactivates every active observation of a landmark whose active rays
    /// span less than `min_parallax_deg` (largest pairwise angle at the
    /// landmark), or that lies nearer than `min_depth_m` along the optical
    /// axis of any active view, or behind it. A threshold of 0 is off. A
    /// landmark with a depth observation is not dropped for parallax: the
    /// depth fixes it along the ray.
    pub(super) fn drop_ill_conditioned(
        &self,
        state: &State,
        layout: &Layout,
        min_parallax_deg: f64,
        min_depth_m: f64,
    ) -> Dropped {
        if min_parallax_deg <= 0.0 && min_depth_m <= 0.0 {
            return Dropped::default();
        }
        let max_cos = min_parallax_deg.to_radians().cos();
        let mut dropped = Dropped::default();
        let mut rays: Vec<Vec3F64> = Vec::new();
        for (landmark, list) in self.by_landmark.iter().enumerate() {
            let active: Vec<usize> = list
                .iter()
                .copied()
                .filter(|&o| self.is_active(o))
                .collect();
            if active.is_empty() {
                continue;
            }
            let point = state.landmarks[landmark];
            rays.clear();
            let mut near = false;
            for &o in &active {
                let obs = &self.observations[o];
                if min_depth_m > 0.0 && self.depth_in_view(obs, state, layout) < min_depth_m {
                    near = true;
                    break;
                }
                let ray = point - self.camera_centre_world(obs, state);
                rays.push(ray * (1.0 / ray.length().max(f64::MIN_POSITIVE)));
            }
            let has_depth = active.iter().any(|&o| self.observations[o].depth.is_some());
            let narrow =
                min_parallax_deg > 0.0 && !near && !has_depth && widest_cos(&rays) > max_cos;
            if near || narrow {
                for &o in &active {
                    self.observations[o].active.set(false);
                }
                dropped.landmarks += 1;
                dropped.observations += active.len();
            }
        }
        dropped
    }
}

/// Cosine of the widest pair among unit `rays`; 1 with fewer than two.
fn widest_cos(rays: &[Vec3F64]) -> f64 {
    let mut min_cos = 1.0_f64;
    for (i, a) in rays.iter().enumerate() {
        for b in &rays[i + 1..] {
            min_cos = min_cos.min(a.dot(*b));
        }
    }
    min_cos
}
