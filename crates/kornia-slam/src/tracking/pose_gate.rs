//! The pose-acceptance gate: a tracked pose is checked against the inertial
//! prediction before it becomes the state.
//!
//! The innovation test, after OpenVINS (`UpdaterMSCKF.cpp:215-229`), measures
//! the pose against the prediction's propagated covariance plus the pose's own
//! visual covariance, so its bound widens with the coast; the system judges it
//! after the tracker.

use std::collections::VecDeque;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{SMatF64, SVecF64};

/// Whether a tracked pose that disagrees with the inertial prediction is
/// rejected; `Disabled` accepts on inliers alone. The default rejects; without
/// an IMU nothing is judged.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PoseGate {
    Disabled,
    /// The pose against the IMU-propagated covariance.
    Innovation(InnovationGate),
}

impl Default for PoseGate {
    fn default() -> Self {
        Self::Innovation(InnovationGate::default())
    }
}

/// The innovation test of a tracked pose: `δ = Log(T_pred⁻¹ T)` against
/// `S = P_pred + P_vis` at 99.9 %, after OpenVINS (`UpdaterMSCKF.cpp:215-229`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct InnovationGate {
    pub mode: InnovationMode,
}

/// `Observe` counts and logs the poses past the bound; `Reject` coasts them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum InnovationMode {
    Observe,
    #[default]
    Reject,
}

/// χ²₆ at 99.9 %, and the χ²₆ median the consistency scale divides by.
pub(crate) const CHI2_6_999: f64 = 22.458;
const CHI2_6_MEDIAN: f64 = 5.348;
/// The median NIS of the last this many accepted frames (median noise about
/// 5 %), and the fewest it is read from.
const SCALE_WINDOW: usize = 200;
const SCALE_MIN_SAMPLES: usize = 50;

impl InnovationGate {
    /// Whether `nis` is past the bound scaled by `scale`; NaN is.
    pub(crate) fn is_over(nis: f64, scale: f64) -> bool {
        let scaled = nis / scale;
        scaled.is_nan() || scaled > CHI2_6_999
    }
}

/// `δᵀ S⁻¹ δ`; `None` when `S` is not positive definite.
pub(crate) fn nis<const N: usize>(delta: &SVecF64<N>, s: &SMatF64<N, N>) -> Option<f64> {
    let value = delta.dot(&s.cholesky()?.solve(delta));
    value.is_finite().then_some(value)
}

/// How far the NIS of accepted frames runs above χ²₆: `c = max(1, median /
/// 5.348)` over the last [`SCALE_WINDOW`] of them. The pixel noise behind
/// `P_vis` is a model, so the bound follows the measured consistency; the
/// floor keeps it from tightening below the model. Both buffers hold at most
/// [`SCALE_WINDOW`] values and are reused, so a push allocates nothing once
/// the window is full.
#[derive(Debug, Clone, Default)]
pub(crate) struct ConsistencyScale {
    window: VecDeque<f64>,
    sorted: Vec<f64>,
    scale: f64,
}

impl ConsistencyScale {
    pub(crate) fn push(&mut self, nis: f64) {
        if !nis.is_finite() {
            return;
        }
        if self.window.len() == SCALE_WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(nis);
        self.sorted.clear();
        self.sorted.extend(self.window.iter().copied());
        self.sorted.sort_unstable_by(f64::total_cmp);
        let n = self.sorted.len();
        let median = if n % 2 == 1 {
            self.sorted[n / 2]
        } else {
            0.5 * (self.sorted[n / 2 - 1] + self.sorted[n / 2])
        };
        self.scale = (median / CHI2_6_MEDIAN).max(1.0);
    }

    /// `c`, once [`SCALE_MIN_SAMPLES`] frames feed the median.
    pub(crate) fn scale(&self) -> Option<f64> {
        (self.window.len() >= SCALE_MIN_SAMPLES).then_some(self.scale)
    }
}

/// What a tracked pose is checked against; poses are world-to-camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GateReference {
    /// The inertial prediction of this frame.
    pub prediction: Pose3d,
    /// While lost: the last tracked pose and the seconds since it.
    pub lost: Option<(Pose3d, f64)>,
}

impl PoseGate {
    pub(crate) fn innovation(&self) -> Option<&InnovationGate> {
        match self {
            Self::Innovation(gate) => Some(gate),
            Self::Disabled => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_innovation_variant_rejects_by_default() {
        assert!(PoseGate::default().innovation().is_some());
        assert!(PoseGate::Disabled.innovation().is_none());
        assert_eq!(InnovationGate::default().mode, InnovationMode::Reject);
        assert!(!InnovationGate::is_over(CHI2_6_999, 1.0));
        assert!(InnovationGate::is_over(CHI2_6_999 * 1.01, 1.0));
        assert!(!InnovationGate::is_over(CHI2_6_999 * 1.9, 2.0));
    }
}
