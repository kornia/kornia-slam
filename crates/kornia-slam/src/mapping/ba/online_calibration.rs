//! Online calibration in the local VI-BA: the settings, the estimate carried
//! from one solve to the next, and the gate that holds it.

use std::fmt::Write as _;

use crate::mapping::ba::calibration_states::{Calibration, Layout};
use crate::mapping::map::ImuFactor as MapImuFactor;

/// Calibration states the local VI-BA estimates online; each is off when
/// `None`. Priors: `value_*`/`sigma` to the factory value, `step_*` to the
/// estimate the solve starts from. Only the local VI-BA reads the estimate:
/// tracking, IMU initialization, full inertial BA and loop-closure BA keep the
/// factory calibration, so with a state away from it the map they read was
/// written under another camera and IMU model.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct OnlineCalibrationConfig {
    /// Camera 0: the rotation of the IMU-camera extrinsic, inside the IMU
    /// residual (VINS-Fusion); camera `k ≥ 1`: of its extrinsic to camera 0.
    pub camera_rotation: Option<RotationSlicePrior>,
    /// Per camera, the focal scale relative to the factory focal.
    pub camera_focal: Option<FocalSlicePrior>,
    /// The symmetric gyro correction `ω ← (I + S) ω`.
    pub gyro_intrinsics: Option<GyroIntrinsicsPrior>,
}

impl OnlineCalibrationConfig {
    /// Whether any state is on.
    pub fn is_enabled(&self) -> bool {
        self.camera_rotation.is_some()
            || self.camera_focal.is_some()
            || self.gyro_intrinsics.is_some()
    }
}

/// Prior of a per-camera rotation offset, degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct RotationSlicePrior {
    /// Sigma of the change from the estimate the solve starts from.
    pub step_sigma_deg: f64,
    /// Sigma of the offset from the factory extrinsic.
    pub value_sigma_deg: f64,
}

/// Prior of a per-camera focal scale `s` (focal / factory focal − 1).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct FocalSlicePrior {
    /// Sigma of the change from the estimate the solve starts from; a
    /// fraction (`1e-3` is 0.1 %), not a percentage.
    pub step_sigma: f64,
    /// Sigma of `s` from the factory focal (`s = 0`); a fraction.
    pub value_sigma: f64,
}

/// Prior of the symmetric gyro correction `S`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct GyroIntrinsicsPrior {
    /// Sigma of every entry of `S` (scales and shears) from 0; unitless,
    /// `1e-3` is a 0.1 % scale.
    pub sigma: f64,
}

/// Oldest free keyframe speed (m/s) below which the states are held
/// (VINS-Fusion `estimator.cpp:1042`).
pub(crate) const GATE_MIN_SPEED_MPS: f64 = 0.2;

/// The calibration estimate carried from one local VI-BA to the next,
/// relative to the factory calibration; `Default` is the factory calibration.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct OnlineCalibrationState {
    /// The values in `Layout::online(&config, cameras)` order.
    values: Vec<f64>,
    config: OnlineCalibrationConfig,
    /// Cameras the values cover: the most any solve has seen, so a window
    /// without the secondary cameras keeps their estimate.
    cameras: usize,
    /// Ungated solves the values come from.
    solves: usize,
}

impl OnlineCalibrationState {
    fn layout(&self) -> Layout {
        Layout::online(&self.config, self.cameras)
    }

    /// Ungated solves the estimate comes from.
    pub(crate) fn solves(&self) -> usize {
        self.solves
    }

    /// The carried values laid out in `layout`: factory (0) for a state the
    /// estimate does not hold.
    pub(crate) fn start(&self, layout: &Layout) -> Calibration {
        let mut start = Calibration::zero(layout);
        let own = self.layout();
        if own.len == self.values.len() {
            transfer(&own, &self.values, layout, &mut start.values);
        }
        start
    }

    /// The state after a solve over `layout` returned `solved`; a gated solve
    /// leaves the estimate unchanged.
    pub(crate) fn advanced(
        &self,
        config: &OnlineCalibrationConfig,
        layout: &Layout,
        solved: &Calibration,
        gated: bool,
    ) -> Self {
        if gated {
            return self.clone();
        }
        let cameras = self.cameras.max(layout.cameras());
        let next_layout = Layout::online(config, cameras);
        let mut values = vec![0.0; next_layout.len];
        let own = self.layout();
        if self.config == *config && own.len == self.values.len() {
            transfer(&own, &self.values, &next_layout, &mut values);
        }
        if layout.len == solved.values.len() {
            transfer(layout, &solved.values, &next_layout, &mut values);
        }
        Self {
            values,
            config: *config,
            cameras,
            solves: self.solves + 1,
        }
    }
}

/// Copies every state both layouts hold from `values` (in `from`) into `out`
/// (in `to`).
fn transfer(from: &Layout, values: &[f64], to: &Layout, out: &mut [f64]) {
    for camera in 0..from.cameras().min(to.cameras()) {
        if let (Some(a), Some(b)) = (from.rotation(camera), to.rotation(camera)) {
            out[b..b + 3].copy_from_slice(&values[a..a + 3]);
        }
        if let (Some(a), Some(b)) = (from.focal(camera), to.focal(camera)) {
            out[b] = values[a];
        }
    }
    if let (Some(a), Some(b)) = (from.gyro(), to.gyro()) {
        out[b..b + 6].copy_from_slice(&values[a..a + 6]);
    }
}

/// The online calibration a marginal prior was formed under; `Default` is
/// the factory calibration, which a calibrated solve at zero values and the
/// plain solve share. A solve under another calibration reads the prior's
/// boundary edge differently, so it does not reuse the prior.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CalibrationStamp(Option<(Layout, Calibration)>);

impl CalibrationStamp {
    pub(crate) fn of(layout: &Layout, values: &Calibration) -> Self {
        Self(
            values
                .values
                .iter()
                .any(|&v| v != 0.0)
                .then(|| (layout.clone(), values.clone())),
        )
    }
}

/// What one calibrated solve reads besides `ViBaParams`.
pub(crate) struct OnlineCalibrationInput<'a> {
    pub(crate) config: OnlineCalibrationConfig,
    pub(crate) start: &'a OnlineCalibrationState,
    /// The map edge of each entry of the solve's IMU edges, in the same order
    /// (raw samples, `t0`, `t1`, bias walk).
    pub(crate) map_edges: Vec<&'a MapImuFactor>,
    /// `LocalBaParams::active_keyframes` of this solve, for the "window full"
    /// gate.
    pub(crate) active_keyframes: usize,
}

/// Whether a solve estimates the states: the oldest free keyframe moves at
/// [`GATE_MIN_SPEED_MPS`] or faster and the window holds `active_keyframes`
/// free keyframes (VINS-Fusion `estimator.cpp:1029-1043`). Otherwise the
/// carried estimate is applied as constants.
pub(crate) fn gate_open(
    oldest_free_speed: Option<f64>,
    free_keyframes: usize,
    active_keyframes: usize,
) -> bool {
    free_keyframes >= active_keyframes
        && oldest_free_speed.is_some_and(|speed| speed >= GATE_MIN_SPEED_MPS)
}

/// The figures of one calibrated solve that its `[online_calib]` debug line
/// prints.
pub(crate) struct SolveLog<'a> {
    pub(crate) gated: bool,
    pub(crate) speed: Option<f64>,
    pub(crate) free: usize,
    pub(crate) layout: &'a Layout,
    pub(crate) values: &'a Calibration,
    /// The newest free keyframe's accel-bias norm, for the absorption check.
    pub(crate) ba_norm: f64,
    pub(crate) reintegrated: usize,
}

impl SolveLog<'_> {
    /// The `[online_calib]` line; only the states that are on.
    pub(crate) fn line(&self, solves: usize) -> String {
        let (layout, values) = (self.layout, self.values);
        let mut line = format!(
            "[online_calib] solves={solves} gated={} speed={:.3} free={}",
            u8::from(self.gated),
            self.speed.unwrap_or(f64::NAN),
            self.free,
        );
        for camera in 0..layout.cameras() {
            if let Some(at) = layout.rotation(camera) {
                let deg = values.vec3(at).to_array().map(f64::to_degrees);
                let _ = write!(
                    line,
                    " cam{camera}_rot_deg=({:.4},{:.4},{:.4})",
                    deg[0], deg[1], deg[2]
                );
            }
        }
        for camera in 0..layout.cameras() {
            if let Some(at) = layout.focal(camera) {
                let _ = write!(
                    line,
                    " cam{camera}_focal_pct={:.4}",
                    values.values[at] * 1e2
                );
            }
        }
        if layout.gyro().is_some() {
            let gyro = values.gyro(layout);
            let (s, k) = (gyro.scale * 1e2, gyro.shear * 1e3);
            let _ = write!(
                line,
                " gyro_scale_pct=({:.4},{:.4},{:.4}) gyro_shear_mrad=({:.4},{:.4},{:.4})",
                s.x, s.y, s.z, k.x, k.y, k.z
            );
        }
        let _ = write!(
            line,
            " ba_norm={:.5} reintegrated={}",
            self.ba_norm, self.reintegrated
        );
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation_and_focal() -> OnlineCalibrationConfig {
        OnlineCalibrationConfig {
            camera_rotation: Some(RotationSlicePrior {
                step_sigma_deg: 0.05,
                value_sigma_deg: 1.0,
            }),
            camera_focal: Some(FocalSlicePrior {
                step_sigma: 5e-4,
                value_sigma: 0.01,
            }),
            gyro_intrinsics: None,
        }
    }

    #[test]
    fn online_calibration_gate() {
        assert!(!gate_open(Some(0.19), 4, 4));
        assert!(gate_open(Some(GATE_MIN_SPEED_MPS), 4, 4));
        assert!(!gate_open(Some(0.21), 3, 4));
        assert!(!gate_open(None, 4, 4));
    }

    /// A window without the secondary camera keeps its estimate; a gated
    /// solve changes nothing.
    #[test]
    fn the_carried_estimate_keeps_cameras_a_window_did_not_see() {
        let config = rotation_and_focal();
        let rig = Layout::online(&config, 2);
        let solved = Calibration {
            values: (0..rig.len).map(|c| 1e-3 * (c as f64 + 1.0)).collect(),
        };
        let state = OnlineCalibrationState::default().advanced(&config, &rig, &solved, false);
        assert_eq!(state.start(&rig), solved);
        assert_eq!(state.solves(), 1);

        let primary = Layout::online(&config, 1);
        let mut primary_solve = state.start(&primary);
        primary_solve.values[0] = 0.5;
        let next = state.advanced(&config, &primary, &primary_solve, false);
        let mut expected = solved.clone();
        expected.values[0] = 0.5;
        assert_eq!(next.start(&rig), expected);
        assert_eq!(next.advanced(&config, &primary, &solved, true), next);
    }

    /// After a config change the states a window did not solve start again
    /// from the factory value.
    #[test]
    fn a_changed_config_restarts_from_the_factory_value() {
        let config = rotation_and_focal();
        let rig = Layout::online(&config, 2);
        let solved = Calibration {
            values: vec![0.1; rig.len],
        };
        let state = OnlineCalibrationState::default().advanced(&config, &rig, &solved, false);
        let other = OnlineCalibrationConfig {
            camera_focal: None,
            ..config
        };
        let primary = Layout::online(&other, 1);
        let next = state.advanced(&other, &primary, &state.start(&primary), false);
        let carried = next.start(&Layout::online(&other, 2));
        assert_eq!(carried.values, [0.1, 0.1, 0.1, 0.0, 0.0, 0.0]);
    }
}
