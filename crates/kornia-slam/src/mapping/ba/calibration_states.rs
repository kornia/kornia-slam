//! Calibration states of the online local VI-BA, each block present only
//! when its knob is on: per camera an IMU-camera rotation offset and a focal
//! scale (visloc's drift states), and the symmetric gyro correction. OpenVINS
//! keeps one flag per state (`StateOptions.h:47-56`); so does this layout.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{SO3F64, Vec3F64};
use kornia_sensors::imu::ImuMeasurement;

use crate::mapping::ba::online_calibration::OnlineCalibrationConfig;

/// Central-difference step of the gyro-intrinsics columns.
pub(super) const GYRO_STEP: f64 = 1e-6;
/// Central-difference step of the primary camera's rotation columns, which
/// enter only the IMU residual.
pub(super) const ROTATION_STEP_RAD: f64 = 1e-6;

/// Symmetric gyro correction `ω ← (I + S) ω`: `scale` on the diagonal of `S`,
/// `shear` its off-diagonal entries (xy, xz, yz). Unitless.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GyroIntrinsics {
    pub(crate) scale: Vec3F64,
    pub(crate) shear: Vec3F64,
}

impl GyroIntrinsics {
    /// No correction: `S = 0`.
    pub(crate) const IDENTITY: Self = Self {
        scale: Vec3F64::ZERO,
        shear: Vec3F64::ZERO,
    };

    /// The corrected reading `(I + S) · gyro`, rad/s.
    pub(crate) fn apply(&self, gyro: Vec3F64) -> Vec3F64 {
        let (s, k) = (self.scale, self.shear);
        Vec3F64::new(
            (1.0 + s.x) * gyro.x + k.x * gyro.y + k.y * gyro.z,
            k.x * gyro.x + (1.0 + s.y) * gyro.y + k.z * gyro.z,
            k.y * gyro.x + k.z * gyro.y + (1.0 + s.z) * gyro.z,
        )
    }
}

/// Column of every calibration state in the border of the reduced system:
/// one slice per camera.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Layout {
    cameras: usize,
    rotation: Option<usize>,
    focal: Option<usize>,
    gyro: Option<usize>,
    pub(crate) len: usize,
}

impl Layout {
    /// Camera 0's rotation columns hold the offset of the IMU-camera
    /// extrinsic; camera `k ≥ 1`'s that of its extrinsic to camera 0.
    /// Columns in the order rotation, focal, gyro.
    pub(crate) fn online(config: &OnlineCalibrationConfig, cameras: usize) -> Self {
        let mut len = 0;
        let mut take = |on: bool, columns: usize| {
            on.then(|| {
                let at = len;
                len += columns;
                at
            })
        };
        let rotation = take(config.camera_rotation.is_some(), cameras * 3);
        let focal = take(config.camera_focal.is_some(), cameras);
        let gyro = take(config.gyro_intrinsics.is_some(), 6);
        Self {
            cameras,
            rotation,
            focal,
            gyro,
            len,
        }
    }

    pub(crate) fn cameras(&self) -> usize {
        self.cameras
    }

    /// First of the three rotation-offset columns of `camera`.
    pub(crate) fn rotation(&self, camera: usize) -> Option<usize> {
        self.rotation
            .filter(|_| camera < self.cameras)
            .map(|at| at + camera * 3)
    }

    pub(crate) fn focal(&self, camera: usize) -> Option<usize> {
        self.focal
            .filter(|_| camera < self.cameras)
            .map(|at| at + camera)
    }

    /// First of the six gyro columns: three scales, then shear xy, xz, yz.
    pub(crate) fn gyro(&self) -> Option<usize> {
        self.gyro
    }

    /// A focal state is on: a stereo depth, measured under the factory focal,
    /// is then no measurement of the calibrated camera (`f·B/d` reads
    /// `z / (1 + s)` under the focal `(1 + s) f`). The rotation offsets move
    /// no camera-0 depth: camera 0's is on the IMU side, and Stereo has no
    /// secondary camera.
    pub(crate) fn focal_states(&self) -> bool {
        self.focal.is_some()
    }

    /// The IMU edges are re-integrated from their raw samples only for the
    /// state that enters the preintegration, the gyro; the camera states keep
    /// the first-order bias correction.
    pub(crate) fn imu_reintegrates(&self) -> bool {
        self.gyro.is_some()
    }
}

/// Values of the calibration states, in [`Layout`] order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Calibration {
    pub(crate) values: Vec<f64>,
}

impl Calibration {
    pub(crate) fn zero(layout: &Layout) -> Self {
        Self {
            values: vec![0.0; layout.len],
        }
    }

    pub(crate) fn vec3(&self, column: usize) -> Vec3F64 {
        Vec3F64::new(
            self.values[column],
            self.values[column + 1],
            self.values[column + 2],
        )
    }

    pub(crate) fn gyro(&self, layout: &Layout) -> GyroIntrinsics {
        layout
            .gyro()
            .map_or(GyroIntrinsics::IDENTITY, |at| GyroIntrinsics {
                scale: self.vec3(at),
                shear: self.vec3(at + 3),
            })
    }

    /// Every value finite and every focal scale `1 + s` positive: at
    /// `1 + s <= 0` the image mirrors through the principal point.
    pub(crate) fn is_admissible(&self, layout: &Layout) -> bool {
        self.values.iter().all(|v| v.is_finite())
            && (0..layout.cameras)
                .filter_map(|camera| layout.focal(camera))
                .all(|at| 1.0 + self.values[at] > 0.0)
    }

    pub(crate) fn retracted(&self, step: &[f64]) -> Self {
        Self {
            values: self.values.iter().zip(step).map(|(v, d)| v + d).collect(),
        }
    }
}

/// One linear prior row: whitened residual `Σ coefficient · value` over its
/// terms (every calibration prior is linear in the states).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PriorRow {
    pub(crate) residual: f64,
    pub(crate) terms: Vec<(usize, f64)>,
}

/// The online priors: per camera state a value row to the factory value and
/// a step row to `previous`, the estimate the solve started from; the gyro
/// state a value row only. The step rows make the estimate an exponential
/// filter across solves, not a marginal: consecutive windows share data.
pub(crate) fn online_prior_rows(
    layout: &Layout,
    config: &OnlineCalibrationConfig,
    current: &Calibration,
    previous: &Calibration,
) -> Vec<PriorRow> {
    let v = &current.values;
    let mut rows = Vec::new();
    let mut per_camera = |column: &dyn Fn(usize) -> Option<usize>,
                          width: usize,
                          value_sigma: f64,
                          step_sigma: f64| {
        for at in (0..layout.cameras).filter_map(column) {
            for d in 0..width {
                let w = 1.0 / value_sigma;
                rows.push(PriorRow {
                    residual: w * v[at + d],
                    terms: vec![(at + d, w)],
                });
                // `previous` is a constant of this solve, so the row has one term.
                let w = 1.0 / step_sigma;
                rows.push(PriorRow {
                    residual: w * (v[at + d] - previous.values[at + d]),
                    terms: vec![(at + d, w)],
                });
            }
        }
    };
    if let Some(prior) = config.camera_rotation {
        per_camera(
            &|c| layout.rotation(c),
            3,
            prior.value_sigma_deg.to_radians(),
            prior.step_sigma_deg.to_radians(),
        );
    }
    if let Some(prior) = config.camera_focal {
        per_camera(&|c| layout.focal(c), 1, prior.value_sigma, prior.step_sigma);
    }
    if let (Some(prior), Some(at)) = (config.gyro_intrinsics, layout.gyro()) {
        let w = 1.0 / prior.sigma;
        rows.extend((0..6).map(|d| PriorRow {
            residual: w * v[at + d],
            terms: vec![(at + d, w)],
        }));
    }
    rows
}

/// `imu_t_bc · Exp(−θ)` (`X_body = T_bc · X_cam`): the IMU-camera extrinsic
/// with the primary camera's rotation offset `θ` applied about the camera
/// centre, so its translation is unchanged; `None` is the identity extrinsic.
/// The body pose is then `T_bw = imu_t_bc · Exp(−θ) · T_cw`, `T_cw` the
/// camera pose tracking estimates. At `θ = 0` the extrinsic as given, so the
/// solve reads what the plain solve reads.
pub(crate) fn imu_t_bc_with_offset(imu_t_bc: Option<&Pose3d>, theta: Vec3F64) -> Option<Pose3d> {
    if theta == Vec3F64::ZERO {
        return imu_t_bc.copied();
    }
    let offset = Pose3d::new(SO3F64::exp(theta * -1.0).matrix(), Vec3F64::ZERO);
    Some(imu_t_bc.unwrap_or(&Pose3d::IDENTITY).compose(&offset))
}

/// `samples` with the gyro correction applied to each reading.
pub(crate) fn corrected_samples(
    samples: &[ImuMeasurement],
    gyro: &GyroIntrinsics,
) -> Vec<ImuMeasurement> {
    samples
        .iter()
        .map(|s| ImuMeasurement {
            gyro: gyro.apply(s.gyro),
            ..*s
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::ba::online_calibration::{
        FocalSlicePrior, GyroIntrinsicsPrior, RotationSlicePrior,
    };

    fn all_states() -> OnlineCalibrationConfig {
        OnlineCalibrationConfig {
            camera_rotation: Some(RotationSlicePrior {
                step_sigma_deg: 0.05,
                value_sigma_deg: 1.0,
            }),
            camera_focal: Some(FocalSlicePrior {
                step_sigma: 5e-4,
                value_sigma: 0.01,
            }),
            gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 0.005 }),
        }
    }

    #[test]
    fn gyro_intrinsics_apply_the_symmetric_correction() {
        let gyro = Vec3F64::new(0.3, -0.7, 1.1);
        assert_eq!(GyroIntrinsics::IDENTITY.apply(gyro), gyro);
        let intrinsics = GyroIntrinsics {
            scale: Vec3F64::new(0.01, -0.02, 0.03),
            shear: Vec3F64::new(0.001, -0.002, 0.004),
        };
        let out = intrinsics.apply(gyro);
        let expected = Vec3F64::new(
            1.01 * 0.3 + 0.001 * -0.7 - 0.002 * 1.1,
            0.001 * 0.3 + 0.98 * -0.7 + 0.004 * 1.1,
            -0.002 * 0.3 + 0.004 * -0.7 + 1.03 * 1.1,
        );
        assert!((out - expected).length() < 1e-15, "{out:?} vs {expected:?}");
    }

    /// Rotation, focal, gyro, in that order; nothing for a state that is off
    /// or a camera the layout does not hold.
    #[test]
    fn the_layout_places_each_state_after_the_previous_one() {
        let layout = Layout::online(&all_states(), 2);
        assert_eq!(layout.len, 2 * 3 + 2 + 6);
        assert_eq!(layout.rotation(1), Some(3));
        assert_eq!(layout.focal(0), Some(6));
        assert_eq!(layout.focal(1), Some(7));
        assert_eq!(layout.gyro(), Some(8));
        assert_eq!(layout.rotation(2), None);
        let focal_only = Layout::online(
            &OnlineCalibrationConfig {
                camera_focal: all_states().camera_focal,
                ..OnlineCalibrationConfig::default()
            },
            2,
        );
        assert_eq!(focal_only.len, 2);
        assert_eq!(focal_only.rotation(0), None);
        assert_eq!(focal_only.focal(1), Some(1));
        assert_eq!(
            Layout::online(&OnlineCalibrationConfig::default(), 4).len,
            0
        );
    }

    /// Each camera state has a value row `value / value_sigma` and a step row
    /// `(value − previous) / step_sigma` on its column; the gyro a value row.
    #[test]
    fn online_prior_rows_are_value_and_step_rows() {
        let config = all_states();
        let layout = Layout::online(&config, 2);
        let current = Calibration {
            values: (0..layout.len).map(|c| 1e-3 * (c as f64 + 1.0)).collect(),
        };
        let previous = Calibration {
            values: (0..layout.len).map(|c| -2e-4 * c as f64).collect(),
        };
        let rows = online_prior_rows(&layout, &config, &current, &previous);
        let camera_columns = layout.gyro().unwrap();
        assert_eq!(rows.len(), 2 * camera_columns + 6);
        let sigmas = |c: usize| {
            if c < layout.focal(0).unwrap() {
                (1.0f64.to_radians(), 0.05f64.to_radians())
            } else {
                (0.01, 5e-4)
            }
        };
        for c in 0..camera_columns {
            let (value, step) = (&rows[2 * c], &rows[2 * c + 1]);
            let (value_sigma, step_sigma) = sigmas(c);
            let (w_value, w_step) = (1.0 / value_sigma, 1.0 / step_sigma);
            assert_eq!(value.terms, vec![(c, w_value)]);
            assert_eq!(value.residual, w_value * current.values[c]);
            assert_eq!(step.terms, vec![(c, w_step)]);
            assert_eq!(
                step.residual,
                w_step * (current.values[c] - previous.values[c])
            );
        }
        for (d, row) in rows[2 * camera_columns..].iter().enumerate() {
            let c = camera_columns + d;
            assert_eq!(row.terms, vec![(c, 1.0 / 0.005)]);
            assert_eq!(row.residual, 1.0 / 0.005 * current.values[c]);
        }
    }

    /// The offset turns the extrinsic about the camera centre; no offset
    /// leaves it as given.
    #[test]
    fn the_rotation_offset_keeps_the_extrinsic_translation() {
        let imu_t_bc = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.05)).matrix(),
            Vec3F64::new(0.02, -0.01, 0.03),
        );
        let theta = Vec3F64::new(0.01, 0.0, -0.02);
        let offset = imu_t_bc_with_offset(Some(&imu_t_bc), theta).unwrap();
        assert!((offset.translation - imu_t_bc.translation).length() < 1e-15);
        let turned = imu_t_bc.rotation * SO3F64::exp(theta * -1.0).matrix();
        let difference = offset.rotation - turned;
        for c in 0..3 {
            assert!(difference.col(c).length() < 1e-15);
        }
        assert!(imu_t_bc_with_offset(None, Vec3F64::ZERO).is_none());
        let unchanged = imu_t_bc_with_offset(Some(&imu_t_bc), Vec3F64::ZERO).unwrap();
        assert_eq!(unchanged.rotation, imu_t_bc.rotation);
        assert_eq!(unchanged.translation, imu_t_bc.translation);
    }
}
