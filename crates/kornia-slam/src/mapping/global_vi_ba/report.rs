//! The `[offline_ba]` lines of an offline solve.

use std::fmt;

use super::{OfflineBaReport, OfflineStop};
use crate::mapping::ba::calibration_states::{Calibration, Layout};

impl OfflineStop {
    /// The `stop=` token of the `[offline_ba]` line.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::Converged => "converged",
            Self::NoDescent => "no_descent",
            Self::IterationCap => "iteration_cap",
            Self::FactorisationFailed => "factorisation_failed",
        }
    }
}

impl OfflineBaReport {
    /// The solved calibration states in the report's units; empty for a
    /// state that was off.
    pub(super) fn record_calibration(&mut self, layout: &Layout, calibration: &Calibration) {
        let per_slice = |column: &dyn Fn(usize, usize) -> Option<usize>,
                         value: &dyn Fn(usize) -> f64| {
            (0..layout.cameras())
                .map(|camera| {
                    (0..layout.slices())
                        .filter_map(|slice| column(camera, slice))
                        .map(value)
                        .collect::<Vec<_>>()
                })
                .filter(|slices| !slices.is_empty())
                .collect()
        };
        self.camera_rotation_deg = per_slice(&|c, s| layout.rotation_at(c, s), &|at| {
            calibration.vec3(at).length().to_degrees()
        });
        self.camera_focal_pct = per_slice(&|c, s| layout.focal_at(c, s), &|at| {
            calibration.values[at] * 100.0
        });
        if layout.gyro().is_some() {
            let gyro = calibration.gyro(layout);
            self.gyro_scale_pct = Some(gyro.scale.to_array().map(|s| s * 100.0));
            self.gyro_shear_mrad = Some(gyro.shear.to_array().map(|s| s * 1e3));
        }
    }
}

fn joined(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.4}"))
        .collect::<Vec<_>>()
        .join(",")
}

impl fmt::Display for OfflineBaReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "[offline_ba] keyframes={} iterations={} cost0={:.6e} cost={:.6e} dropped_outlier={} dropped_tight={} observations={} accepted={} stop={}",
            self.keyframes,
            self.iterations,
            self.initial_cost,
            self.final_cost,
            self.dropped_outlier,
            self.dropped_tight_outlier,
            self.observations,
            self.accepted_steps,
            self.stop.as_str()
        )?;
        writeln!(
            f,
            "[offline_ba] components={} covis_median={} nnz_m={} nnz_l={}",
            self.components, self.covisible_median, self.nnz_reduced, self.nnz_factor
        )?;
        writeln!(f, "[offline_ba] iter_ms={}", joined(&self.iteration_ms))?;
        writeln!(
            f,
            "[offline_ba] imu_rot_whitened0={:.4} imu_rot_whitened={:.4} imu_reintegrated={}",
            self.imu_rot_whitened0, self.imu_rot_whitened, self.imu_reintegrated
        )?;
        for (camera, slices) in self.camera_rotation_deg.iter().enumerate() {
            for (slice, deg) in slices.iter().enumerate() {
                writeln!(f, "[offline_ba] cam{camera} slice{slice} rot_deg={deg:.4}")?;
            }
        }
        for (camera, slices) in self.camera_focal_pct.iter().enumerate() {
            for (slice, pct) in slices.iter().enumerate() {
                writeln!(
                    f,
                    "[offline_ba] cam{camera} slice{slice} focal_pct={pct:.4}"
                )?;
            }
        }
        if let (Some(scale), Some(shear)) = (self.gyro_scale_pct, self.gyro_shear_mrad) {
            writeln!(
                f,
                "[offline_ba] gyro_scale_pct={} gyro_shear_mrad={}",
                joined(&scale),
                joined(&shear)
            )?;
        }
        Ok(())
    }
}
