//! The `[offline_ba]` lines of an offline solve.

use std::fmt;

use kornia_sensors::imu::ImuBias;

use super::problem::State;
use super::reduced::Pattern;
use super::{CostTerms, OfflineBaReport, OfflineStop};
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
    /// The size of the reduced system the solve runs on.
    pub(super) fn record_pattern(&mut self, pattern: &Pattern) {
        self.nnz_reduced = pattern.nnz();
        self.nnz_factor = pattern.nnz_factor();
        self.covisible_median = pattern.covisible_median();
    }

    /// The accel and gyro bias spans of the solved keyframes; 0 without any.
    pub(super) fn record_bias_spans(&mut self, state: &State) {
        let span = |of: fn(&ImuBias) -> [f64; 3]| {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for kf in &state.keyframes {
                for (k, v) in of(&kf.bias).into_iter().enumerate() {
                    lo[k] = lo[k].min(v);
                    hi[k] = hi[k].max(v);
                }
            }
            (0..3)
                .map(|k| hi[k] - lo[k])
                .filter(|d| d.is_finite())
                .fold(0.0, f64::max)
        };
        self.accel_bias_span = span(|b| b.accel.to_array());
        self.gyro_bias_span = span(|b| b.gyro.to_array());
    }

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

/// `values` formatted by `format`, comma-separated.
fn joined<T>(values: &[T], format: impl Fn(&T) -> String) -> String {
    values.iter().map(format).collect::<Vec<_>>().join(",")
}

fn fixed4(v: &f64) -> String {
    format!("{v:.4}")
}

impl fmt::Display for CostTerms {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "visual_inlier={:.6e} visual_outlier={:.6e} inertial={:.6e} priors={:.6e} gauge={:.6e}",
            self.visual_inlier, self.visual_outlier, self.inertial, self.priors, self.gauge
        )?;
        if self.revisit != 0.0 {
            write!(f, " revisit={:.6e}", self.revisit)?;
        }
        Ok(())
    }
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
        for (k, r) in self.later_rounds.iter().enumerate() {
            write!(
                f,
                "[offline_ba] round={} after_iteration={} readmitted={} dropped_outlier={} cost_before={:.6e} cost_after={:.6e}",
                k + 2,
                r.after_iteration,
                r.readmitted,
                r.dropped_outlier,
                r.cost_before,
                r.cost_after
            )?;
            if let Some(sigma) = r.noise_px {
                write!(f, " noise_px={sigma:.4}")?;
            }
            writeln!(f)?;
        }
        if self.dropped_ill_conditioned > 0 {
            writeln!(
                f,
                "[offline_ba] dropped_ill_conditioned={}",
                self.dropped_ill_conditioned
            )?;
        }
        writeln!(
            f,
            "[offline_ba] iter_ms={}",
            joined(&self.iteration_ms, fixed4)
        )?;
        let p = &self.phase_ms;
        writeln!(
            f,
            "[offline_ba] phase_ms assemble={:.0} factor={:.0} back_substitution={:.0} integrate={:.0} cost={:.0}",
            p.assemble, p.factor, p.back_substitution, p.integrate, p.cost
        )?;
        writeln!(f, "[offline_ba] terms0 {}", self.initial_terms)?;
        writeln!(f, "[offline_ba] terms {}", self.final_terms)?;
        if self.revisit_edges > 0 {
            for (at, stats) in [("revisit0", &self.revisit0), ("revisit", &self.revisit)] {
                writeln!(
                    f,
                    "[offline_ba] {at} edges={} rot_deg_med={:.4} rot_deg_p90={:.4} trans_m_med={:.4} trans_m_p90={:.4} downweighted={}",
                    self.revisit_edges,
                    stats.rot_deg_median,
                    stats.rot_deg_p90,
                    stats.trans_m_median,
                    stats.trans_m_p90,
                    stats.downweighted
                )?;
            }
        }
        writeln!(
            f,
            "[offline_ba] dropped_per_it={} accepted_lambda={} trials_per_it={}",
            joined(&self.dropped_per_iteration, usize::to_string),
            joined(&self.accepted_lambdas, |l| format!("{l:.0e}")),
            joined(&self.trials_per_iteration, usize::to_string)
        )?;
        writeln!(
            f,
            "[offline_ba] imu_rot_whitened0={:.4} imu_rot_whitened={:.4} imu_reintegrated={}",
            self.imu_rot_whitened0, self.imu_rot_whitened, self.imu_reintegrated
        )?;
        writeln!(
            f,
            "[offline_ba] accel_bias_span={:.4e} gyro_bias_span={:.4e}",
            self.accel_bias_span, self.gyro_bias_span
        )?;
        for p in &self.probes {
            writeln!(
                f,
                "[offline_ba] probe it={} lambda={:.0e} factorised={} model={:.4e} actual={:.4e} pos_rms_m={:.4e} pos_max_m={:.4e} rot_rms_deg={:.4e}",
                p.iteration,
                p.lambda,
                p.factorised,
                p.model_decrease,
                p.actual_decrease,
                p.step.position_rms_m,
                p.step.position_max_m,
                p.step.rotation_rms_deg
            )?;
        }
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
                joined(&scale, fixed4),
                joined(&shear, fixed4)
            )?;
        }
        Ok(())
    }
}
