//! IMU edges of the offline solve: one per consecutive keyframe pair of a
//! segment, preintegrated from the raw stream (ORB-SLAM3 `FullInertialBA`,
//! `Optimizer.cc:532-563`: `EdgeInertial` plus the bias random walk). No
//! edge crosses a re-seed: the new seed's world is not tied to the old one.
//! A segment that never initialised the IMU gets none (ORB-SLAM3 runs
//! `FullInertialBA` only on an `isImuInitialized()` map): its world is
//! neither gravity-aligned nor metric.

use kornia_algebra::{Mat15F64, Vec3F64, Vec15F64};
use kornia_factors::inertial::NavState;
use kornia_factors::inertial::preintegration::{
    information, residual_and_jacobians, weight_and_cost,
};
use kornia_sensors::imu::{ImuBias, ImuMeasurement, PreintegratedImu};

use super::problem::{Problem, State};
use crate::mapping::ba::REPROPAGATE_BIAS_THRESHOLD;
use crate::mapping::ba::calibration_states::{
    GYRO_STEP, GyroIntrinsics, Layout, corrected_samples,
};

/// VINS-Fusion builds no IMU factor over more than 10 s (`estimator.cpp:1057-1058`).
const MAX_EDGE_GAP_SEC: f64 = 10.0;

#[derive(Debug, Clone, Copy)]
pub(super) struct ImuEdge {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) t0: f64,
    pub(super) t1: f64,
}

/// The edges of `problem`: consecutive keyframes of one IMU-initialised
/// segment, at most 10 s apart, with at least two samples between them, and
/// no online chain restart (a relocalization jump) between them.
pub(super) fn build_edges(problem: &Problem) -> Vec<ImuEdge> {
    let pairs = problem
        .timestamps
        .windows(2)
        .zip(problem.segments.windows(2));
    pairs
        .enumerate()
        .filter_map(|(from, (t, segment))| {
            let (t0, t1) = (t[0], t[1]);
            let samples = problem.imu.partition_point(|s| s.t <= t1)
                - problem.imu.partition_point(|s| s.t < t0);
            let initialized = problem.imu_initialized.get(from) == Some(&true);
            let restarted = problem.imu_chain_start.get(from + 1) == Some(&true);
            (segment[0] == segment[1]
                && initialized
                && !restarted
                && t1 - t0 <= MAX_EDGE_GAP_SEC
                && samples >= 2)
                .then_some(ImuEdge {
                    from,
                    to: from + 1,
                    t0,
                    t1,
                })
        })
        .collect()
}

/// One edge linearized at a state.
pub(super) struct ImuLinearization {
    pub(super) residual: Vec15F64,
    pub(super) j_from: Mat15F64,
    pub(super) j_to: Mat15F64,
    pub(super) omega: Mat15F64,
    /// The residual's derivative along each gyro calibration column.
    pub(super) j_calibration: Vec<(usize, Vec15F64)>,
}

/// How the edges are integrated.
pub(super) struct ImuModel<'p, 'a> {
    problem: &'p Problem<'a>,
    reintegrate: bool,
}

impl<'p, 'a> ImuModel<'p, 'a> {
    pub(super) fn new(problem: &'p Problem<'a>, layout: &Layout) -> Self {
        Self {
            problem,
            reintegrate: layout.reintegrates(),
        }
    }

    /// Whether each state gets its own integrations, or the start's are kept
    /// and corrected to first order in the bias (`FullInertialBA` after
    /// `SetNewBias`, `Optimizer.cc:491`). With any calibration state on they
    /// are re-integrated (ORB-SLAM3 `Preintegrated::Reintegrate`).
    pub(super) fn reintegrates(&self) -> bool {
        self.reintegrate
    }

    /// `edge` integrated from the raw stream at `bias` with the gyro
    /// correction, each sample held over the interval before it.
    fn integrate(&self, edge: &ImuEdge, bias: ImuBias, gyro: &GyroIntrinsics) -> PreintegratedImu {
        let samples = &self.problem.imu;
        let lo = samples.partition_point(|s| s.t < edge.t0);
        let hi = samples.partition_point(|s| s.t <= edge.t1).max(lo);
        let raw: Vec<ImuMeasurement> = samples
            .get(lo..hi)
            .unwrap_or_default()
            .iter()
            .map(|s| ImuMeasurement {
                timestamp: s.t,
                gyro: Vec3F64::from_array(s.gyro),
                accel: Vec3F64::from_array(s.accel),
            })
            .collect();
        PreintegratedImu::from_measurements(
            bias,
            self.problem.noise,
            &corrected_samples(&raw, gyro),
            edge.t0,
            edge.t1,
        )
    }

    /// Every edge integrated at `state`'s biases and calibration.
    pub(super) fn integrate_all(
        &self,
        edges: &[ImuEdge],
        state: &State,
        layout: &Layout,
    ) -> Vec<PreintegratedImu> {
        let gyro = state.calibration.gyro(layout);
        edges
            .iter()
            .map(|edge| self.integrate(edge, state.keyframes[edge.from].bias, &gyro))
            .collect()
    }

    /// `pims` with every edge whose from-keyframe bias at `state` left the
    /// first-order range of its integration bias re-integrated, and how many;
    /// `None` when none did. Only without a calibration state: the gyro
    /// correction is then the identity.
    pub(super) fn refreshed(
        &self,
        edges: &[ImuEdge],
        pims: &[PreintegratedImu],
        state: &State,
    ) -> Option<(Vec<PreintegratedImu>, usize)> {
        let moved = |edge: &ImuEdge, pim: &PreintegratedImu| {
            let bias = state.keyframes[edge.from].bias;
            (bias.gyro - pim.bias.gyro).length() > REPROPAGATE_BIAS_THRESHOLD
                || (bias.accel - pim.bias.accel).length() > REPROPAGATE_BIAS_THRESHOLD
        };
        if !edges.iter().zip(pims).any(|(e, p)| moved(e, p)) {
            return None;
        }
        let mut count = 0;
        let refreshed = edges
            .iter()
            .zip(pims)
            .map(|(edge, pim)| {
                if moved(edge, pim) {
                    count += 1;
                    self.integrate(
                        edge,
                        state.keyframes[edge.from].bias,
                        &GyroIntrinsics::IDENTITY,
                    )
                } else {
                    pim.clone()
                }
            })
            .collect();
        Some((refreshed, count))
    }

    fn residual(
        &self,
        edge: &ImuEdge,
        pim: &PreintegratedImu,
        state: &State,
    ) -> (Vec15F64, Mat15F64, Mat15F64) {
        let nav = |k: usize| {
            let kf = &state.keyframes[k];
            NavState {
                pose_cw: &kf.pose_bw,
                velocity: kf.velocity,
                bias: kf.bias,
            }
        };
        // `T_bw` is the state, so no extrinsic enters the residual.
        residual_and_jacobians(
            nav(edge.from),
            nav(edge.to),
            pim,
            &self.problem.gravity,
            None,
        )
    }

    pub(super) fn cost(&self, edge: &ImuEdge, pim: &PreintegratedImu, state: &State) -> f64 {
        let (residual, _, _) = self.residual(edge, pim, state);
        // A zero threshold is no kernel.
        weight_and_cost(&residual, &information(pim, 1.0).omega, 0.0).1
    }

    pub(super) fn linearize(
        &self,
        edge: &ImuEdge,
        pim: &PreintegratedImu,
        state: &State,
        layout: &Layout,
    ) -> ImuLinearization {
        let (residual, j_from, j_to) = self.residual(edge, pim, state);
        ImuLinearization {
            residual,
            j_from,
            j_to,
            omega: information(pim, 1.0).omega,
            j_calibration: self.calibration_jacobian(edge, state, layout),
        }
    }

    /// Central differences of the re-integrated residual along the gyro
    /// columns; an analytic `∂Δ/∂S` would have to enter
    /// `PreintegratedImu::integrate`, every online user's hot path.
    fn calibration_jacobian(
        &self,
        edge: &ImuEdge,
        state: &State,
        layout: &Layout,
    ) -> Vec<(usize, Vec15F64)> {
        let Some(first) = layout.gyro() else {
            return Vec::new();
        };
        (first..first + 6)
            .map(|column| {
                let at = |step: f64| {
                    let mut calibration = state.calibration.clone();
                    calibration.values[column] += step;
                    let gyro = calibration.gyro(layout);
                    let pim = self.integrate(edge, state.keyframes[edge.from].bias, &gyro);
                    self.residual(edge, &pim, state).0
                };
                (column, (at(GYRO_STEP) - at(-GYRO_STEP)) / (2.0 * GYRO_STEP))
            })
            .collect()
    }

    /// Mean whitened rotation residual `√(r_Rᵀ Σ_RR⁻¹ r_R)` over the edges;
    /// NaN without one.
    pub(super) fn mean_rotation_whitened(
        &self,
        edges: &[ImuEdge],
        pims: &[PreintegratedImu],
        state: &State,
    ) -> f64 {
        let values: Vec<f64> = edges
            .iter()
            .zip(pims)
            .filter_map(|(edge, pim)| {
                let residual = self.residual(edge, pim, state).0;
                let r = residual.fixed_rows::<3>(0).into_owned();
                let rotation_information = pim
                    .covariance
                    .fixed_view::<3, 3>(0, 0)
                    .into_owned()
                    .try_inverse()?;
                Some(r.dot(&(rotation_information * r)).max(0.0).sqrt())
            })
            .collect();
        if values.is_empty() {
            f64::NAN
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    }
}
