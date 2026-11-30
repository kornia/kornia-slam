//! Offline global visual-inertial BA over a recorded session
//! ([`super::session::SessionDump`]), with optional calibration states:
//! per-camera rotation and focal drift, and gyro intrinsics. Problem shape
//! after ORB-SLAM3's `FullInertialBA` (`Optimizer.cc:392-811`); landmarks
//! are eliminated by the Schur complement and the reduced system is a faer
//! sparse Cholesky in f64. Every faer call runs on `Par::Seq`, passed
//! explicitly, so the result depends on the dump alone and faer's global
//! parallelism is never touched.

mod gauge;
mod imu_edges;
mod problem;
mod reduced;
mod report;
#[cfg(test)]
mod synthetic_walk;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::time::Instant;

use kornia_3d::pose::Pose3d;
use kornia_sensors::imu::PreintegratedImu;

use super::ba::calibration_states::{Layout, PriorRow, offline_prior_rows};
use super::ba::online_calibration::{FocalSlicePrior, GyroIntrinsicsPrior, RotationSlicePrior};
use super::ba::visual_information::VisualInformation;
use super::session::SessionDump;
use crate::system::ConfigError;
use gauge::GaugeAnchor;
use imu_edges::{ImuEdge, ImuModel, build_edges};
use problem::{Problem, State, check_dimensions, check_session};
use reduced::{Linearization, Pattern};

/// Levenberg-Marquardt damping: start, bounds and factor.
const LAMBDA_START: f64 = 1e-3;
const LAMBDA_MIN: f64 = 1e-9;
const LAMBDA_MAX: f64 = 1e10;
const LAMBDA_FACTOR: f64 = 10.0;

/// Keyframes one offline solve takes: 150 000 state columns.
pub const MAX_KEYFRAMES: usize = 10_000;
/// Entries of any dense calibration block, and nonzeros of the reduced
/// system and of its factor: 2^25 f64 values are 256 MB.
pub const MAX_SYSTEM_ENTRIES: usize = 1 << 25;

/// The offline pass's settings: the run file's `offline_ba` section. Only the
/// `offline-ba` subcommand uses them, but they are validated with the run
/// file, so an invalid section refuses an online run of that file too. Every
/// calibration state is off by default.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct OfflineBaConfig {
    /// LM iteration cap; `0` writes the start back out.
    pub max_iterations: usize,
    /// Stop once an accepted step lowers the cost by less than this fraction.
    pub relative_cost_tolerance: f64,
    /// Observations above this reprojection error (px) are dropped.
    pub outlier_px: f64,
    /// The tighter threshold (px) used from `tighten_from_iteration` on.
    pub tight_outlier_px: f64,
    /// First LM iteration (1-based) of the tight stage; a smaller
    /// `max_iterations` runs it on the last iteration.
    pub tighten_from_iteration: usize,
    /// Landmark damping floor, a fraction of its largest Hessian diagonal entry.
    pub landmark_damping_floor: f64,
    pub calibration: OfflineCalibrationConfig,
}

impl Default for OfflineBaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 60,
            relative_cost_tolerance: 1e-7,
            outlier_px: 10.0,
            tight_outlier_px: 3.0,
            tighten_from_iteration: 8,
            landmark_damping_floor: 0.01,
            calibration: OfflineCalibrationConfig::default(),
        }
    }
}

/// Calibration states the offline solve estimates; each is off when `None`.
/// The camera states are per time slice: `value_*` priors each slice to the
/// factory value, `step_*` the change between consecutive slices.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct OfflineCalibrationConfig {
    /// Equal time slices the recording is cut into for the camera states.
    pub time_slices: usize,
    /// Per camera, the rotation of its extrinsic to the body.
    pub camera_rotation: Option<RotationSlicePrior>,
    /// Per camera, the focal scale relative to the factory focal.
    pub camera_focal: Option<FocalSlicePrior>,
    /// The symmetric gyro correction `ω ← (I + S) ω`, one for the recording.
    pub gyro_intrinsics: Option<GyroIntrinsicsPrior>,
}

impl Default for OfflineCalibrationConfig {
    fn default() -> Self {
        Self {
            time_slices: 8,
            camera_rotation: None,
            camera_focal: None,
            gyro_intrinsics: None,
        }
    }
}

/// Counters of one offline solve, printed as `[offline_ba]` lines.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct OfflineBaReport {
    /// Keyframes in the solve (those the dump stamped).
    pub keyframes: usize,
    /// Visual observations in the problem, before any outlier drop.
    pub observations: usize,
    /// Index of the last LM iteration that accepted a step.
    pub iterations: usize,
    pub accepted_steps: usize,
    pub stop: OfflineStop,
    pub initial_cost: f64,
    pub final_cost: f64,
    /// Observations dropped at `outlier_px`, and at `tight_outlier_px`.
    pub dropped_outlier: usize,
    pub dropped_tight_outlier: usize,
    /// Connected components: keyframes joined by an IMU edge or a landmark.
    pub components: usize,
    pub covisible_median: usize,
    pub nnz_reduced: usize,
    pub nnz_factor: usize,
    /// Wall time of each LM iteration, damping trials included (ms).
    pub iteration_ms: Vec<f64>,
    /// Mean whitened IMU rotation residual at the start and the end.
    pub imu_rot_whitened0: f64,
    pub imu_rot_whitened: f64,
    /// IMU edges re-integrated after an accepted step moved their bias past
    /// the first-order range.
    pub imu_reintegrated: usize,
    /// The cost after each accepted step.
    pub accepted_costs: Vec<f64>,
    /// Per camera, per slice: rotation offset (°) and focal scale (%).
    pub camera_rotation_deg: Vec<Vec<f64>>,
    pub camera_focal_pct: Vec<Vec<f64>>,
    pub gyro_scale_pct: Option<[f64; 3]>,
    /// Shear xy, xz, yz (mrad).
    pub gyro_shear_mrad: Option<[f64; 3]>,
}

/// Why the offline LM loop ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum OfflineStop {
    /// No solve: `max_iterations` is 0 or the session has no stamped keyframe.
    #[default]
    NotRun,
    /// An accepted step after the tight stage lowered the cost by less than
    /// `relative_cost_tolerance`.
    Converged,
    /// After the tight stage, no damping gave a step that lowered the cost.
    NoDescent,
    /// `max_iterations` ran out.
    IterationCap,
    /// The reduced system failed to factorise after the first iteration.
    FactorisationFailed,
}

/// What one offline solve returns: a pose per dump keyframe and the
/// solve's counters.
#[derive(Debug)]
pub struct OfflineBaResult {
    /// Per dump keyframe, in dump order: the solved `T_bw` (world to body),
    /// or the dumped start for a keyframe left out of the solve.
    pub body_poses: Vec<Pose3d>,
    pub report: OfflineBaReport,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OfflineBaError {
    #[error("session dump version {0} is not the version this build reads")]
    VersionMismatch(u32),
    #[error("the session holds fewer than two IMU samples")]
    NoImu,
    #[error("the session's rig has no camera-to-IMU extrinsic, which every IMU edge reads")]
    NoImuExtrinsic,
    #[error("the session's {0} is invalid")]
    InvalidSession(&'static str),
    #[error(
        "keyframe {keyframe}: observation names {what} {index}, which the session does not hold"
    )]
    IndexOutOfRange {
        keyframe: u64,
        what: &'static str,
        index: u64,
    },
    #[error("the session's {what} ({count}) exceeds the offline limit of {max}")]
    TooLarge {
        what: &'static str,
        count: usize,
        max: usize,
    },
    #[error("reduced-system Cholesky failed: {0}")]
    CholeskyFailed(String),
    #[error(transparent)]
    InvalidConfig(#[from] ConfigError),
}

/// Solves one global VI-BA over `session`, weighting each observation by its
/// octave's pixel sigma (`visual`) and its stereo depth as the local VI-BA
/// does. A keyframe the dump could not stamp is left out of the solve.
pub fn offline_visual_inertial_ba(
    session: &SessionDump,
    visual: VisualInformation,
    config: &OfflineBaConfig,
) -> Result<OfflineBaResult, OfflineBaError> {
    config.validate()?;
    check_session(session)?;
    let layout = Layout::offline(&config.calibration, session.rig.cameras.len());
    check_dimensions(session.keyframes.len(), &layout)?;
    let (problem, start) = Problem::new(session, visual, &layout)?;
    let edges = build_edges(&problem);
    let imu = ImuModel::new(&problem, &layout);
    let mut report = OfflineBaReport {
        keyframes: start.keyframes.len(),
        observations: problem.observations.len(),
        ..OfflineBaReport::default()
    };
    let solves = config.max_iterations > 0 && !start.keyframes.is_empty();
    if solves {
        report.dropped_outlier = problem.drop_outliers(&start, &layout, config.outlier_px);
    }
    let imu_pairs: Vec<(usize, usize)> = edges.iter().map(|e| (e.from, e.to)).collect();
    let observers = problem.observers();
    let gauge = problem.gauge_anchors(&imu_pairs, &observers, &start);
    report.components = gauge.len();

    let solve = Solve {
        problem: &problem,
        imu: &imu,
        layout: &layout,
        edges: &edges,
        imu_pairs: &imu_pairs,
        gauge: RefCell::new(gauge),
        config,
    };
    let pims = imu.integrate_all(&edges, &start, &layout);
    report.imu_rot_whitened0 = imu.mean_rotation_whitened(&edges, &pims, &start);
    report.initial_cost = solve.cost(&start, &pims);
    report.final_cost = report.initial_cost;
    let (state, pims) = if solves {
        let pattern = Pattern::new(start.keyframes.len(), &imu_pairs, &observers)?;
        report.nnz_reduced = pattern.nnz();
        report.nnz_factor = pattern.nnz_factor();
        report.covisible_median = pattern.covisible_median();
        solve.run(&pattern, start, pims, &mut report)?
    } else {
        (start, pims)
    };
    report.imu_rot_whitened = imu.mean_rotation_whitened(&edges, &pims, &state);
    report.record_calibration(&layout, &state.calibration);
    Ok(OfflineBaResult {
        body_poses: problem.dump_body_poses(session, &state),
        report,
    })
}

/// What one solve reads; only the gauge changes, when an outlier stage
/// splits a component.
struct Solve<'s, 'a> {
    problem: &'s Problem<'a>,
    imu: &'s ImuModel<'s, 'a>,
    layout: &'s Layout,
    edges: &'s [ImuEdge],
    imu_pairs: &'s [(usize, usize)],
    gauge: RefCell<Vec<GaugeAnchor>>,
    config: &'s OfflineBaConfig,
}

/// An accepted step: the new state, its integrations when they changed
/// (every state's own with a calibration state, else the edges whose bias
/// left the first-order range, re-integrated), its cost, and how many edges
/// were re-integrated for the bias.
type Accepted = (State, Option<Vec<PreintegratedImu>>, f64, usize);

impl Solve<'_, '_> {
    fn priors(&self, state: &State) -> Vec<PriorRow> {
        offline_prior_rows(self.layout, &self.config.calibration, &state.calibration)
    }

    fn cost(&self, state: &State, pims: &[PreintegratedImu]) -> f64 {
        let visual: f64 = (0..self.problem.observations.len())
            .filter(|&o| self.problem.is_active(o))
            .map(|o| self.problem.observation_cost(o, state, self.layout))
            .sum();
        let inertial: f64 = self
            .edges
            .iter()
            .zip(pims)
            .map(|(edge, pim)| self.imu.cost(edge, pim, state))
            .sum();
        let priors: f64 = self
            .priors(state)
            .iter()
            .map(|row| 0.5 * row.residual * row.residual)
            .sum();
        visual + inertial + priors + self.problem.gauge_cost(&self.gauge.borrow(), state)
    }

    /// Drops the observations past `tight_outlier_px` at `state`; when any
    /// went, rebuilds the gauge (a dropped link can split a component, which
    /// would then have no anchor) and recomputes `cost`.
    fn tighten(
        &self,
        state: &State,
        pims: &[PreintegratedImu],
        cost: &mut f64,
        report: &mut OfflineBaReport,
    ) {
        let dropped = self
            .problem
            .drop_outliers(state, self.layout, self.config.tight_outlier_px);
        if dropped > 0 {
            report.dropped_tight_outlier += dropped;
            let observers = self.problem.observers();
            let gauge = self
                .problem
                .gauge_anchors(self.imu_pairs, &observers, state);
            report.components = gauge.len();
            *self.gauge.borrow_mut() = gauge;
            *cost = self.cost(state, pims);
        }
    }

    /// Levenberg-Marquardt from `state`: observations past `outlier_px` were
    /// dropped before, those past `tight_outlier_px` go from
    /// `tighten_from_iteration` on (visloc's two stages), or from the last
    /// iteration, or once the solve stops before then: the tight stage
    /// always runs.
    fn run(
        &self,
        pattern: &Pattern,
        mut state: State,
        mut pims: Vec<PreintegratedImu>,
        report: &mut OfflineBaReport,
    ) -> Result<(State, Vec<PreintegratedImu>), OfflineBaError> {
        let config = self.config;
        let mut cost = report.initial_cost;
        let mut lambda = LAMBDA_START;
        let mut tightened = false;
        let mut stop = OfflineStop::IterationCap;
        for iteration in 1..=config.max_iterations {
            let started = Instant::now();
            // The last iteration at the latest, so every budget has a tight solve.
            if iteration >= config.tighten_from_iteration.min(config.max_iterations) {
                self.tighten(&state, &pims, &mut cost, report);
                tightened = true;
            }
            let step = self.iterate(pattern, &state, &pims, cost, &mut lambda);
            report
                .iteration_ms
                .push(started.elapsed().as_secs_f64() * 1e3);
            let (converged, reason) = match step {
                Ok(Some((candidate, candidate_pims, candidate_cost, refreshed))) => {
                    report.iterations = iteration;
                    report.accepted_steps += 1;
                    let decrease = (cost - candidate_cost) / cost.max(f64::MIN_POSITIVE);
                    state = candidate;
                    cost = candidate_cost;
                    report.imu_reintegrated += refreshed;
                    if let Some(candidate_pims) = candidate_pims {
                        pims = candidate_pims;
                    }
                    report.accepted_costs.push(cost);
                    (
                        decrease < config.relative_cost_tolerance,
                        OfflineStop::Converged,
                    )
                }
                Ok(None) => (true, OfflineStop::NoDescent),
                Err(error) if iteration == 1 => return Err(error),
                Err(_) => {
                    stop = OfflineStop::FactorisationFailed;
                    break;
                }
            };
            if converged {
                if tightened {
                    stop = reason;
                    break;
                }
                self.tighten(&state, &pims, &mut cost, report);
                tightened = true;
                lambda = LAMBDA_START;
            }
        }
        report.final_cost = cost;
        report.stop = stop;
        Ok((state, pims))
    }

    /// One LM iteration: linearize at `state`, then damp until a step lowers `cost`.
    fn iterate(
        &self,
        pattern: &Pattern,
        state: &State,
        pims: &[PreintegratedImu],
        cost: f64,
        lambda: &mut f64,
    ) -> Result<Option<Accepted>, OfflineBaError> {
        let imu: Vec<_> = self
            .edges
            .iter()
            .zip(pims)
            .map(|(edge, pim)| self.imu.linearize(edge, pim, state, self.layout))
            .collect();
        let priors = self.priors(state);
        let gauge = self.gauge.borrow();
        let linearization = Linearization {
            problem: self.problem,
            state,
            layout: self.layout,
            edges: self.edges,
            imu: &imu,
            gauge: &gauge,
            priors: &priors,
            landmark_damping_floor: self.config.landmark_damping_floor,
        };
        self.damped_step(&linearization, pattern, pims, cost, lambda)
    }

    /// Raises the damping until a step lowers the cost; `Ok(None)` when none
    /// did, the error when no damping gave a system that factorised.
    fn damped_step(
        &self,
        linearization: &Linearization<'_>,
        pattern: &Pattern,
        pims: &[PreintegratedImu],
        cost: f64,
        lambda: &mut f64,
    ) -> Result<Option<Accepted>, OfflineBaError> {
        let mut factorised = false;
        let mut last_error = None;
        while *lambda <= LAMBDA_MAX {
            match linearization.assemble(pattern, *lambda).solve(pattern) {
                Ok((dx, dc)) => {
                    factorised = true;
                    let dl = linearization.landmark_steps(*lambda, &dx, &dc);
                    let candidate = linearization.state.retracted(&dx, &dl, &dc);
                    // A mirrored focal (`1 + s <= 0`) can still lower the cost.
                    if !candidate.calibration.is_admissible(self.layout) {
                        *lambda *= LAMBDA_FACTOR;
                        continue;
                    }
                    // The trial is judged on the edges it would be accepted
                    // with, so the descent test and `decrease` read one objective.
                    let (candidate_pims, refreshed) = if self.imu.reintegrates() {
                        let all = self.imu.integrate_all(self.edges, &candidate, self.layout);
                        (Some(all), 0)
                    } else {
                        self.imu
                            .refreshed(self.edges, pims, &candidate)
                            .map_or((None, 0), |(pims, n)| (Some(pims), n))
                    };
                    let candidate_cost =
                        self.cost(&candidate, candidate_pims.as_deref().unwrap_or(pims));
                    // A NaN cost is refused too.
                    if candidate_cost < cost {
                        *lambda = (*lambda / LAMBDA_FACTOR).max(LAMBDA_MIN);
                        return Ok(Some((candidate, candidate_pims, candidate_cost, refreshed)));
                    }
                }
                Err(error) => last_error = Some(error),
            }
            *lambda *= LAMBDA_FACTOR;
        }
        match (factorised, last_error) {
            (false, Some(error)) => Err(error),
            _ => Ok(None),
        }
    }
}
