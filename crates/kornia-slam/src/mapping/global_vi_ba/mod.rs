//! Offline global visual-inertial BA over a recorded session
//! ([`super::session::SessionDump`]), with optional calibration states:
//! per-camera rotation and focal drift, and gyro intrinsics. Problem shape
//! after ORB-SLAM3's `FullInertialBA` (`Optimizer.cc:392-811`); landmarks
//! are eliminated by the Schur complement and the reduced system is a faer
//! sparse Cholesky in f64. Every faer call runs on `Par::Seq`, passed
//! explicitly, so the result depends on the dump alone and faer's global
//! parallelism is never touched.

mod conditioning;
mod fisheye_focal;
mod gauge;
mod imu_edges;
mod problem;
mod readmission;
mod reduced;
mod report;
mod reprojection_noise;
mod revisit;
#[cfg(test)]
mod synthetic_walk;
#[cfg(test)]
mod tests;
mod trace;

use std::cell::{Cell, RefCell};
use std::time::Instant;

use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use kornia_sensors::imu::{ImuNoise, PreintegratedImu};

use super::ba::calibration_states::{Layout, PriorRow, offline_prior_rows};
use super::ba::online_calibration::{FocalSlicePrior, GyroIntrinsicsPrior, RotationSlicePrior};
use super::ba::stereo_depth_sigma::StereoDepthSigma;
use super::ba::visual_information::VisualInformation;
use super::session::SessionDump;
use crate::system::ConfigError;
use gauge::GaugeAnchor;
pub(crate) use imu_edges::CHUNK_TIE;
use imu_edges::{ImuEdge, ImuModel, build_edges};
use problem::{Problem, State, check_dimensions, check_session};
use reduced::{Linearization, Pattern, linearize_landmarks};
use revisit::{RevisitEdge, RevisitModel, revisit_edges};
pub use trace::{IterationTrace, StepProbe, StepSize};

/// Levenberg-Marquardt damping: start, bounds and factor.
pub(crate) const LAMBDA_START: f64 = 1e-3;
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
    /// Times the solve runs through its two outlier stages. Before each round
    /// after the first, every dropped observation within `outlier_px` of the
    /// solved states comes back, so a poor start does not decide for good
    /// which observations count. `max_iterations` bounds each round. A later
    /// round that fails is undone, and the solve ends with the round before.
    pub outlier_rounds: usize,
    /// Weight the last outlier round's reprojection residuals by the noise
    /// measured on the round before, under a Cauchy kernel at 2.385 sigma,
    /// instead of by 1 px. Needs `outlier_rounds` of 2 or more: a poor start
    /// first needs the wide kernel, under which a good observation far off
    /// still moves the poses.
    pub measured_noise_last_round: bool,
    /// Landmark damping floor, a fraction of its largest Hessian diagonal entry.
    pub landmark_damping_floor: f64,
    /// Hold every keyframe pose at its start: only landmarks, velocities,
    /// biases and calibration states move (a solve seeded at reference poses).
    pub fix_poses: bool,
    /// Which body poses the solve returns.
    pub export: OfflineExport,
    pub calibration: OfflineCalibrationConfig,
    /// IMU noise of the solve in place of the session's; `None` keeps the
    /// session's. A loose bias walk absorbs a slow scale error, so a
    /// recording-level solve may want tighter walks than the datasheet's.
    pub imu_noise: Option<ImuNoise>,
    /// Cauchy scale (px at octave 0) on the reprojection term in place of the
    /// online Huber; `None` keeps the Huber. A Cauchy loss, as in COLMAP-style
    /// bundle adjusters, bounds the pull of a mismatch where the Huber does not.
    pub reprojection_cauchy_px: Option<f64>,
    /// The pixels were measured on an equidistant fisheye image of the same
    /// focal and then written as pinhole pixels: sigmas and outlier
    /// thresholds are raw image pixels, scaled per observation to the pinhole
    /// pixels they cover at its angle from the axis.
    pub raw_fisheye_noise: bool,
    /// IMU edge model in place of the preintegrated information and the
    /// session's gravity; `None` keeps them.
    pub imu_edge: Option<ImuEdgeModel>,
    /// Landmarks whose active rays span less than this angle (°) lose every
    /// observation, at the start and with each outlier stage; 0 is off.
    pub min_parallax_deg: f64,
    /// Landmarks nearer than this (m) along the axis of any active view lose
    /// every observation, as for `min_parallax_deg`; 0 is off.
    pub min_landmark_depth_m: f64,
    /// How the LM damping moves between trials.
    pub lambda_update: LambdaUpdate,
    /// Smallest LM damping. A floor that binds while the gain ratio is near
    /// 1 holds the step along a low-curvature mode to a fixed fraction of
    /// its length; Ceres' trust region bounds the damping at
    /// `1 / max_trust_region_radius` = 1e-16. Must be in (0, 1e-3], the
    /// starting damping.
    pub lambda_min: f64,
    /// Re-integrate every IMU edge at every trial when only camera states
    /// are on; `false` re-integrates only for gyro states, which enter the
    /// preintegration, and keeps the first-order bias correction otherwise.
    pub reintegrate_for_camera_states: bool,
    /// Threads for the landmark linearization, elimination and
    /// back-substitution; above 1 the result is deterministic but not
    /// bit-identical to one thread (the sums are regrouped by chunk).
    pub threads: usize,
    /// Report each accepted step's size and kernel share, and probe lower
    /// dampings every few iterations (extra solves, not applied): slower,
    /// same result.
    pub trace: bool,
    /// Weights of the session's revisit edges; `None` leaves them out.
    pub revisit_edges: Option<RevisitEdgeConfig>,
    /// Stereo depth weight, as the local VI-BA's. `Disparity` takes f·b from
    /// [`SessionRig::stereo_bf`](crate::mapping::session::SessionRig::stereo_bf)
    /// and acts as `Fixed` when the session's rig is not a rectified pair. Only
    /// sessions dumped online carry depth: a `session-build` session has none,
    /// so this does not change it.
    pub stereo_depth_sigma: StereoDepthSigma,
}

/// A revisit edge's weights: a diagonal covariance on `[rotation;
/// translation]` and a Cauchy loss on the whitened residual.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct RevisitEdgeConfig {
    /// Rotation sigma per axis (°).
    pub sigma_rot_deg: f64,
    /// Translation sigma per axis (m).
    pub sigma_trans_m: f64,
    /// Cauchy scale on the whitened residual norm.
    pub cauchy_scale: f64,
}

/// The LM damping schedule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LambdaUpdate {
    /// `λ / 10` after an accepted step, `λ · 10` after a refused one.
    #[default]
    Decade,
    /// Nielsen's gain-ratio rule (Madsen, Nielsen and Tingleff eq. 3.14,
    /// Ceres' `LevenbergMarquardtStrategy`): `λ · max(1/3, 1 − (2ρ − 1)³)`
    /// after an accepted step with gain ratio `ρ`, `λ · ν, ν ← 2ν` after a
    /// refused one. A step that the model predicts well lowers λ only by
    /// as much as it earned, so the next trial is rarely refused.
    GainRatio,
}

/// An IMU edge model as a pyceres-style VI-BA states it, part by part (each
/// part is off when `None`): bias chunks, a diagonal whitening and the
/// gravity magnitude.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct ImuEdgeModel {
    /// Bias chunk length (s), cut from the first keyframe: edges inside a
    /// chunk tie the biases at a hundredth of the chunk walk, edges across a
    /// boundary at the chunk walk. `None` keeps the per-edge random walk.
    pub bias_chunk_sec: Option<f64>,
    /// Bias change across one chunk boundary. `None` is the session's walk
    /// density over one chunk.
    pub chunk_walk: Option<ChunkWalk>,
    /// Per-axis navigation sigmas in place of the preintegrated covariance.
    pub whitening: Option<EdgeWhitening>,
    /// Gravity magnitude (m/s²) along the session's gravity direction.
    pub gravity_magnitude: Option<f64>,
}

/// Bias change across one bias-chunk boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ChunkWalk {
    /// Gyro bias change (rad/s).
    pub gyro: f64,
    /// Accel bias change (m/s²).
    pub accel: f64,
}

/// Navigation sigmas of an edge spanning `Δt` s, each `(a, b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct EdgeWhitening {
    /// Rotation sigma `a √Δt + b` (rad).
    pub rotation: (f64, f64),
    /// Velocity sigma `a √Δt + b` (m/s).
    pub velocity: (f64, f64),
    /// Position sigma `a Δt^1.5 + b` (m).
    pub position: (f64, f64),
}

/// Body poses an offline solve returns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OfflineExport {
    /// The solved body poses.
    #[default]
    Solved,
    /// Body poses that give the primary camera's solved pose under the
    /// factory extrinsic, its rotation offset included, for an evaluator that
    /// composes body poses with the factory rig.
    FactoryRig,
}

impl Default for OfflineBaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 60,
            relative_cost_tolerance: 1e-7,
            outlier_px: 10.0,
            tight_outlier_px: 3.0,
            tighten_from_iteration: 8,
            outlier_rounds: 1,
            measured_noise_last_round: false,
            landmark_damping_floor: 0.01,
            fix_poses: false,
            export: OfflineExport::Solved,
            calibration: OfflineCalibrationConfig::default(),
            imu_noise: None,
            reprojection_cauchy_px: None,
            raw_fisheye_noise: false,
            imu_edge: None,
            min_parallax_deg: 0.0,
            min_landmark_depth_m: 0.0,
            lambda_update: LambdaUpdate::Decade,
            lambda_min: LAMBDA_MIN,
            reintegrate_for_camera_states: true,
            threads: 1,
            trace: false,
            revisit_edges: None,
            stereo_depth_sigma: StereoDepthSigma::Fixed,
        }
    }
}

/// The lens a camera's focal state belongs to. Keypoints are measured on the
/// rectified (pinhole) image in both cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CameraLens {
    /// The focal scale zooms the rectified image.
    #[default]
    Pinhole,
    /// A fisheye with the image radius `f·θ`: the focal scale zooms the raw
    /// image, which bends the rectified one towards its edges. Heat does this.
    Equidistant,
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
    /// The lens whose image `camera_focal` scales.
    pub camera_lens: CameraLens,
    /// The symmetric gyro correction `ω ← (I + S) ω`, one for the recording.
    pub gyro_intrinsics: Option<GyroIntrinsicsPrior>,
}

impl Default for OfflineCalibrationConfig {
    fn default() -> Self {
        Self {
            time_slices: 8,
            camera_rotation: None,
            camera_focal: None,
            camera_lens: CameraLens::Pinhole,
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
    /// Observations dropped at `outlier_px` before the first round
    /// (`later_rounds` has the others'), and at `tight_outlier_px` in all.
    pub dropped_outlier: usize,
    pub dropped_tight_outlier: usize,
    /// What each outlier round after the first started from.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Vec::is_empty"))]
    pub later_rounds: Vec<OutlierRound>,
    /// Landmarks the conditioning gate dropped (`min_parallax_deg`,
    /// `min_landmark_depth_m`).
    pub dropped_ill_conditioned: usize,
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
    /// Largest per-axis range (max - min) of the solved accel biases over
    /// the keyframes (m/s²): how much drift the walks let the biases take.
    pub accel_bias_span: f64,
    /// The same for the gyro biases (rad/s).
    pub gyro_bias_span: f64,
    /// The cost after each accepted step.
    pub accepted_costs: Vec<f64>,
    /// The damping each step was accepted at, one per accepted step.
    pub accepted_lambdas: Vec<f64>,
    /// Each accepted step's gain ratio: cost decrease over the decrease the
    /// Gauss-Newton model predicted.
    pub accepted_gains: Vec<f64>,
    /// Observations the tight outlier stage and the conditioning gate
    /// dropped in each LM iteration: a fall of `accepted_costs` there mixes
    /// descent with removed terms.
    pub dropped_per_iteration: Vec<usize>,
    /// Damped solves (assemble, factorise, cost) of each LM iteration: a
    /// rejected trial costs as much as the accepted one.
    pub trials_per_iteration: Vec<usize>,
    /// Wall time of the solve by phase, every trial summed.
    pub phase_ms: PhaseMs,
    /// The cost by term at the start and at the end.
    pub initial_terms: CostTerms,
    pub final_terms: CostTerms,
    /// With `trace`: each accepted step, and the damping probes.
    pub trace: Vec<IterationTrace>,
    pub probes: Vec<StepProbe>,
    /// Revisit edges in the solve, and their residuals at the start and
    /// the end.
    pub revisit_edges: usize,
    pub revisit0: RevisitStats,
    pub revisit: RevisitStats,
    /// Per camera, per slice: rotation offset (°) and focal scale (%).
    pub camera_rotation_deg: Vec<Vec<f64>>,
    pub camera_focal_pct: Vec<Vec<f64>>,
    pub gyro_scale_pct: Option<[f64; 3]>,
    /// Shear xy, xz, yz (mrad).
    pub gyro_shear_mrad: Option<[f64; 3]>,
}

/// Unwhitened revisit-edge residuals: rotation (°) and translation (m)
/// median and p90, and the edges the Cauchy weights below 1/2.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RevisitStats {
    pub rot_deg_median: f64,
    pub rot_deg_p90: f64,
    pub trans_m_median: f64,
    pub trans_m_p90: f64,
    pub downweighted: usize,
}

/// Wall time (ms) of the LM phases over one solve.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PhaseMs {
    /// IMU and prior linearization, landmark linearization and Schur
    /// elimination into the reduced system.
    pub assemble: f64,
    /// Sparse Cholesky of the reduced system and the pose/calibration solve.
    pub factor: f64,
    /// Landmark steps from the pose and calibration steps.
    pub back_substitution: f64,
    /// IMU re-integration of a trial state.
    pub integrate: f64,
    /// Cost of a trial state.
    pub cost: f64,
}

/// An offline cost split by term; the terms sum to the cost up to rounding.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CostTerms {
    /// Active observations whose reprojection term is inside the kernel's
    /// knee, and past it (mostly mismatches); each with its depth cost.
    pub visual_inlier: f64,
    pub visual_outlier: f64,
    pub inertial: f64,
    pub priors: f64,
    pub gauge: f64,
    pub revisit: f64,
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
    /// The reduced system failed to factorise after the first iteration of
    /// the solve, or that of a later outlier round could not be set up. The
    /// result is that of the last accepted step of the first round, or of the
    /// round before the one that failed.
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
    /// Per session landmark: visual cost of its active observations at the
    /// solution, and how many are active.
    pub landmark_costs: Vec<(f64, usize)>,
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

/// The start of an outlier round after the first.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct OutlierRound {
    /// LM iterations run before it.
    pub after_iteration: usize,
    /// Observations that came back, and those then past `outlier_px`.
    pub readmitted: usize,
    pub dropped_outlier: usize,
    /// The measured reprojection noise (px at octave 0), when the round
    /// switched to it.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub noise_px: Option<f64>,
    /// The cost before and after the observations and the weights changed.
    pub cost_before: f64,
    pub cost_after: f64,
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
    let (mut problem, start) = Problem::new(session, visual, config.stereo_depth_sigma, &layout)?;
    problem.use_lens(config.calibration.camera_lens);
    if let Some(noise) = config.imu_noise {
        problem.noise = noise;
    }
    if let Some(scale_px) = config.reprojection_cauchy_px {
        problem.use_reprojection_cauchy(scale_px);
    }
    if config.raw_fisheye_noise {
        problem.use_raw_fisheye_noise();
    }
    if let Some(magnitude) = config.imu_edge.and_then(|m| m.gravity_magnitude) {
        problem.gravity = problem.gravity * (magnitude / problem.gravity.length());
    }
    let edges = build_edges(&problem);
    let reintegrate = if config.reintegrate_for_camera_states {
        layout.reintegrates()
    } else {
        layout.imu_reintegrates()
    };
    let imu = ImuModel::new(&problem, reintegrate, config.imu_edge);
    let revisit = match &config.revisit_edges {
        Some(weights) => Some(Revisit {
            model: RevisitModel::new(weights),
            edges: revisit_edges(&problem, session)?,
        }),
        None => None,
    };
    let mut report = OfflineBaReport {
        keyframes: start.keyframes.len(),
        observations: problem.observations.len(),
        revisit_edges: revisit.as_ref().map_or(0, |r| r.edges.len()),
        ..OfflineBaReport::default()
    };
    let solves = config.max_iterations > 0 && !start.keyframes.is_empty();
    if solves {
        report.dropped_outlier = problem.drop_outliers(&start, &layout, config.outlier_px);
        report.dropped_ill_conditioned = config
            .drop_ill_conditioned(&problem, &start, &layout)
            .landmarks;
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
        revisit: revisit.as_ref(),
        phases: Cell::new(PhaseMs::default()),
        probe_at: Cell::new(None),
        probes: RefCell::new(Vec::new()),
        last_moves: RefCell::new(Vec::new()),
    };
    let pims = imu.integrate_all(&edges, &start, &layout);
    report.imu_rot_whitened0 = imu.mean_rotation_whitened(&edges, &pims, &start);
    report.initial_cost = solve.cost(&start, &pims);
    report.final_cost = report.initial_cost;
    report.initial_terms = solve.terms(&start, &pims);
    report.revisit0 = solve.revisit_stats(&start);
    let finish = |state: &State, pims: &[PreintegratedImu], mut report: OfflineBaReport| {
        report.phase_ms = solve.phases.get();
        report.probes = solve.probes.borrow().clone();
        report.final_terms = solve.terms(state, pims);
        report.revisit = solve.revisit_stats(state);
        report.imu_rot_whitened = imu.mean_rotation_whitened(&edges, pims, state);
        report.record_bias_spans(state);
        report.record_calibration(&layout, &state.calibration);
        let body_poses = match config.export {
            OfflineExport::Solved => problem.dump_body_poses(session, state),
            OfflineExport::FactoryRig => problem.factory_rig_body_poses(session, state, &layout),
        };
        OfflineBaResult {
            body_poses,
            report,
            landmark_costs: problem.landmark_costs(state, &layout),
        }
    };
    let (state, pims) = if solves {
        let revisit_pairs: Vec<(usize, usize)> = revisit
            .iter()
            .flat_map(|r| r.edges.iter().map(|e| (e.i, e.j)))
            .collect();
        let pattern = Pattern::new(
            start.keyframes.len(),
            &imu_pairs,
            &revisit_pairs,
            &observers,
        )?;
        report.record_pattern(&pattern);
        let mut solved = solve.run(&pattern, start, pims, &mut report)?;
        for round in 2..=config.outlier_rounds {
            // Only the first round gets here with this stop.
            if report.stop == OfflineStop::FactorisationFailed {
                break;
            }
            let mut completed = finish(&solved.0, &solved.1, report.clone());
            let measure = config.measured_noise_last_round && round == config.outlier_rounds;
            let observers = solve.readmit(&mut solved.0, &solved.1, measure, &mut report);
            let keyframes = solved.0.keyframes.len();
            let pattern = Pattern::new(keyframes, &imu_pairs, &revisit_pairs, &observers);
            #[cfg(test)]
            let pattern = if FAIL_SETUP.get() {
                Err(OfflineBaError::CholeskyFailed("injected".into()))
            } else {
                pattern
            };
            if let Ok(pattern) = &pattern {
                report.record_pattern(pattern);
                solved = solve.run(pattern, solved.0, solved.1, &mut report)?;
            }
            // A round that fails is undone, its counters and costs included.
            if pattern.is_err() || report.stop == OfflineStop::FactorisationFailed {
                completed.report.stop = OfflineStop::FactorisationFailed;
                return Ok(completed);
            }
        }
        solved
    } else {
        (start, pims)
    };
    Ok(finish(&state, &pims, report))
}

impl OfflineBaConfig {
    fn drop_ill_conditioned(
        &self,
        problem: &Problem,
        state: &State,
        layout: &Layout,
    ) -> conditioning::Dropped {
        problem.drop_ill_conditioned(
            state,
            layout,
            self.min_parallax_deg,
            self.min_landmark_depth_m,
        )
    }
}

#[cfg(test)]
thread_local! {
    /// The iteration of the whole solve from which every factorisation fails.
    static FAIL_FROM: Cell<usize> = const { Cell::new(usize::MAX) };
    /// Whether the system of every later outlier round fails to set up.
    static FAIL_SETUP: Cell<bool> = const { Cell::new(false) };
}

/// The session's revisit edges and their weights.
struct Revisit {
    model: RevisitModel,
    edges: Vec<RevisitEdge>,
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
    revisit: Option<&'s Revisit>,
    phases: Cell<PhaseMs>,
    /// With `trace`, the iteration whose linearization is probed.
    probe_at: Cell<Option<usize>>,
    probes: RefCell<Vec<StepProbe>>,
    /// With `trace`, the keyframe position changes of the last accepted step.
    last_moves: RefCell<Vec<Vec3F64>>,
}

/// An accepted step: the new state, its integrations when they changed
/// (every edge re-integrated at the state when the IMU model's
/// `reintegrate` flag is set, else the edges whose bias left the
/// first-order range), its cost, how many edges
/// were re-integrated for the bias, the damping it was accepted at, its
/// gain ratio and the model's predicted decrease (logged as is: the gain
/// ratio folds a negative model to 0, so it cannot be recovered from it).
type Accepted = (
    State,
    Option<Vec<PreintegratedImu>>,
    f64,
    usize,
    f64,
    f64,
    f64,
);

/// The LM damping `λ` and, for [`LambdaUpdate::GainRatio`], its refusal
/// factor `ν`.
struct Damping {
    lambda: f64,
    nu: f64,
    rule: LambdaUpdate,
    min: f64,
}

impl Damping {
    fn start(rule: LambdaUpdate, min: f64) -> Self {
        Self {
            lambda: LAMBDA_START,
            nu: 2.0,
            rule,
            min,
        }
    }

    /// After a step accepted with gain ratio `gain` (actual over model
    /// decrease, [`gain_ratio`]). A NaN or negative gain counts as 0; `+∞`
    /// takes the largest decrease, 1/3.
    fn accept(&mut self, gain: f64) {
        self.lambda = match self.rule {
            LambdaUpdate::Decade => self.lambda / LAMBDA_FACTOR,
            LambdaUpdate::GainRatio => {
                self.nu = 2.0;
                let gain = if gain.is_nan() { 0.0 } else { gain.max(0.0) };
                self.lambda * (1.0 / 3.0_f64).max(1.0 - (2.0 * gain - 1.0).powi(3))
            }
        }
        .clamp(self.min, LAMBDA_MAX);
    }

    fn refuse(&mut self) {
        match self.rule {
            LambdaUpdate::Decade => self.lambda *= LAMBDA_FACTOR,
            LambdaUpdate::GainRatio => {
                self.lambda *= self.nu;
                self.nu *= 2.0;
            }
        }
    }
}

/// The cost decrease `actual` over the model's `model`, for an accepted
/// step (`actual > 0`): `+∞` when the model predicted none, 0 when it
/// predicted a rise or is NaN.
fn gain_ratio(actual: f64, model: f64) -> f64 {
    if model > 0.0 {
        actual / model
    } else if model == 0.0 && actual > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

impl Solve<'_, '_> {
    /// Runs `f`, adding its wall time to the phase `at` picks.
    fn timed<T>(&self, at: fn(&mut PhaseMs) -> &mut f64, f: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let out = f();
        let mut phases = self.phases.get();
        *at(&mut phases) += started.elapsed().as_secs_f64() * 1e3;
        self.phases.set(phases);
        out
    }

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
        let cost =
            visual + inertial + priors + self.problem.gauge_cost(&self.gauge.borrow(), state);
        // Added only with edges, so a solve without them keeps its bits.
        match self.revisit {
            Some(revisit) => cost + revisit.model.cost(&revisit.edges, state),
            None => cost,
        }
    }

    fn revisit_stats(&self, state: &State) -> RevisitStats {
        self.revisit
            .map(|r| r.model.stats(&r.edges, state))
            .unwrap_or_default()
    }

    /// [`Self::cost`] by term, for the report only: `cost` keeps its own sum
    /// order so the solve stays bit-identical.
    fn terms(&self, state: &State, pims: &[PreintegratedImu]) -> CostTerms {
        let mut terms = CostTerms::default();
        for o in (0..self.problem.observations.len()).filter(|&o| self.problem.is_active(o)) {
            let (cost, past_knee) = self.problem.observation_cost_split(o, state, self.layout);
            *if past_knee {
                &mut terms.visual_outlier
            } else {
                &mut terms.visual_inlier
            } += cost;
        }
        terms.inertial = (self.edges.iter().zip(pims))
            .map(|(edge, pim)| self.imu.cost(edge, pim, state))
            .sum();
        terms.priors = (self.priors(state).iter())
            .map(|row| 0.5 * row.residual * row.residual)
            .sum();
        terms.gauge = self.problem.gauge_cost(&self.gauge.borrow(), state);
        terms.revisit = self.revisit.map_or(0.0, |r| r.model.cost(&r.edges, state));
        terms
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
    ) -> usize {
        let tight = self
            .problem
            .drop_outliers(state, self.layout, self.config.tight_outlier_px);
        report.dropped_tight_outlier += tight;
        let gated = self
            .config
            .drop_ill_conditioned(self.problem, state, self.layout);
        report.dropped_ill_conditioned += gated.landmarks;
        let dropped = tight + gated.observations;
        if dropped > 0 {
            let observers = self.problem.observers();
            let gauge = self
                .problem
                .gauge_anchors(self.imu_pairs, &observers, state);
            report.components = gauge.len();
            *self.gauge.borrow_mut() = gauge;
            *cost = self.cost(state, pims);
        }
        dropped
    }

    /// Starts another outlier round at `state`: dropped observations within
    /// `outlier_px` come back, the start's gates run again, and the gauge and
    /// `report.final_cost` follow. With `measure`, the weights first change to
    /// the noise of the observations that `state` was solved from. Returns the
    /// new observers, whose pattern the round needs.
    fn readmit(
        &self,
        state: &mut State,
        pims: &[PreintegratedImu],
        measure: bool,
        report: &mut OfflineBaReport,
    ) -> Vec<Vec<usize>> {
        let (problem, threshold) = (self.problem, self.config.outlier_px);
        let noise_px = measure
            .then(|| problem.measured_noise_px(state, self.layout))
            .flatten();
        if let Some(sigma_px) = noise_px {
            problem.use_measured_noise(sigma_px);
        }
        let mut round = OutlierRound {
            after_iteration: report.iteration_ms.len(),
            readmitted: problem.readmit(state, self.layout, threshold),
            noise_px,
            cost_before: report.final_cost,
            ..OutlierRound::default()
        };
        round.dropped_outlier = problem.drop_outliers(state, self.layout, threshold);
        let gated = self
            .config
            .drop_ill_conditioned(problem, state, self.layout);
        report.dropped_ill_conditioned += gated.landmarks;
        let observers = problem.observers();
        let gauge = problem.gauge_anchors(self.imu_pairs, &observers, state);
        report.components = gauge.len();
        *self.gauge.borrow_mut() = gauge;
        report.final_cost = self.cost(state, pims);
        round.cost_after = report.final_cost;
        report.later_rounds.push(round);
        observers
    }

    /// Levenberg-Marquardt from `state`, whose cost is `report.final_cost`:
    /// observations past `outlier_px` were dropped before, those past
    /// `tight_outlier_px` go from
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
        let mut cost = report.final_cost;
        // Iterations of the rounds before.
        let before = report.iteration_ms.len();
        let mut damping = Damping::start(config.lambda_update, config.lambda_min);
        let mut tightened = false;
        let mut stop = OfflineStop::IterationCap;
        for iteration in 1..=config.max_iterations {
            let started = Instant::now();
            // The last iteration at the latest, so every budget has a tight solve.
            let dropped = if iteration >= config.tighten_from_iteration.min(config.max_iterations) {
                tightened = true;
                self.tighten(&state, &pims, &mut cost, report)
            } else {
                0
            };
            report.dropped_per_iteration.push(dropped);
            let mut trials = 0;
            let probe = config.trace && (before + iteration).is_multiple_of(trace::PROBE_EVERY);
            self.probe_at.set(probe.then_some(before + iteration));
            let step = self.iterate(pattern, &state, &pims, cost, &mut damping, &mut trials);
            #[cfg(test)]
            let step = if before + iteration < FAIL_FROM.get() {
                step
            } else {
                Err(OfflineBaError::CholeskyFailed("injected".into()))
            };
            report.trials_per_iteration.push(trials);
            report
                .iteration_ms
                .push(started.elapsed().as_secs_f64() * 1e3);
            let (converged, reason) = match step {
                Ok(Some((
                    candidate,
                    candidate_pims,
                    candidate_cost,
                    refreshed,
                    accepted_at,
                    gain,
                    model,
                ))) => {
                    report.iterations = before + iteration;
                    report.accepted_steps += 1;
                    let decrease = (cost - candidate_cost) / cost.max(f64::MIN_POSITIVE);
                    if config.trace {
                        let (step, moves) = trace::step_size(&state, &candidate);
                        let (active, past, share) = self.knee_share(&candidate);
                        report.trace.push(IterationTrace {
                            iteration: before + iteration,
                            lambda: accepted_at,
                            gain,
                            actual_decrease: cost - candidate_cost,
                            model_decrease: model,
                            step,
                            position_cos_previous: trace::cosine(&moves, &self.last_moves.borrow()),
                            active_observations: active,
                            past_knee_observations: past,
                            past_knee_cost_share: share,
                        });
                        self.last_moves.replace(moves);
                    }
                    state = candidate;
                    cost = candidate_cost;
                    report.imu_reintegrated += refreshed;
                    if let Some(candidate_pims) = candidate_pims {
                        pims = candidate_pims;
                    }
                    report.accepted_costs.push(cost);
                    report.accepted_lambdas.push(accepted_at);
                    report.accepted_gains.push(gain);
                    (
                        decrease < config.relative_cost_tolerance,
                        OfflineStop::Converged,
                    )
                }
                Ok(None) => (true, OfflineStop::NoDescent),
                // A later round starts from solved poses, which are kept.
                Err(error) if before + iteration == 1 => return Err(error),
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
                let early = self.tighten(&state, &pims, &mut cost, report);
                if let Some(last) = report.dropped_per_iteration.last_mut() {
                    *last += early;
                }
                tightened = true;
                damping = Damping::start(config.lambda_update, config.lambda_min);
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
        damping: &mut Damping,
        trials: &mut usize,
    ) -> Result<Option<Accepted>, OfflineBaError> {
        // Linearized once here; each damping trial only damps and eliminates.
        let (imu, priors, landmarks, revisit) = self.timed(
            |p| &mut p.assemble,
            || {
                let imu: Vec<_> = (self.edges.iter().zip(pims))
                    .map(|(edge, pim)| self.imu.linearize(edge, pim, state, self.layout))
                    .collect();
                let landmarks =
                    linearize_landmarks(self.problem, state, self.layout, self.config.threads);
                let revisit: Vec<_> = self
                    .revisit
                    .iter()
                    .flat_map(|r| r.edges.iter().map(|e| r.model.rows(e, state)))
                    .collect();
                (imu, self.priors(state), landmarks, revisit)
            },
        );
        let gauge = self.gauge.borrow();
        let linearization = Linearization {
            problem: self.problem,
            state,
            layout: self.layout,
            edges: self.edges,
            imu: &imu,
            gauge: &gauge,
            priors: &priors,
            revisit: &revisit,
            landmarks: &landmarks,
            landmark_damping_floor: self.config.landmark_damping_floor,
            fix_poses: self.config.fix_poses,
            threads: self.config.threads,
        };
        if let Some(iteration) = self.probe_at.get() {
            self.probe(
                &linearization,
                pattern,
                pims,
                cost,
                damping.lambda,
                iteration,
            );
        }
        self.damped_step(&linearization, pattern, pims, cost, damping, trials)
    }

    /// Raises the damping until a step lowers the cost; `Ok(None)` when none
    /// did, the error when no damping gave a system that factorised.
    fn damped_step(
        &self,
        linearization: &Linearization<'_>,
        pattern: &Pattern,
        pims: &[PreintegratedImu],
        cost: f64,
        damping: &mut Damping,
        trials: &mut usize,
    ) -> Result<Option<Accepted>, OfflineBaError> {
        let mut factorised = false;
        let mut last_error = None;
        while damping.lambda <= LAMBDA_MAX {
            *trials += 1;
            let lambda = damping.lambda;
            let system = self.timed(
                |p| &mut p.assemble,
                || linearization.assemble(pattern, lambda),
            );
            match self.timed(|p| &mut p.factor, || system.solve(pattern)) {
                Ok((dx, dc)) => {
                    factorised = true;
                    let (dl, landmark_model) = self.timed(
                        |p| &mut p.back_substitution,
                        || linearization.landmark_steps(lambda, &dx, &dc),
                    );
                    let candidate = linearization.state.retracted(&dx, &dl, &dc);
                    // A focal that mirrors the image can still lower the cost.
                    if !self.problem.admits(&candidate.calibration, self.layout) {
                        damping.refuse();
                        continue;
                    }
                    // The trial is judged on the edges it would be accepted
                    // with, so the descent test and `decrease` read one objective.
                    let (candidate_pims, refreshed) = self.timed(
                        |p| &mut p.integrate,
                        || {
                            if self.imu.reintegrates() {
                                let all =
                                    self.imu.integrate_all(self.edges, &candidate, self.layout);
                                (Some(all), 0)
                            } else {
                                self.imu
                                    .refreshed(self.edges, pims, &candidate)
                                    .map_or((None, 0), |(pims, n)| (Some(pims), n))
                            }
                        },
                    );
                    let candidate_cost = self.timed(
                        |p| &mut p.cost,
                        || self.cost(&candidate, candidate_pims.as_deref().unwrap_or(pims)),
                    );
                    // A NaN cost is refused too.
                    if candidate_cost < cost {
                        let model =
                            0.5 * (system.model_decrease(lambda, &dx, &dc) + landmark_model);
                        let gain = gain_ratio(cost - candidate_cost, model);
                        damping.accept(gain);
                        return Ok(Some((
                            candidate,
                            candidate_pims,
                            candidate_cost,
                            refreshed,
                            lambda,
                            gain,
                            model,
                        )));
                    }
                }
                Err(error) => last_error = Some(error),
            }
            damping.refuse();
        }
        match (factorised, last_error) {
            (false, Some(error)) => Err(error),
            _ => Ok(None),
        }
    }
}
