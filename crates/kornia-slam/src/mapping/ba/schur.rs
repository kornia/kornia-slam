//! Visual-inertial bundle adjustment with a dense Schur-reduced keyframe system.
//!
//! The bipartite-Schur trick from Triggs et al. (1999). Each LM iteration
//! builds the Hessian in BLOCK form
//!
//! ```text
//!     H = [ A   B  ]    A = 15P × 15P keyframe blocks,
//!         [ Bᵀ  C  ]    C = 3N × 3N point blocks (BLOCK-DIAGONAL),
//!                       B = 15P × 3N keyframe-point cross terms (sparse).
//! ```
//!
//! Each free keyframe carries 15 DOF: pose `[ρ; ω]` (0..6), velocity (6..9),
//! gyro bias (9..12) and accel bias (12..15). Reprojection terms touch only the
//! pose DOF; IMU edges couple consecutive keyframes across all 15.
//!
//! Block-diagonal C means C⁻¹ is cheap (per-3×3 invert). The **reduced
//! keyframe system**
//!
//! ```text
//!     M = A − B C⁻¹ Bᵀ           (dense 15P × 15P)
//!     m = g_kf − B C⁻¹ g_point
//! ```
//!
//! is solved with `faer`'s dense Cholesky; points are recovered by
//! back-substitution. Local windows hold few keyframes, so M stays small —
//! Ceres's `DENSE_SCHUR` regime.
//!
//! No sparse-matrix dependency is needed because the only "large" object
//! the Schur trick has to manipulate (B) is never materialised: we walk
//! observations and accumulate per-point contributions into M directly.
//!
//! Jacobian conventions match `ReprojFactor` in [`kornia_3d::ba`]:
//!
//!   * Pose tangent layout `[ρ; ω]` (upsilon then omega), 6-dim.
//!   * Point parameters are the 3-dim world coordinates.
//!   * z is clamped to `MIN_Z` to handle mid-iteration cheirality flips.
//!
//! Supports Huber-robustified reprojection, stereo depth, IMU, wheel
//! odometry and stationary residuals, an accel-bias prior, fixed keyframes
//! and fixed points.
//! A damped step is kept only if it lowers the cost; otherwise λ grows and
//! the step is retried. A step must also keep landmarks in front of the
//! cameras that observe them: a free landmark whose own step would cross an
//! observing camera's image plane keeps its old position for that step, and
//! a step whose camera motion still puts a landmark behind a camera is
//! refused, unless every observation that flips is a Huber outlier (a
//! mismatched association, whose pull the robust cost already bounds).
//!
//! A landmark seen from (nearly) one viewpoint, as every landmark of a parked
//! window is, has an unobservable depth: its C block is rank 2, or nearly so.
//! C is therefore Marquardt-damped like the keyframe system. That keeps the
//! point step finite (undamped, a parked window flung such a landmark ~1e7 m
//! along its ray), but it does not make the depth observable: over a chain of
//! parked windows a depth-free landmark still walks out along its ray with the
//! tracking noise, to tens or hundreds of times its depth. What keeps a
//! landmark that got far from turning a keyframe is the depth gate: a stereo
//! depth row whose landmark is far from the measured depth at the start is
//! left out of the solve ([`ViBaParams::depth_gate_factor`]), and a free
//! landmark that every depth row disagrees with that way is first moved back
//! along its ray to the measured depth, so the gate does not leave it wrong
//! for good. Without the gate, a
//! flung landmark made
//! the next window's depth row a residual of ~1e8 sigma, which the solver
//! lowered by turning a keyframe by ~90°. `run_local_inertial_ba` also refuses
//! to write back a landmark one solve moved more than tenfold and beyond 50 m,
//! which catches a fling but not a slow walk.

use faer::Mat;
use kornia_algebra::{Mat6F64, Mat15F64, SE3F32, SMatF64, SVecF64, Vec3F64, Vec6F64, Vec15F64};
use thiserror::Error;

use super::marginalization::{BoundaryPrior, MarginalPrior, accumulate_prior};
use crate::pose_conversion::{pose_to_se3, se3_to_pose, vec3_to_f32};
use kornia_factors::inertial::NavState;
use kornia_factors::inertial::preintegration::{self, ImuFactor};
use kornia_factors::inertial::stationary::{
    self, StationaryFactor, StationaryInfo, StationaryResidual,
};
use kornia_factors::wheel_odometry::{self, WheelOdomFactor};

use kornia_3d::ba::{BaError, BaObservation};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::linalg::dense_llt::DenseLlt;
use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::{HuberKernel, RobustKernel};
use kornia_sensors::imu::{ImuBias, PreintegratedImu};

const MIN_Z: f32 = 1e-3;

/// Floor under a diagonal entry before Marquardt damping scales it, so a DOF
/// with no curvature at all is still damped.
const MIN_DAMPING_FLOOR: f64 = 1e-6;

/// Smallest pixel sigma [`ViBaParams::observation_sigma_px`] accepts.
pub const MIN_OBSERVATION_SIGMA_PX: f32 = 1e-3;

/// An undamped point block whose smallest eigenvalue is at most this
/// fraction of its largest is rank-deficient: its landmark's depth is free.
const UNDAMPED_POINT_CONDITION: f64 = 1e-9;

/// Metres added to the depth gate's upper bound, so a near measurement is not
/// gated by the noise of a small depth (see [`ViBaParams::depth_gate_factor`]).
const DEPTH_GATE_MARGIN_M: f64 = 1.0;

/// A landmark whose starting depth exceeds this many times the depth gate's
/// bound is re-seeded on a single depth row: no plausible scene puts it
/// there, so the measurement is the better guess (the ~1e7 m landmarks a
/// parked window flung). Nearer than that, a single row may be the bad one,
/// and a re-seed needs a second row that agrees.
const RESEED_UNCORROBORATED_FACTOR: f64 = 100.0;

/// Sigmas within which a second depth row must agree with a re-seed. The
/// row may come from the same viewpoint (see [`reseed_walked_landmarks`]).
const RESEED_AGREEMENT_SIGMAS: f64 = 3.0;

/// Errors specific to VI-BA.
#[derive(Debug, Error)]
pub enum ViBaError {
    #[error("Reduced system Cholesky failed (rank-deficient): {0}")]
    CholeskyFailed(String),
    #[error("All keyframe variables are fixed — nothing to optimise")]
    NoFreeVariables,
    #[error("IMU edge keyframe indices out of range: {0} → {1}")]
    ImuFactorOutOfRange(usize, usize),
    #[error("Wheel odometry edge keyframe indices out of range: {0} → {1}")]
    WheelFactorOutOfRange(usize, usize),
    #[error("Wheel odometry edge {0} covariance is not positive definite")]
    InvalidWheelCovariance(usize),
    #[error("Wheel odometry edge {0} has a non-finite delta or extrinsic")]
    NonFiniteWheelFactor(usize),
    #[error("Wheel odometry edge {0} links a keyframe to itself")]
    WheelFactorSelfLoop(usize),
    #[error("Wheel odometry edge {0} has a Huber threshold that is not finite and positive")]
    InvalidWheelHuber(usize),
    #[error("Stationary edge keyframe indices out of range: {0} → {1}")]
    StationaryFactorOutOfRange(usize, usize),
    #[error("Stationary edge {0} is invalid (see StationaryFactor::is_valid)")]
    InvalidStationaryFactor(usize),
    #[error("depth_gate_factor {0} is not positive (NaN, zero and negative are refused)")]
    InvalidDepthGateFactor(f64),
    #[error(
        "observation_sigma_px holds {len} values for {observations} observations, \
         or a value that is not finite and at least MIN_OBSERVATION_SIGMA_PX"
    )]
    InvalidObservationSigma { len: usize, observations: usize },
    #[error(transparent)]
    Ba(#[from] BaError),
}

/// A single keyframe state for VI-BA.
///
/// Holds the 6-DOF pose, 3-DOF world-frame velocity, and 6-DOF IMU bias.
/// Together these form the 15-DOF state vector that VI-BA optimises.
#[derive(Debug, Clone)]
pub struct ViBaKeyframe {
    /// World→camera pose. Same convention as [`Pose3d`] in schur_ba.
    pub pose: Pose3d,
    /// Velocity in world frame (m/s).
    pub velocity: Vec3F64,
    /// IMU bias estimate at this keyframe.
    pub bias: ImuBias,
    /// If true, pose+velocity+bias are held fixed (gauge anchor; older keyframes
    /// are held fixed ORB-SLAM3‑style — not marginalised).
    pub fixed: bool,
}

impl ViBaKeyframe {
    pub(super) fn nav_state(&self) -> NavState<'_> {
        NavState {
            pose_cw: &self.pose,
            velocity: self.velocity,
            bias: self.bias,
        }
    }
}

/// Parameters for VI-BA.
#[derive(Debug, Clone)]
pub struct ViBaParams {
    pub max_iterations: usize,
    /// Levenberg-Marquardt initial damping.
    pub initial_lambda: f64,
    /// Relative cost-decrease threshold for convergence.
    pub cost_tolerance: f64,
    /// Gravity vector in world frame, e.g. [0, 0, -9.81].
    pub gravity: Vec3F64,
    /// Camera-to-body (IMU) extrinsic: `X_body = T_BC * X_cam`.
    /// `None` means camera frame == body frame (identity T_BC).
    pub imu_t_bc: Option<Pose3d>,
    /// Global scale applied to every IMU information matrix.
    /// Use 1.0 normally; lower (e.g. 0.01) to debug without IMU dominance.
    pub imu_weight: f64,
    /// Chi-square threshold for Huber robustification of IMU nav residuals
    /// (9-DOF: rotation + velocity + position). Edges with chi2 > this value
    /// are down-weighted by sqrt(huber_imu_chi2 / chi2). The 9-DOF chi-square
    /// at 95 % confidence is 16.92. At sensor-noise level the nav chi2 is
    /// typically ~10–15, so the Huber kernel is inactive once converged
    /// (weight = 1.0, full metric constraint) but strongly suppresses the
    /// large residuals that arise from rough post-init velocity estimates.
    pub huber_imu_chi2: f64,
    /// Squared-pixel Huber scale for reprojection residuals.
    pub huber_reproj_px_sq: f64,
    /// Squared-sigma Huber scale for stereo depth residuals.
    pub huber_depth_sigma_sq: f64,
    /// Scale applied to the IMU edge whose "from" endpoint is a permanently-fixed
    /// keyframe (the one boundary edge linking the active window to the frozen
    /// past). Full-strength coupling to a value that can never be corrected again
    /// lets local estimation noise/systematic error accumulate directionally
    /// across successive windows. ORB-SLAM3 applies the same 1e-2 downweight to
    /// this edge (`Optimizer::LocalInertialBA`, "to avoid accumulating error due
    /// to fixing variables").
    pub boundary_imu_info_scale: f64,
    /// With [`BoundaryPrior::Marginal`] and a `prior`, the prior replaces the
    /// boundary edge, on that edge's free keyframe; without a `prior` the
    /// solve is the [`BoundaryPrior::ScaledEdge`] one.
    pub boundary: BoundaryPrior,
    pub prior: Option<MarginalPrior>,
    /// Information weight (1/sigma²) of a zero-mean Gaussian prior pulling each
    /// free keyframe's accel bias toward zero, applied every iteration
    /// independent of Huber down-weighting (unlike the IMU-edge terms, this
    /// unary factor is never scaled by `huber_imu_weight`, so it stays a solid
    /// floor even in windows where a large nav residual would otherwise
    /// suppress the bias-random-walk constraint too).
    ///
    /// A single IMU edge cannot distinguish a constant accel-bias offset from
    /// a gravity-magnitude/direction error, since gravity is held fixed for
    /// the duration of this call (only corrected periodically elsewhere).
    /// Without this prior, a windowed local BA has nowhere else to put
    /// leftover gravity error and will explain it away as bias — set to 0.0
    /// to disable and reproduce the old behaviour.
    pub accel_bias_prior_weight: f64,
    /// Stereo depth gate. An observation's depth row (measured depth `d`) is
    /// left out of the whole solve when, at the starting state, the
    /// landmark's depth `z` in that camera is outside
    /// `(0, depth_gate_factor · d + 1 m)`. Such a landmark's position is
    /// wrong, not the measurement (a landmark whose depth a parked window
    /// could not observe), and its depth residual can be ~1e8 sigma: enough
    /// that the cheapest way to lower it is to rotate the camera until the
    /// landmark leaves the view. The reprojection rows stay in. A free
    /// landmark whose every depth row is beyond the bound (in front of the
    /// camera) is first moved along its best measured ray to that depth, and
    /// its rows then enter the solve: gated, nothing else would ever restore
    /// its depth. That move needs corroboration: a second gated depth row
    /// that agrees with the re-seeded position, or a starting depth beyond
    /// 100 times the gate bound; otherwise the rows are only gated, so a
    /// one-off bad stereo match cannot pull a correct landmark onto itself.
    /// The second row need not come from another viewpoint: a mismatch
    /// repeated in every frame of a parked window corroborates itself and
    /// the landmark still moves. Default
    /// 10; `f64::INFINITY` gates only landmarks behind the camera. Must be
    /// positive: NaN, zero or a negative value is refused
    /// ([`ViBaError::InvalidDepthGateFactor`]).
    pub depth_gate_factor: f64,
    /// Secondary rig cameras observations may come from. Each observation's
    /// camera is `observation_views[o]`: 0 for the primary camera, `k` for
    /// `rig_views[k - 1]`. Empty `observation_views` means all primary.
    pub rig_views: Vec<RigObservationCamera>,
    pub observation_views: Vec<u8>,
    /// Pixel standard deviation of each observation's reprojection residual
    /// (see [`VisualInformation`](super::visual_information::VisualInformation));
    /// empty means 1 px for all. The Huber knee applies to the whitened
    /// residual. A non-empty vector must hold one finite value of at least
    /// [`MIN_OBSERVATION_SIGMA_PX`] per observation
    /// ([`ViBaError::InvalidObservationSigma`]): a smaller one would weigh
    /// its row over a million times a 1 px one and swamp the system.
    pub observation_sigma_px: Vec<f32>,
    /// Report [`ViBaResult::newest_marginal`]; off, the solve does no extra
    /// work.
    pub newest_marginal: bool,
    /// Fill [`ViBaResult::residuals`] at the final state; off, the solve
    /// does no extra work.
    pub report_residuals: bool,
}

/// A secondary rig camera: its model and `T_CP` from the primary camera,
/// whose pose the keyframe state holds (ORB-SLAM3's `EdgeSE3ProjectXYZToBody`).
#[derive(Debug, Clone)]
pub struct RigObservationCamera {
    pub camera: PinholeCamera,
    pub camera_from_primary: Pose3d,
}

/// Which camera made each observation; see [`ViBaParams::rig_views`].
#[derive(Clone, Copy)]
pub(super) struct ObservationViews<'a> {
    views: &'a [RigObservationCamera],
    of: &'a [u8],
}

impl<'a> ObservationViews<'a> {
    /// Every observation from the primary camera.
    #[cfg(test)]
    pub(super) const PRIMARY: ObservationViews<'static> = ObservationViews {
        views: &[],
        of: &[],
    };

    fn new(params: &'a ViBaParams) -> Self {
        Self {
            views: &params.rig_views,
            of: &params.observation_views,
        }
    }

    fn view(&self, o: usize) -> Option<&'a RigObservationCamera> {
        let k = *self.of.get(o)? as usize;
        k.checked_sub(1).and_then(|k| self.views.get(k))
    }

    fn pose(&self, o: usize, pose: &Pose3d) -> Pose3d {
        match self.view(o) {
            Some(view) => view.camera_from_primary.compose(pose),
            None => *pose,
        }
    }

    /// The camera and its SE3 pose for observation `o`. The reprojection
    /// Jacobian built from that pose is the one with respect to the
    /// primary pose: it depends only on `R_CP R` and the camera-frame point.
    fn camera_pose(
        &self,
        o: usize,
        primary: &'a PinholeCamera,
        pose: &SE3F32,
    ) -> (&'a PinholeCamera, SE3F32) {
        match self.view(o) {
            Some(view) => (&view.camera, pose_to_se3(&view.camera_from_primary) * *pose),
            None => (primary, *pose),
        }
    }
}

impl Default for ViBaParams {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            initial_lambda: 1.0,
            cost_tolerance: 1e-6,
            gravity: Vec3F64::new(0.0, 9.81, 0.0), // OpenCV Y-down: gravity = +Y
            imu_t_bc: None,
            imu_weight: 1.0,
            huber_imu_chi2: 16.9, // 9-DOF chi-square at 95 %
            huber_reproj_px_sq: 25.0,
            huber_depth_sigma_sq: 9.0,
            boundary_imu_info_scale: 1e-2,
            boundary: BoundaryPrior::ScaledEdge,
            prior: None,
            // sigma = 0.1 m/s²: comfortably above real MEMS accel-bias
            // magnitude, so it's a floor that only bites once the
            // bias-random-walk edges have been Huber-suppressed or a value
            // is drifting well past a physically plausible range — not a
            // constraint that fights legitimate, well-observed bias updates
            // (those edges carry ~1e9 information when nav residuals are
            // healthy, per the LM-damping note below).
            accel_bias_prior_weight: 1e2,
            depth_gate_factor: 10.0,
            rig_views: Vec::new(),
            observation_views: Vec::new(),
            observation_sigma_px: Vec::new(),
            newest_marginal: false,
            report_residuals: false,
        }
    }
}

/// One observation's residual at the final state, whitened by the solve's
/// own sigmas ([`ViBaParams::observation_sigma_px`], 1 px when empty).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ObservationResidual {
    /// Reprojection χ², 2 dof.
    pub reprojection_chi2: f64,
    /// Stereo depth row χ², when that row was in the solve.
    pub depth_chi2: Option<f64>,
    /// Landmark depth along the observing camera's axis, metres.
    pub depth_m: f64,
    /// Landmark distance from the observing camera's centre, metres.
    pub range_m: f64,
}

/// Output of VI-BA. `#[non_exhaustive]`, so a figure can be added without a
/// semver break.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ViBaResult {
    pub keyframes: Vec<ViBaKeyframe>,
    pub points: Vec<Vec3F64>,
    pub iterations: usize,
    pub converged: bool,
    /// Robust cost after the last accepted step; `f64::MAX` if none was.
    /// A marginal prior enters with its quadratic part only, not its
    /// constant ([`MarginalPrior::quadratic_cost`]), here and in
    /// `initial_cost`.
    pub final_cost: f64,
    /// Robust cost at the starting state (`f64::MAX` only if no iteration
    /// ran, i.e. `max_iterations == 0`).
    pub initial_cost: f64,
    /// Depth rows left out by [`ViBaParams::depth_gate_factor`], counted
    /// after the re-seed below.
    pub depth_rows_gated: usize,
    /// Free landmarks moved, before the solve, to the measured depth along
    /// an observing ray because every depth row on them was beyond the depth
    /// gate and the move was corroborated (see
    /// [`ViBaParams::depth_gate_factor`]).
    pub points_reseeded: usize,
    /// Steps refused because their camera motion moved a landmark behind a
    /// camera whose observation of it is a Huber inlier.
    pub cheirality_rejections: usize,
    /// Landmark steps held back (the landmark kept its position for that
    /// step) because they would have moved it behind an observing camera.
    pub cheirality_points_held: usize,
    /// Marginal covariance of the last keyframe, layout `[ρ ω v b_g b_a]`,
    /// when [`ViBaParams::newest_marginal`] asked for it, that keyframe is
    /// free and the undamped system at the solution is positive definite.
    pub newest_marginal: Option<Mat15F64>,
    /// Per observation, in input order, when [`ViBaParams::report_residuals`]
    /// asked; `None` for an observation out of range. Empty otherwise.
    pub residuals: Vec<Option<ObservationResidual>>,
}

/// Upper bound of the depth gate for a measured depth `d`, metres.
fn depth_gate_bound(d: f32, factor: f64) -> f64 {
    factor * d as f64 + DEPTH_GATE_MARGIN_M
}

/// A gated stereo depth row: (observation index, measured depth, sigma), metres.
type GatedDepthRow = (usize, f32, f64);

/// Moves each free landmark whose stereo depth rows all lie beyond the depth
/// gate (in front of their cameras, but farther than
/// [`ViBaParams::depth_gate_factor`] allows) along the ray of one of those
/// observations to its measured depth; returns how many moved. Such a landmark walked out along its ray while no
/// window could observe its depth; reprojection rows constrain only its
/// bearing, so without this it would stay gated, and wrong, in every later
/// window. A landmark any depth row agrees with, or one behind a camera, is
/// left alone.
///
/// A one-off erroneous stereo depth must not pull a correct far landmark
/// onto itself, so the move needs corroboration: another gated depth row
/// whose predicted depth at the re-seeded position is within
/// [`RESEED_AGREEMENT_SIGMAS`] of its measurement. The gated rows are tried
/// as the re-seed in ascending `depth_sigma` (best measured first) and the
/// first corroborated one wins, so a bad nearest row (the smallest sigma,
/// since sigma grows with depth) cannot veto two rows that agree. With no
/// corroborated row the landmark moves to the best row only if its starting
/// depth is past [`RESEED_UNCORROBORATED_FACTOR`] times that row's gate
/// bound; otherwise it stays put and its rows are only gated.
///
/// The second row is not checked for geometric independence. In a parked
/// window every keyframe sees the same image from the same pose, so a
/// mismatch from repetitive texture or a reflection gives the same wrong
/// depth in each of them and corroborates itself. Requiring a baseline
/// would close that, but would also stop a parked window from ever
/// restoring the landmarks it walked, which is the case this re-seed is for.
fn reseed_walked_landmarks(
    keyframes: &[ViBaKeyframe],
    points: &mut [Vec3F64],
    observations: &[BaObservation],
    point_free: &[bool],
    factor: f64,
) -> usize {
    // Per landmark: (any depth row in the gate or behind, gated rows).
    let mut rows: Vec<(bool, Vec<GatedDepthRow>)> = vec![(false, Vec::new()); points.len()];
    for (o, obs) in observations.iter().enumerate() {
        let Some(d) = obs.depth_meas else {
            continue;
        };
        let (Some(kf), Some(p)) = (keyframes.get(obs.pose_idx), points.get(obs.point_idx)) else {
            continue;
        };
        let z = kf.pose.transform_point(p).z;
        let row = &mut rows[obs.point_idx];
        if z <= 0.0 || z < depth_gate_bound(d, factor) {
            row.0 = true;
        } else {
            row.1.push((o, d, obs.depth_sigma as f64));
        }
    }
    let mut moved = 0;
    for (j, (blocked, mut gated)) in rows.into_iter().enumerate() {
        if blocked || !point_free[j] || gated.is_empty() {
            continue;
        }
        // Best measured first; ties keep observation order.
        gated.sort_by(|a, b| a.2.total_cmp(&b.2));
        // The landmark moved along `o`'s ray to its measured depth `d`.
        let candidate_of = |(o, d, _): GatedDepthRow| {
            let pose = &keyframes[observations[o].pose_idx].pose;
            let p_cam = pose.transform_point(&points[j]);
            (
                pose.untransform_point(&(p_cam * (d as f64 / p_cam.z))),
                p_cam.z,
            )
        };
        let corroborated = |(c, _, sigma): GatedDepthRow, candidate: &Vec3F64| {
            gated
                .iter()
                .filter(|row| row.0 != c)
                .any(|&(o, d_o, sigma_o)| {
                    let z_o = keyframes[observations[o].pose_idx]
                        .pose
                        .transform_point(candidate)
                        .z;
                    let tolerance =
                        RESEED_AGREEMENT_SIGMAS * (sigma * sigma + sigma_o * sigma_o).sqrt();
                    (z_o - d_o as f64).abs() <= tolerance
                })
        };
        // Each gated row in turn, so one bad best row cannot veto two rows
        // that agree with each other; failing that, the best row alone if
        // the landmark's depth is implausible.
        let reseed = gated
            .iter()
            .find_map(|&row| {
                let (candidate, _) = candidate_of(row);
                corroborated(row, &candidate).then_some(candidate)
            })
            .or_else(|| {
                let best = gated[0];
                let (candidate, z) = candidate_of(best);
                let bound = depth_gate_bound(best.1, factor);
                (z > RESEED_UNCORROBORATED_FACTOR * bound).then_some(candidate)
            });
        if let Some(candidate) = reseed {
            points[j] = candidate;
            moved += 1;
        }
    }
    moved
}

/// Whether each observation's stereo depth row enters the solve, and how many
/// were gated (see [`ViBaParams::depth_gate_factor`]).
fn depth_gate(
    keyframes: &[ViBaKeyframe],
    points: &[Vec3F64],
    observations: &[BaObservation],
    factor: f64,
) -> (Vec<bool>, usize) {
    let mut gated = 0;
    let keep = observations
        .iter()
        .map(|obs| {
            let Some(d) = obs.depth_meas else {
                return false;
            };
            let (Some(kf), Some(p)) = (keyframes.get(obs.pose_idx), points.get(obs.point_idx))
            else {
                return false;
            };
            let z = kf.pose.transform_point(p).z;
            let keep = z > 0.0 && z < depth_gate_bound(d, factor);
            gated += usize::from(!keep);
            keep
        })
        .collect();
    (keep, gated)
}

/// Indices of the observations whose landmark is in front of the observing
/// camera in `before` and not in `after` (camera depth `<= 0`).
#[cfg(test)]
fn cheirality_flips(
    observations: &[BaObservation],
    views: ObservationViews<'_>,
    before: (&[ViBaKeyframe], &[Vec3F64]),
    after: (&[ViBaKeyframe], &[Vec3F64]),
) -> Vec<usize> {
    cheirality_flips_across(observations, (views, views), before, after)
}

/// [`cheirality_flips`] with the rig views of each state: a calibrated
/// trial turns its secondary cameras.
fn cheirality_flips_across(
    observations: &[BaObservation],
    (views_before, views_after): (ObservationViews<'_>, ObservationViews<'_>),
    before: (&[ViBaKeyframe], &[Vec3F64]),
    after: (&[ViBaKeyframe], &[Vec3F64]),
) -> Vec<usize> {
    let depth = |views: ObservationViews<'_>,
                 (kfs, xyz): (&[ViBaKeyframe], &[Vec3F64]),
                 o: usize,
                 obs: &BaObservation| {
        views
            .pose(o, &kfs[obs.pose_idx].pose)
            .transform_point(&xyz[obs.point_idx])
            .z
    };
    observations
        .iter()
        .enumerate()
        .filter(|(_, obs)| obs.pose_idx < before.0.len() && obs.point_idx < before.1.len())
        .filter(|&(o, obs)| {
            depth(views_before, before, o, obs) > 0.0 && depth(views_after, after, o, obs) <= 0.0
        })
        .map(|(o, _)| o)
        .collect()
}

/// What the cheirality check made of a trial step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CheiralityOutcome {
    /// Free landmarks whose step was undone in the trial state.
    points_held: usize,
    /// Whether the step must be refused: after the holds, an observation
    /// that is a Huber inlier at the linearization point still flips.
    refuse: bool,
}

/// Keeps a trial step's landmarks in front of the cameras that observe them,
/// one landmark at a time. A free landmark (`point_local >= 0`) with an
/// observation that flips gets its old position back in `after_xyz`; a flip
/// left after that comes from the camera motion and refuses the step only if
/// that observation is a Huber inlier (`inlier`, per observation, at the
/// linearization point). An outlier's flip is accepted: its reprojection is
/// already Huber-bounded, and refusing it would stall the whole window on one
/// mismatched association.
fn enforce_cheirality(
    observations: &[BaObservation],
    views: ObservationViews<'_>,
    inlier: &[bool],
    point_local: &[i64],
    before: (&[ViBaKeyframe], &[Vec3F64]),
    after_kfs: &[ViBaKeyframe],
    after_xyz: &mut [Vec3F64],
) -> CheiralityOutcome {
    enforce_cheirality_across(
        observations,
        (views, views),
        (inlier, point_local),
        before,
        after_kfs,
        after_xyz,
    )
}

/// [`enforce_cheirality`] with the rig views of each state.
fn enforce_cheirality_across(
    observations: &[BaObservation],
    views: (ObservationViews<'_>, ObservationViews<'_>),
    (inlier, point_local): (&[bool], &[i64]),
    before: (&[ViBaKeyframe], &[Vec3F64]),
    after_kfs: &[ViBaKeyframe],
    after_xyz: &mut [Vec3F64],
) -> CheiralityOutcome {
    let mut points_held = 0;
    for o in cheirality_flips_across(observations, views, before, (after_kfs, after_xyz)) {
        let j = observations[o].point_idx;
        if point_local[j] >= 0 && after_xyz[j] != before.1[j] {
            after_xyz[j] = before.1[j];
            points_held += 1;
        }
    }
    let refuse = cheirality_flips_across(observations, views, before, (after_kfs, after_xyz))
        .into_iter()
        .any(|o| inlier[o]);
    CheiralityOutcome {
        points_held,
        refuse,
    }
}

/// Marquardt-damps each 3×3 point block in place, `C + λ·diag(C)`, as the
/// keyframe system is damped. A landmark seen from one viewpoint has a rank-2
/// C (no curvature along its ray); undamped, its inverse sends the point step
/// out along the ray by whatever round-off left there. Damping bounds the
/// step, not the depth: λ falls to its floor on accepted steps, so a
/// depth-free landmark still drifts along its ray across windows.
fn damp_point_blocks(c_blocks: &mut [SMatF64<3, 3>], lambda: f64) {
    for cb in c_blocks {
        for d in 0..3 {
            cb[(d, d)] += lambda * cb[(d, d)].max(MIN_DAMPING_FLOOR);
        }
    }
}

// ── Reprojection residual/Jacobian ────────────────────────────────────────
// Reprojection factor algebra shared with kornia_3d's visual-only BA; kept
// here in f32 for the Schur assembly below.

/// Computes (residual, J_pose 2×6, J_point 2×3) at the current state, matching
/// `kornia_3d::ba::ReprojFactor`. Jacobian layout (row-major flat):
///   J_pose[0..6]:  [du/dρ, du/dω]   J_pose[6..12]: [dv/dρ, dv/dω]
///   J_point[0..3]: [du/dxyz]        J_point[3..6]: [dv/dxyz]
fn residual_and_jacobians(
    pose: &SE3F32,
    point_w: &Vec3F64,
    pixel: [f32; 2],
    camera: &PinholeCamera,
) -> ([f32; 2], [f32; 12], [f32; 6]) {
    let fx = camera.fx as f32;
    let fy = camera.fy as f32;
    let cx = camera.cx as f32;
    let cy = camera.cy as f32;

    let pw = vec3_to_f32(*point_w);
    let pc = *pose * pw;
    let z = if pc.z.abs() < MIN_Z {
        if pc.z >= 0.0 { MIN_Z } else { -MIN_Z }
    } else {
        pc.z
    };
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;

    let u = fx * pc.x * inv_z + cx;
    let v = fy * pc.y * inv_z + cy;
    let r = [u - pixel[0], v - pixel[1]];

    // J_proj row coefficients (∂[u; v] / ∂[X_c]).
    let a0 = fx * inv_z;
    let a2 = -fx * pc.x * inv_z2;
    let b1 = fy * inv_z;
    let b2 = -fy * pc.y * inv_z2;

    // Rotation matrix elements (R: world→cam).
    let rm = pose.r.matrix();
    let r00 = rm.col(0).x;
    let r01 = rm.col(1).x;
    let r02 = rm.col(2).x;
    let r10 = rm.col(0).y;
    let r11 = rm.col(1).y;
    let r12 = rm.col(2).y;
    let r20 = rm.col(0).z;
    let r21 = rm.col(1).z;
    let r22 = rm.col(2).z;

    let (px, py, pz) = (pw.x, pw.y, pw.z);

    // S = -R · skew(p_w) — for the omega part.
    let s00 = -pz * r01 + py * r02;
    let s10 = -pz * r11 + py * r12;
    let s20 = -pz * r21 + py * r22;

    let s01 = pz * r00 - px * r02;
    let s11 = pz * r10 - px * r12;
    let s21 = pz * r20 - px * r22;

    let s02 = -py * r00 + px * r01;
    let s12 = -py * r10 + px * r11;
    let s22 = -py * r20 + px * r21;

    // J_pt = J_proj · R (3 cols).
    let jpt_00 = a0 * r00 + a2 * r20;
    let jpt_01 = a0 * r01 + a2 * r21;
    let jpt_02 = a0 * r02 + a2 * r22;
    let jpt_10 = b1 * r10 + b2 * r20;
    let jpt_11 = b1 * r11 + b2 * r21;
    let jpt_12 = b1 * r12 + b2 * r22;

    // J_omega = J_proj · S (3 cols).
    let jom_00 = a0 * s00 + a2 * s20;
    let jom_01 = a0 * s01 + a2 * s21;
    let jom_02 = a0 * s02 + a2 * s22;
    let jom_10 = b1 * s10 + b2 * s20;
    let jom_11 = b1 * s11 + b2 * s21;
    let jom_12 = b1 * s12 + b2 * s22;

    // Layout J_pose 2×6 row-major: [ρ(3) | ω(3)] per row.
    let j_pose: [f32; 12] = [
        jpt_00, jpt_01, jpt_02, jom_00, jom_01, jom_02, jpt_10, jpt_11, jpt_12, jom_10, jom_11,
        jom_12,
    ];
    // J_point 2×3 row-major.
    let j_point: [f32; 6] = [jpt_00, jpt_01, jpt_02, jpt_10, jpt_11, jpt_12];

    (r, j_pose, j_point)
}

/// Depth (stereo Z) residual and Jacobian, in f64, w.r.t. pose (SE3 tangent
/// `[ρ|ω]`) and world point. Mirrors the rotation-row-2 algebra in
/// [`residual_and_jacobians`] (see there for the `S = -R·skew(p_w)`
/// derivation) applied to the scalar predicted-depth observation
/// `BaObservation::depth_meas` carries for stereo keyframes.
///
/// Without this term stereo+IMU local BA has nothing anchoring absolute scale
/// beyond the IMU factor's gravity magnitude in a 3-keyframe window; leaving
/// it out measured ~25% scale drift, where stereo-only BA (which uses it, as
/// `kornia_3d::ba_schur` does) stayed scale-consistent.
fn depth_residual_and_jacobian(
    pose: &SE3F32,
    point_w: &Vec3F64,
    d_meas: f64,
    sigma: f64,
) -> (f64, [f64; 6], [f64; 3]) {
    let pw = vec3_to_f32(*point_w);
    let pc = *pose * pw;
    let z_pred = if pc.z.abs() < MIN_Z {
        if pc.z >= 0.0 { MIN_Z } else { -MIN_Z }
    } else {
        pc.z
    } as f64;

    let inv_sigma = 1.0 / sigma;
    let r_z = (z_pred - d_meas) * inv_sigma;

    let rm = pose.r.matrix();
    let r20 = rm.col(0).z as f64;
    let r21 = rm.col(1).z as f64;
    let r22 = rm.col(2).z as f64;
    let (px, py, pz) = (point_w.x, point_w.y, point_w.z);
    // Row 2 of S = -R · skew(p_w).
    let s20 = -pz * r21 + py * r22;
    let s21 = pz * r20 - px * r22;
    let s22 = -py * r20 + px * r21;

    // Right perturbation `T · exp([ρ|ω])`: z = row 2 of `R (p_w + ρ + ω×p_w) + t`
    // to first order, so the translation part is row 2 of R, the same row the
    // point Jacobian takes (not `(0, 0, 1)`, which holds only for R = I).
    let j_pose = [
        r20 * inv_sigma,
        r21 * inv_sigma,
        r22 * inv_sigma,
        s20 * inv_sigma,
        s21 * inv_sigma,
        s22 * inv_sigma,
    ];
    let j_point = [r20 * inv_sigma, r21 * inv_sigma, r22 * inv_sigma];
    (r_z, j_pose, j_point)
}

/// Accumulate J_a^T · Ω · J_b into m_mat[row_base:, col_base:] (15×15 block).
/// If `update_rhs`, also subtract J_a^T · Ω · r from m_vec[row_base:].
#[allow(clippy::too_many_arguments)]
pub(super) fn accum_jt_omega_j(
    m_mat: &mut Mat<f64>,
    m_vec: &mut [f64],
    row_base: usize,
    col_base: usize,
    j_a: &Mat15F64,
    j_b: &Mat15F64,
    omega: &Mat15F64,
    res: &Vec15F64,
    update_rhs: bool,
) {
    let j_a_t = j_a.transpose();
    add_block(m_mat, row_base, col_base, &(j_a_t * (omega * j_b)));
    if update_rhs {
        sub_from(m_vec, row_base, &(j_a_t * (omega * res)));
    }
}

/// Huber weight and cost `½ρ(chi2)` of a reprojection or depth residual.
pub(crate) fn visual_huber(chi2: f64, chi2_threshold: f64) -> (f64, f64) {
    if chi2_threshold > 0.0 {
        (
            HuberKernel.weight(chi2, chi2_threshold),
            0.5 * HuberKernel.rho(chi2, chi2_threshold),
        )
    } else {
        (1.0, 0.5 * chi2)
    }
}

/// [`preintegration::information`], warning when the navigation covariance
/// is singular: the first time always (it is a fault in the IMU input, not
/// chatter), the rest only under KORNIA_SLAM_DEBUG, as it can recur every
/// solve.
pub(super) fn imu_information_matrix(pim: &PreintegratedImu, weight: f64) -> Mat15F64 {
    let info = preintegration::information(pim, weight);
    if info.diagonal_fallback {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "kornia-slam: [vi_ba] WARNING: 9×9 IMU covariance singular, using diagonal \
                 fallback (further occurrences only with KORNIA_SLAM_DEBUG)"
            );
        } else {
            debug_eprintln!(
                "[vi_ba] WARNING: 9×9 IMU covariance singular, using diagonal fallback"
            );
        }
    }
    info.omega
}

/// Inverse of a point block, refused as singular below `|det| < 1e-20`
/// rather than only at an exact zero.
fn invert_point_block(c: &SMatF64<3, 3>) -> Option<SMatF64<3, 3>> {
    if c.determinant().abs() < 1e-20 {
        return None;
    }
    c.try_inverse()
}

/// Adds `block` into `m_mat` with its top-left entry at (`row0`, `col0`).
fn add_block<const R: usize, const C: usize>(
    m_mat: &mut Mat<f64>,
    row0: usize,
    col0: usize,
    block: &SMatF64<R, C>,
) {
    for c in 0..C {
        for r in 0..R {
            m_mat[(row0 + r, col0 + c)] += block[(r, c)];
        }
    }
}

/// Subtracts `v` from `m_vec[base..]`.
fn sub_from<const N: usize>(m_vec: &mut [f64], base: usize, v: &SVecF64<N>) {
    for (m, x) in m_vec[base..base + N].iter_mut().zip(v.iter()) {
        *m -= x;
    }
}

/// Norms of the rotation, velocity, position, gyro-bias and accel-bias
/// parts of an IMU residual.
fn imu_residual_norms(res: &Vec15F64) -> [f64; 5] {
    std::array::from_fn(|k| res.fixed_rows::<3>(3 * k).norm())
}

/// The visual (reprojection and depth) part of the Schur system: 6×6 pose
/// blocks A and gradients per free keyframe, 3×3 point blocks C and gradients
/// per free point, and the 6×3 couplings B grouped by free point.
struct VisualBlocks {
    a: Vec<Mat6F64>,
    g_pose: Vec<Vec6F64>,
    c: Vec<SMatF64<3, 3>>,
    g_point: Vec<SVecF64<3>>,
    b_by_point: Vec<Vec<(usize, SMatF64<6, 3>)>>,
}

impl VisualBlocks {
    fn new(n_free_kf: usize, n_free_pts: usize) -> Self {
        Self {
            a: vec![Mat6F64::zeros(); n_free_kf],
            g_pose: vec![Vec6F64::zeros(); n_free_kf],
            c: vec![SMatF64::zeros(); n_free_pts],
            g_point: vec![SVecF64::zeros(); n_free_pts],
            b_by_point: vec![Vec::new(); n_free_pts],
        }
    }

    /// Adds `M` whitened residual rows of one observation, for the free
    /// keyframe slot `pose` and free point slot `point`.
    fn add_rows<const M: usize>(
        &mut self,
        pose: Option<usize>,
        point: Option<usize>,
        j_pose: &SMatF64<M, 6>,
        j_point: &SMatF64<M, 3>,
        r: &SVecF64<M>,
    ) {
        let j_pose_t = j_pose.transpose();
        let j_point_t = j_point.transpose();
        if let Some(p) = pose {
            self.a[p] += j_pose_t * j_pose;
            self.g_pose[p] -= j_pose_t * r;
        }
        if let Some(x) = point {
            self.c[x] += j_point_t * j_point;
            self.g_point[x] -= j_point_t * r;
        }
        if let (Some(p), Some(x)) = (pose, point) {
            self.b_by_point[x].push((p, j_pose_t * j_point));
        }
    }
}

/// Validates the wheel edges and returns each one's information matrix.
fn wheel_information(edges: &[WheelOdomFactor], n_kf: usize) -> Result<Vec<Mat6F64>, ViBaError> {
    edges
        .iter()
        .enumerate()
        .map(|(k, edge)| {
            if edge.from_idx >= n_kf || edge.to_idx >= n_kf {
                return Err(ViBaError::WheelFactorOutOfRange(edge.from_idx, edge.to_idx));
            }
            // Its residual is a constant: nothing to constrain, so it is a
            // caller error rather than a factor.
            if edge.from_idx == edge.to_idx {
                return Err(ViBaError::WheelFactorSelfLoop(k));
            }
            // A NaN delta or extrinsic makes every cost NaN, so LM could
            // never accept a step; refuse it by name instead.
            if !(edge.extrinsics_finite()
                && edge.measurement.motion.delta.iter().all(|v| v.is_finite()))
            {
                return Err(ViBaError::NonFiniteWheelFactor(k));
            }
            if !edge.huber_valid() {
                return Err(ViBaError::InvalidWheelHuber(k));
            }
            edge.measurement
                .information()
                .ok_or(ViBaError::InvalidWheelCovariance(k))
        })
        .collect()
}

/// Wheel edges touch only the pose DOF (0..6) of each 15-DOF slot. With
/// `J_j = −J_i` every block is `±JᵀΩJ` and the gradients are `∓JᵀΩr`.
/// Returns the robustified cost.
fn accumulate_wheel_edges(
    m_mat: &mut Mat<f64>,
    m_vec: &mut [f64],
    kfs: &[ViBaKeyframe],
    kf_local: &[i64],
    edges: &[WheelOdomFactor],
    infos: &[Mat6F64],
) -> f64 {
    let mut cost = 0.0;
    for (edge, info) in edges.iter().zip(infos) {
        let (li, lj) = (kf_local[edge.from_idx], kf_local[edge.to_idx]);
        if li < 0 && lj < 0 {
            continue;
        }
        let (r, j) = wheel_odometry::residual_and_jacobian(
            &kfs[edge.from_idx].pose,
            &kfs[edge.to_idx].pose,
            edge,
        );
        let (w, c) = wheel_odometry::robust_weight_and_cost(&r, info, edge.huber_chi2);
        cost += c;
        accumulate_pose_pair(m_mat, m_vec, li, lj, &r, &j, info, w);
    }
    cost
}

/// Normal equations of a 6-row pose-pair residual with `J_j = −J_i`: every
/// block is `±w JᵀΩJ` and the gradients are `∓w JᵀΩr`, scattered over the
/// pose DOF (0..6) of each free slot (`l < 0` is a fixed keyframe).
#[allow(clippy::too_many_arguments)]
fn accumulate_pose_pair(
    m_mat: &mut Mat<f64>,
    m_vec: &mut [f64],
    li: i64,
    lj: i64,
    r: &Vec6F64,
    j: &Mat6F64,
    info: &Mat6F64,
    w: f64,
) {
    const KF_DOF: usize = 15;
    // JᵀΩ, with the robust weight folded in.
    let jt_omega = (j.transpose() * info) * w;
    let h = jt_omega * j;
    let g = jt_omega * r;

    let slots = [(li, 1.0), (lj, -1.0)];
    for &(l_row, s_row) in &slots {
        if l_row < 0 {
            continue;
        }
        let row0 = l_row as usize * KF_DOF;
        for a in 0..6 {
            m_vec[row0 + a] -= s_row * g[a];
        }
        for &(l_col, s_col) in &slots {
            if l_col < 0 {
                continue;
            }
            let col0 = l_col as usize * KF_DOF;
            for a in 0..6 {
                for b in 0..6 {
                    m_mat[(row0 + a, col0 + b)] += s_row * s_col * h[(a, b)];
                }
            }
        }
    }
}

/// Robustified wheel cost at a trial state, matching [`accumulate_wheel_edges`].
fn wheel_cost(
    kfs: &[ViBaKeyframe],
    kf_local: &[i64],
    edges: &[WheelOdomFactor],
    infos: &[Mat6F64],
) -> f64 {
    edges
        .iter()
        .zip(infos)
        .filter(|(edge, _)| kf_local[edge.from_idx] >= 0 || kf_local[edge.to_idx] >= 0)
        .map(|(edge, info)| {
            let (r, _) = wheel_odometry::residual_and_jacobian(
                &kfs[edge.from_idx].pose,
                &kfs[edge.to_idx].pose,
                edge,
            );
            wheel_odometry::robust_weight_and_cost(&r, info, edge.huber_chi2).1
        })
        .sum()
}

/// Validates the stationary edges and returns each one's information.
fn stationary_information(
    edges: &[StationaryFactor],
    n_kf: usize,
) -> Result<Vec<StationaryInfo>, ViBaError> {
    edges
        .iter()
        .enumerate()
        .map(|(k, edge)| {
            if edge.from_idx >= n_kf || edge.to_idx >= n_kf {
                return Err(ViBaError::StationaryFactorOutOfRange(
                    edge.from_idx,
                    edge.to_idx,
                ));
            }
            if !edge.is_valid() {
                return Err(ViBaError::InvalidStationaryFactor(k));
            }
            Ok(edge.information())
        })
        .collect()
}

/// One stationary edge's residual at the keyframe states `i` and `j`.
fn stationary_eval(
    edge: &StationaryFactor,
    info: &StationaryInfo,
    i: &ViBaKeyframe,
    j: &ViBaKeyframe,
) -> StationaryResidual {
    stationary::residual(edge, info, i.nav_state(), j.nav_state())
}

/// Stationary edges ([`kornia_factors::inertial::stationary`]). The pose rows
/// go through [`accumulate_pose_pair`]; the rest are linear with constant
/// Jacobians and are written directly (`m_vec −= JᵀΩr`, `m_mat += JᵀΩJ`):
///
/// * `v_i`, `v_j` (`J = I`, weight `w`): `H_vv += wΩ_v`, `m_v −= wΩ_v v`.
/// * bias walk `r = b_j − b_i` (`J_i = −I`, `J_j = I`): `H_ii = H_jj += W`,
///   `H_ij = H_ji −= W`, `m_i += W r`, `m_j −= W r`.
/// * mean gyro `r = ω̄ − (b_gi + b_gj)/2` (`J_i = J_j = −I/2`): every block
///   `+= G/4`, `m_i = m_j += G r / 2`.
///
/// A fixed endpoint's rows and columns are skipped, an edge with both ends
/// fixed entirely. Returns the robustified cost.
fn accumulate_stationary_edges(
    m_mat: &mut Mat<f64>,
    m_vec: &mut [f64],
    kfs: &[ViBaKeyframe],
    kf_local: &[i64],
    edges: &[StationaryFactor],
    infos: &[StationaryInfo],
) -> f64 {
    const KF_DOF: usize = 15;
    let mut cost = 0.0;
    for (edge, info) in edges.iter().zip(infos) {
        let (li, lj) = (kf_local[edge.from_idx], kf_local[edge.to_idx]);
        if li < 0 && lj < 0 {
            continue;
        }
        let e = stationary_eval(edge, info, &kfs[edge.from_idx], &kfs[edge.to_idx]);
        cost += e.cost;
        accumulate_pose_pair(
            m_mat,
            m_vec,
            li,
            lj,
            &e.pose,
            &e.pose_jacobian_i,
            &info.pose,
            e.weight,
        );
        let base = |l: i64| (l >= 0).then(|| l as usize * KF_DOF);
        let (bi, bj) = (base(li), base(lj));
        let wv = e.weight * info.velocity;
        for (b, v) in [(bi, e.velocity_i), (bj, e.velocity_j)] {
            let Some(b) = b else { continue };
            for (d, x) in [v.x, v.y, v.z].into_iter().enumerate() {
                m_mat[(b + 6 + d, b + 6 + d)] += wv;
                m_vec[b + 6 + d] -= wv * x;
            }
        }
        for (offset, weight, r) in [
            (9, info.gyro_bias, e.gyro_bias),
            (12, info.accel_bias, e.accel_bias),
        ] {
            for (d, x) in [r.x, r.y, r.z].into_iter().enumerate() {
                if let Some(bi) = bi {
                    m_mat[(bi + offset + d, bi + offset + d)] += weight;
                    m_vec[bi + offset + d] += weight * x;
                }
                if let Some(bj) = bj {
                    m_mat[(bj + offset + d, bj + offset + d)] += weight;
                    m_vec[bj + offset + d] -= weight * x;
                }
                if let (Some(bi), Some(bj)) = (bi, bj) {
                    m_mat[(bi + offset + d, bj + offset + d)] -= weight;
                    m_mat[(bj + offset + d, bi + offset + d)] -= weight;
                }
            }
        }
        if let (Some((_, g)), Some(r)) = (info.gyro_mean, e.gyro_mean) {
            for (d, x) in [r.x, r.y, r.z].into_iter().enumerate() {
                for row in [bi, bj].into_iter().flatten() {
                    m_vec[row + 9 + d] += 0.5 * g * x;
                    for col in [bi, bj].into_iter().flatten() {
                        m_mat[(row + 9 + d, col + 9 + d)] += 0.25 * g;
                    }
                }
            }
        }
    }
    cost
}

/// Robustified stationary cost at a trial state, matching
/// [`accumulate_stationary_edges`].
fn stationary_cost(
    kfs: &[ViBaKeyframe],
    kf_local: &[i64],
    edges: &[StationaryFactor],
    infos: &[StationaryInfo],
) -> f64 {
    edges
        .iter()
        .zip(infos)
        .filter(|(edge, _)| kf_local[edge.from_idx] >= 0 || kf_local[edge.to_idx] >= 0)
        .map(|(edge, info)| {
            stationary_eval(edge, info, &kfs[edge.from_idx], &kfs[edge.to_idx]).cost
        })
        .sum()
}

/// The edge from a permanently-fixed keyframe into the active window.
fn is_boundary_edge(edge: &ImuFactor, kf_local: &[i64]) -> bool {
    kf_local[edge.from_idx] < 0 && kf_local[edge.to_idx] >= 0
}

/// The keyframe slot a marginal prior replaces the boundary edge on, when
/// `Marginal` is asked for with a prior: the free endpoint of the boundary
/// edge into the oldest active keyframe. Another edge from a fixed keyframe
/// into the window is independent information and stays.
fn prior_slot(params: &ViBaParams, imu_edges: &[ImuFactor], kf_local: &[i64]) -> Option<usize> {
    if !matches!(params.boundary, BoundaryPrior::Marginal(_)) || params.prior.is_none() {
        return None;
    }
    imu_edges
        .iter()
        .filter(|edge| is_boundary_edge(edge, kf_local))
        .map(|edge| edge.to_idx)
        .min()
}

/// Whether `edge` is the boundary edge the prior on `slot` stands in for.
fn replaced_by_prior(edge: &ImuFactor, kf_local: &[i64], slot: Option<usize>) -> bool {
    slot == Some(edge.to_idx) && is_boundary_edge(edge, kf_local)
}

/// What a build of the reduced system reads and never changes.
#[derive(Clone, Copy)]
struct SystemInputs<'a> {
    observations: &'a [BaObservation],
    depth_on: &'a [bool],
    views: ObservationViews<'a>,
    camera: &'a PinholeCamera,
    params: &'a ViBaParams,
    kf_local: &'a [i64],
    point_local: &'a [i64],
    n_free_kf: usize,
    n_free_pts: usize,
    imu_edges: &'a [ImuFactor],
    wheel_edges: &'a [WheelOdomFactor],
    wheel_info: &'a [Mat6F64],
    stationary_edges: &'a [StationaryFactor],
    stationary_info: &'a [StationaryInfo],
    /// The marginal prior and its keyframe slot; it stands in for the
    /// boundary edge.
    prior: Option<(usize, &'a MarginalPrior)>,
}

/// The state a build linearizes at.
#[derive(Clone, Copy)]
struct SystemState<'s> {
    kfs: &'s [ViBaKeyframe],
    se3s: &'s [SE3F32],
    xyz: &'s [Vec3F64],
}

/// The reduced keyframe system of one linearization, before LM damping of
/// the keyframe block, and what back-substitution needs from the points.
struct ReducedSystem {
    m_mat: Mat<f64>,
    m_vec: Vec<f64>,
    vis: VisualBlocks,
    c_inv: Vec<Option<SMatF64<3, 3>>>,
    cost: f64,
}

/// Builds the reduced system at `state`, the point blocks damped by
/// `lambda`, and refreshes each observation's Huber inlier flag. The
/// observations of the free points `dropped_points` marks are left out.
fn build_reduced_system(
    inputs: &SystemInputs<'_>,
    state: &SystemState<'_>,
    lambda: f64,
    vis_inlier: &mut [bool],
    is_first_iter: bool,
    dropped_points: &[bool],
) -> ReducedSystem {
    const KF_DOF: usize = 15;
    let SystemInputs {
        observations,
        depth_on,
        views,
        camera,
        params,
        kf_local,
        point_local,
        n_free_kf,
        n_free_pts,
        imu_edges,
        wheel_edges,
        wheel_info,
        stationary_edges,
        stationary_info,
        prior,
    } = *inputs;
    let SystemState { kfs, se3s, xyz } = *state;
    let (n_kf, n_pts) = (kfs.len(), xyz.len());
    let skip_edge = |edge: &ImuFactor| replaced_by_prior(edge, kf_local, prior.map(|(i, _)| i));

    // ── 1. Schur blocks for visual residuals ─────────────────────────
    // The blocks of bundle_adjust_schur_with_priors, but A is 6×6 (pose
    // only) and is scattered into the 15×15 keyframe slot when building
    // m_mat.
    let mut vis = VisualBlocks::new(n_free_kf, n_free_pts);
    let mut cost_vis = 0.0f64;

    for (o, ((obs, &depth_row), inlier)) in observations
        .iter()
        .zip(depth_on)
        .zip(vis_inlier.iter_mut())
        .enumerate()
    {
        *inlier = false;
        if obs.pose_idx >= n_kf || obs.point_idx >= n_pts {
            continue;
        }
        let dropped = usize::try_from(point_local[obs.point_idx])
            .ok()
            .is_some_and(|x| dropped_points.get(x) == Some(&true));
        if dropped {
            continue;
        }

        let pose = &se3s[obs.pose_idx];
        let point = &xyz[obs.point_idx];
        let (obs_camera, obs_pose) = views.camera_pose(o, camera, pose);
        // residual_and_jacobians is f32 internally; cast results to f64.
        let (r_f32, jp_f32, jx_f32) =
            residual_and_jacobians(&obs_pose, point, obs.pixel, obs_camera);

        // Without sigmas no multiply at all, so unit weights keep their bits.
        let inv_sigma = params
            .observation_sigma_px
            .get(o)
            .map(|&sigma| 1.0 / f64::from(sigma));
        let whiten = |v: f32| inv_sigma.map_or(f64::from(v), |w| f64::from(v) * w);
        let r_raw = SVecF64::<2>::from_fn(|i, _| whiten(r_f32[i]));
        let chi2_vis = r_raw.norm_squared();
        *inlier = chi2_vis <= params.huber_reproj_px_sq;
        let (hw_vis, c_vis) = visual_huber(chi2_vis, params.huber_reproj_px_sq);
        cost_vis += c_vis;
        let sqrt_hw_vis = hw_vis.sqrt();
        let jp = SMatF64::<2, 6>::from_fn(|i, k| whiten(jp_f32[i * 6 + k]) * sqrt_hw_vis);
        let jx = SMatF64::<2, 3>::from_fn(|i, k| whiten(jx_f32[i * 3 + k]) * sqrt_hw_vis);

        let pli = usize::try_from(kf_local[obs.pose_idx]).ok();
        let xli = usize::try_from(point_local[obs.point_idx]).ok();
        vis.add_rows(pli, xli, &jp, &jx, &(r_raw * sqrt_hw_vis));

        // Depth residual (stereo metric anchor) — see
        // depth_residual_and_jacobian for why this matters here.
        if let Some(d_meas) = obs.depth_meas.filter(|_| depth_row) {
            let sigma = (obs.depth_sigma as f64).max(1e-6);
            let (r_z_raw, jpd_raw, jxd_raw) =
                depth_residual_and_jacobian(pose, point, d_meas as f64, sigma);
            let chi2_depth = r_z_raw * r_z_raw;
            let (hw_depth, c_depth) = visual_huber(chi2_depth, params.huber_depth_sigma_sq);
            cost_vis += c_depth;
            let sqrt_hw_depth = hw_depth.sqrt();
            let jpd = SMatF64::<1, 6>::from_row_slice(&jpd_raw) * sqrt_hw_depth;
            let jxd = SMatF64::<1, 3>::from_row_slice(&jxd_raw) * sqrt_hw_depth;
            let r_z = SVecF64::<1>::new(r_z_raw * sqrt_hw_depth);
            vis.add_rows(pli, xli, &jpd, &jxd, &r_z);
        }
    }

    // ── 2. Invert C blocks, build Schur-reduced system ───────────────
    // dim is 15*n_free_kf. Visual terms only touch the first 6 DOF of
    // each 15-DOF block; IMU terms fill the rest.
    let dim = n_free_kf * KF_DOF;
    let mut m_mat = Mat::<f64>::zeros(dim, dim);
    let mut m_vec = vec![0.0f64; dim];

    // Scatter A blocks into the upper-left 6×6 of each 15×15 slot.
    for (k, (ab, gp)) in vis.a.iter().zip(&vis.g_pose).enumerate() {
        let base = k * KF_DOF;
        add_block(&mut m_mat, base, base, ab);
        m_vec[base..(6 + base)].copy_from_slice(gp.as_slice());
    }

    // Schur point elimination: M -= B C⁻¹ Bᵀ,  m -= B C⁻¹ g_point.
    // Point back-substitution only needs the first 6 elements of each
    // keyframe's delta (pose DOF), so the B blocks are 6×3 as before.

    damp_point_blocks(&mut vis.c, lambda);
    let c_inv: Vec<Option<SMatF64<3, 3>>> = vis.c.iter().map(invert_point_block).collect();

    for ((b_for_j, ci), g_point) in vis.b_by_point.iter().zip(&c_inv).zip(&vis.g_point) {
        let Some(ci) = ci else {
            continue;
        };
        let bc: Vec<(usize, SMatF64<6, 3>)> =
            b_for_j.iter().map(|(i_loc, b)| (*i_loc, b * ci)).collect();

        for (i_loc, bc_block) in &bc {
            sub_from(&mut m_vec, i_loc * KF_DOF, &(bc_block * g_point));
        }
        for (i1_loc, bc1) in &bc {
            for (i2_loc, b2) in b_for_j {
                let s = bc1 * b2.transpose();
                add_block(&mut m_mat, i1_loc * KF_DOF, i2_loc * KF_DOF, &-s);
            }
        }
    }

    // ── 3. IMU normal equations ───────────────────────────────────────
    // Each edge contributes J_i^T Ω J_i, J_j^T Ω J_j (diagonal 15×15
    // blocks) and J_i^T Ω J_j, J_j^T Ω J_i (off-diagonal 15×15 blocks).
    let mut cost_imu = 0.0f64;

    for edge in imu_edges {
        let i = edge.from_idx;
        let j = edge.to_idx;
        let li = kf_local[i];
        let lj = kf_local[j];
        if (li < 0 && lj < 0) || skip_edge(edge) {
            continue;
        }

        let (res, ji, jj) = preintegration::residual_and_jacobians(
            kfs[i].nav_state(),
            kfs[j].nav_state(),
            &edge.preintegrated,
            &params.gravity,
            params.imu_t_bc.as_ref(),
        );

        let mut omega_raw = imu_information_matrix(&edge.preintegrated, params.imu_weight);
        // Boundary edge (from a permanently-fixed KF into the active window):
        // downweight so this window's estimate can't accumulate error onto a
        // value that will never be revisited. See `boundary_imu_info_scale` doc.
        if li < 0 && lj >= 0 {
            for x in omega_raw.iter_mut() {
                *x *= params.boundary_imu_info_scale;
            }
        }
        // Huber robustification: down-weight edges whose nav-block Mahalanobis
        // chi2 exceeds the threshold. This handles large residuals from rough
        // post-init velocity estimates without a fixed weight compromise.
        // Only the nav 9×9 sub-block (rows/cols 0-8) is scaled by `hw` — the
        // bias-random-walk 6×6 sub-block (rows/cols 9-14) is a separate,
        // uncorrelated measurement (see `imu_information_matrix`) that ORB-SLAM3
        // robustifies independently (EdgeInertial vs EdgeGyroRW/EdgeAccRW are
        // distinct g2o edges). Scaling it by the *nav* residual's outlier-ness
        // was silencing the one thing meant to resist a bad nav window explaining
        // itself away through bias, in exactly the windows where that matters.
        let (hw, c_imu) = preintegration::weight_and_cost(&res, &omega_raw, params.huber_imu_chi2);
        cost_imu += c_imu;
        let omega: Mat15F64 = {
            let mut o = omega_raw;
            let mut nav = o.fixed_view_mut::<9, 9>(0, 0);
            nav *= hw;
            o
        };

        if is_first_iter {
            let [nr, nv, np, nbg, nba] = imu_residual_norms(&res);
            let om_min = omega_raw
                .iter()
                .cloned()
                .filter(|&x| x > 0.0)
                .fold(f64::MAX, f64::min);
            let om_max = omega_raw.iter().cloned().fold(f64::MIN, f64::max);
            debug_eprintln!(
                "[vi_ba] edge {i}→{j}  dt={:.3}s  |r_R|={nr:.4e}  |r_v|={nv:.4e}  \
                    |r_p|={np:.4e}  |r_bg|={nbg:.4e}  |r_ba|={nba:.4e}  \
                    Ω∈[{om_min:.2e},{om_max:.2e}]  hw={hw:.4}",
                edge.preintegrated.dt,
            );
        }

        // Accumulate H_ii, g_i.
        if li >= 0 {
            let base_i = li as usize * KF_DOF;
            accum_jt_omega_j(
                &mut m_mat, &mut m_vec, base_i, base_i, &ji, &ji, &omega, &res, true,
            );
        }
        // Accumulate H_jj, g_j.
        if lj >= 0 {
            let base_j = lj as usize * KF_DOF;
            accum_jt_omega_j(
                &mut m_mat, &mut m_vec, base_j, base_j, &jj, &jj, &omega, &res, true,
            );
        }
        // Off-diagonal H_ij and H_ji (symmetric pair).
        if li >= 0 && lj >= 0 {
            let base_i = li as usize * KF_DOF;
            let base_j = lj as usize * KF_DOF;
            accum_jt_omega_j(
                &mut m_mat, &mut m_vec, base_i, base_j, &ji, &jj, &omega, &res, false,
            );
            accum_jt_omega_j(
                &mut m_mat, &mut m_vec, base_j, base_i, &jj, &ji, &omega, &res, false,
            );
        }
    }

    // ── 3b. Accel-bias magnitude prior (unary, per free keyframe) ────────
    // See ViBaParams::accel_bias_prior_weight doc. Deliberately not scaled
    // by any Huber weight — this is the one bias regularizer that must
    // hold even when nav residuals are bad.
    let mut cost_bias_prior = 0.0f64;
    if params.accel_bias_prior_weight > 0.0 {
        let w = params.accel_bias_prior_weight;
        for (i, kf) in kfs.iter().enumerate() {
            let li = kf_local[i];
            if li < 0 {
                continue;
            }
            let base = li as usize * KF_DOF;
            let ba = [kf.bias.accel.x, kf.bias.accel.y, kf.bias.accel.z];
            for d in 0..3 {
                m_mat[(base + 12 + d, base + 12 + d)] += w;
                m_vec[base + 12 + d] -= w * ba[d];
                cost_bias_prior += 0.5 * w * ba[d] * ba[d];
            }
        }
    }

    let cost_prior = prior.map_or(0.0, |(i, p)| {
        accumulate_prior(
            &mut m_mat,
            &mut m_vec,
            kf_local[i] as usize * KF_DOF,
            p,
            &kfs[i],
        )
    });

    let cost_wheel = accumulate_wheel_edges(
        &mut m_mat,
        &mut m_vec,
        kfs,
        kf_local,
        wheel_edges,
        wheel_info,
    );

    let cost_stationary = accumulate_stationary_edges(
        &mut m_mat,
        &mut m_vec,
        kfs,
        kf_local,
        stationary_edges,
        stationary_info,
    );

    ReducedSystem {
        m_mat,
        m_vec,
        vis,
        c_inv,
        cost: cost_vis + cost_imu + cost_bias_prior + cost_wheel + cost_stationary + cost_prior,
    }
}

/// Visual-inertial bundle adjustment via dense Schur-complement reduction.
///
/// Jointly optimises keyframe poses, velocities, and IMU biases (15 DOF each)
/// together with 3D landmark positions, connected by reprojection factors,
/// IMU preintegration factors, optional wheel-odometry factors and optional
/// stationary factors ([`StationaryFactor`], indexed by keyframe slot; pass
/// `&[]` for none — the solve is then unchanged, bit for bit).
///
/// The Schur trick marginalises points exactly as in pure BA. After point
/// elimination, IMU edge normal equations are added directly to the reduced
/// 15P × 15P camera system before Cholesky solve. This matches Ceres's
/// DENSE_SCHUR strategy as used in ORB-SLAM3.
///
/// # Gauge freedom
/// Fix at least one keyframe (`fixed = true`) to anchor the metric scale and
/// world frame. The first keyframe is the natural choice.
#[allow(clippy::too_many_arguments)]
pub fn visual_inertial_bundle_adjust(
    keyframes: &[ViBaKeyframe],
    points: &[Vec3F64],
    observations: &[BaObservation],
    imu_edges: &[ImuFactor],
    wheel_edges: &[WheelOdomFactor],
    stationary_edges: &[StationaryFactor],
    camera: &PinholeCamera,
    params: &ViBaParams,
) -> Result<ViBaResult, ViBaError> {
    const KF_DOF: usize = 15; // keyframe dimensions

    // NaN would gate (and first re-seed) every depth row; 0 or less would
    // gate every correct one. +inf is the documented "no upper bound".
    if params.depth_gate_factor.is_nan() || params.depth_gate_factor <= 0.0 {
        return Err(ViBaError::InvalidDepthGateFactor(params.depth_gate_factor));
    }
    let sigmas = &params.observation_sigma_px;
    if !sigmas.is_empty()
        && (sigmas.len() != observations.len()
            || !sigmas
                .iter()
                .all(|s| s.is_finite() && *s >= MIN_OBSERVATION_SIGMA_PX))
    {
        return Err(ViBaError::InvalidObservationSigma {
            len: sigmas.len(),
            observations: observations.len(),
        });
    }

    let n_kf = keyframes.len();
    let n_pts = points.len();
    let views = ObservationViews::new(params);

    // ── Index maps: free keyframes and free points ────────────────────────
    // A keyframe is free if it is not marked fixed AND appears in at least
    // one observation, IMU or wheel edge (otherwise it has no gradient, and we
    // skip it to avoid rank deficiency).

    let mut kf_touched = vec![false; n_kf];
    for obs in observations {
        if obs.pose_idx < n_kf {
            kf_touched[obs.pose_idx] = true;
        }
    }

    for edge in imu_edges {
        if edge.from_idx < n_kf {
            kf_touched[edge.from_idx] = true;
        }
        if edge.to_idx < n_kf {
            kf_touched[edge.to_idx] = true;
        }
    }
    for (from, to) in wheel_edges
        .iter()
        .map(|e| (e.from_idx, e.to_idx))
        .chain(stationary_edges.iter().map(|e| (e.from_idx, e.to_idx)))
    {
        for idx in [from, to] {
            if idx < n_kf {
                kf_touched[idx] = true;
            }
        }
    }

    let kf_local: Vec<i64> = {
        let mut v = vec![-1i64; n_kf];
        let mut next = 0i64;
        for i in 0..n_kf {
            if kf_touched[i] && !keyframes[i].fixed {
                v[i] = next;
                next += 1;
            }
        }
        v
    };

    let point_local: Vec<i64> = {
        let mut v = vec![-1i64; n_pts];
        let mut next = 0i64;
        for obs in observations {
            if obs.point_idx < n_pts && !obs.fixed_point && v[obs.point_idx] < 0 {
                v[obs.point_idx] = next;
                next += 1;
            }
        }
        v
    };

    let n_free_kf = kf_local.iter().filter(|&&x| x >= 0).count();
    let n_free_pts = point_local.iter().filter(|&&x| x >= 0).count();

    let wheel_info = wheel_information(wheel_edges, n_kf)?;
    let stationary_info = stationary_information(stationary_edges, n_kf)?;
    if n_free_kf == 0 {
        return Err(ViBaError::NoFreeVariables);
    }

    // Validate IMU edge indices.
    for edge in imu_edges {
        if edge.from_idx >= n_kf || edge.to_idx >= n_kf {
            return Err(ViBaError::ImuFactorOutOfRange(edge.from_idx, edge.to_idx));
        }
    }

    // ── Mutable state (f64 throughout — IMU needs the precision) ─────────
    let mut kfs: Vec<ViBaKeyframe> = keyframes.to_vec();
    let mut xyz: Vec<Vec3F64> = points.to_vec();
    // SE3F32 mirrors for the reprojection Jacobian (matches residual_and_jacobians).
    let mut se3s: Vec<SE3F32> = kfs.iter().map(|kf| pose_to_se3(&kf.pose)).collect();

    let point_free: Vec<bool> = point_local.iter().map(|&j| j >= 0).collect();
    let points_reseeded = reseed_walked_landmarks(
        keyframes,
        &mut xyz,
        observations,
        &point_free,
        params.depth_gate_factor,
    );
    let (depth_on, depth_rows_gated) =
        depth_gate(keyframes, &xyz, observations, params.depth_gate_factor);
    let prior = prior_slot(params, imu_edges, &kf_local).zip(params.prior.as_ref());
    let skip_edge = |edge: &ImuFactor| replaced_by_prior(edge, &kf_local, prior.map(|(i, _)| i));

    let mut lambda = params.initial_lambda;
    let mut iters_done = 0usize;
    let mut converged = false;
    let mut final_cost = f64::MAX;
    let mut initial_cost = f64::MAX;
    let mut cheirality_rejections = 0usize;
    let mut cheirality_points_held = 0usize;
    // Whether each observation's reprojection is a Huber inlier at the
    // current linearization point (refreshed by every system build).
    let mut vis_inlier = vec![false; observations.len()];

    let inputs = SystemInputs {
        observations,
        depth_on: &depth_on,
        views,
        camera,
        params,
        kf_local: &kf_local,
        point_local: &point_local,
        n_free_kf,
        n_free_pts,
        imu_edges,
        wheel_edges,
        wheel_info: &wheel_info,
        stationary_edges,
        stationary_info: &stationary_info,
        prior,
    };

    // faer's global parallelism, as `Mat::llt` reads it; buffers reused
    // across iterations.
    let mut dense = DenseLlt::new(n_free_kf * KF_DOF, faer::get_global_parallelism());
    for _iter in 0..params.max_iterations {
        iters_done += 1;
        let is_first_iter = iters_done == 1;

        let state = SystemState {
            kfs: &kfs,
            se3s: &se3s,
            xyz: &xyz,
        };
        let ReducedSystem {
            mut m_mat,
            m_vec,
            vis,
            c_inv,
            cost: cost_f64,
        } = build_reduced_system(&inputs, &state, lambda, &mut vis_inlier, is_first_iter, &[]);
        let dim = n_free_kf * KF_DOF;
        if initial_cost == f64::MAX {
            initial_cost = cost_f64;
        }
        let cost = cost_f64 as f32;

        // ── 4. LM damping on full 15P system, then Cholesky ──────────────
        // Damping goes on AFTER IMU terms so every diagonal entry sees it.
        // Scale it by each diagonal's own magnitude (the classic Marquardt
        // variant) rather than adding a bare `lambda`: this system mixes
        // pixel-space visual curvature (~1e2-1e4) with IMU information
        // entries spanning several more orders of magnitude — bias blocks
        // in particular land around ~1e9-1e10 here, since
        // imu_information_matrix inverts a bias-random-walk covariance
        // that's tiny over a single ~0.1-0.4s keyframe interval. A fixed
        // additive lambda is negligible next to a ~1e9 diagonal but can
        // dominate a ~1e2 one, so no single value can regularize both
        // regimes — this was leaving every VI-BA call unable to converge
        // within the iteration budget (observed 0/2319 conv=true across a
        // full EuRoC run). Scaling by the diagonal itself keeps damping
        // proportionate regardless of a DOF's native units; the floor
        // guards DOFs an untouched free keyframe leaves at exactly zero
        // (e.g. velocity/bias when it has no IMU edge in this window).
        for d in 0..dim {
            let diag = m_mat[(d, d)].max(MIN_DAMPING_FLOOR);
            m_mat[(d, d)] += lambda * diag;
        }

        // Symmetrize (should already be symmetric to roundoff).
        for i in 0..dim {
            for j in (i + 1)..dim {
                let avg = 0.5 * (m_mat[(i, j)] + m_mat[(j, i)]);
                m_mat[(i, j)] = avg;
                m_mat[(j, i)] = avg;
            }
        }

        let Some(rhs) = m_vec.get(..dim) else {
            return Err(ViBaError::CholeskyFailed(format!(
                "reduced right-hand side has {} of {dim} rows",
                m_vec.len()
            )));
        };
        let d_full: Vec<f64> = match dense.factor(&m_mat).and_then(|()| dense.solve_column(rhs)) {
            Ok(d) => d.to_vec(),
            Err(e) => {
                lambda *= 10.0;
                if lambda > 1e10 {
                    return Err(ViBaError::CholeskyFailed(format!("{e:?}")));
                }
                continue;
            }
        };

        // ── 5. Point back-substitution (uses pose-DOF slice only) ────────
        let mut d_point = vec![SVecF64::<3>::zeros(); n_free_pts];
        for (((b_for_j, ci), g_point), dx) in vis
            .b_by_point
            .iter()
            .zip(&c_inv)
            .zip(&vis.g_point)
            .zip(&mut d_point)
        {
            let Some(ci) = ci else {
                continue;
            };
            let mut rhs = *g_point;
            for (i_loc, b_block) in b_for_j {
                let base = i_loc * KF_DOF;
                let d_pose = Vec6F64::from_column_slice(&d_full[base..base + 6]);
                rhs -= b_block.transpose() * d_pose;
            }
            *dx = ci * rhs;
        }

        // ── 6. Trial retraction ───────────────────────────────────────────
        let mut kfs_trial = kfs.clone();
        let mut se3s_trial = se3s.clone();

        for i in 0..n_kf {
            let li = kf_local[i];
            if li < 0 {
                continue;
            }
            let base = li as usize * KF_DOF;

            // Pose delta: first 6 elements [ρ(3)|ω(3)].
            let pose_delta: [f32; 6] = std::array::from_fn(|k| d_full[base + k] as f32);
            let new_se3 = se3s[i].retract(&pose_delta);
            se3s_trial[i] = new_se3;
            kfs_trial[i].pose = se3_to_pose(&new_se3);

            // Velocity: additive.
            kfs_trial[i].velocity.x += d_full[base + 6];
            kfs_trial[i].velocity.y += d_full[base + 7];
            kfs_trial[i].velocity.z += d_full[base + 8];

            // Bias: additive.
            kfs_trial[i].bias.gyro.x += d_full[base + 9];
            kfs_trial[i].bias.gyro.y += d_full[base + 10];
            kfs_trial[i].bias.gyro.z += d_full[base + 11];
            kfs_trial[i].bias.accel.x += d_full[base + 12];
            kfs_trial[i].bias.accel.y += d_full[base + 13];
            kfs_trial[i].bias.accel.z += d_full[base + 14];
        }

        let mut xyz_trial = xyz.clone();
        for i in 0..n_pts {
            let xli = point_local[i];
            if xli < 0 {
                continue;
            }
            let dp = d_point[xli as usize];
            xyz_trial[i].x += dp[0];
            xyz_trial[i].y += dp[1];
            xyz_trial[i].z += dp[2];
        }

        // A step that puts an observed landmark behind its camera is not a
        // better fit, whatever the cost says: the projection clamps such a
        // depth (MIN_Z), so the cost no longer describes it. Hold the
        // landmarks whose own step does it; a step whose camera motion still
        // does it to an inlier observation counts as a cost increase.
        let cheirality = enforce_cheirality(
            observations,
            views,
            &vis_inlier,
            &point_local,
            (&kfs, &xyz),
            &kfs_trial,
            &mut xyz_trial,
        );
        cheirality_points_held += cheirality.points_held;
        if cheirality.refuse {
            cheirality_rejections += 1;
            lambda *= 10.0;
            if lambda > 1e10 {
                break;
            }
            continue;
        }

        // ── 7. Trial cost (visual + IMU) ─────────────────────────────────
        let mut new_cost_vis = 0.0f64;
        for (o, (obs, &depth_row)) in observations.iter().zip(&depth_on).enumerate() {
            if obs.pose_idx >= n_kf || obs.point_idx >= n_pts {
                continue;
            }
            let (obs_camera, obs_pose) = views.camera_pose(o, camera, &se3s_trial[obs.pose_idx]);
            let (r_f32, _, _) =
                residual_and_jacobians(&obs_pose, &xyz_trial[obs.point_idx], obs.pixel, obs_camera);
            let mut chi2_vis = (r_f32[0] * r_f32[0] + r_f32[1] * r_f32[1]) as f64;
            if let Some(&sigma) = params.observation_sigma_px.get(o) {
                chi2_vis /= f64::from(sigma).powi(2);
            }
            new_cost_vis += visual_huber(chi2_vis, params.huber_reproj_px_sq).1;

            if let Some(d_meas) = obs.depth_meas.filter(|_| depth_row) {
                let sigma = (obs.depth_sigma as f64).max(1e-6);
                let (r_z, _, _) = depth_residual_and_jacobian(
                    &se3s_trial[obs.pose_idx],
                    &xyz_trial[obs.point_idx],
                    d_meas as f64,
                    sigma,
                );
                new_cost_vis += visual_huber(r_z * r_z, params.huber_depth_sigma_sq).1;
            }
        }
        let mut new_cost_imu = 0.0f64;
        for edge in imu_edges {
            let i = edge.from_idx;
            let j = edge.to_idx;
            if (kf_local[i] < 0 && kf_local[j] < 0) || skip_edge(edge) {
                continue;
            }
            let (res, _, _) = preintegration::residual_and_jacobians(
                kfs_trial[i].nav_state(),
                kfs_trial[j].nav_state(),
                &edge.preintegrated,
                &params.gravity,
                params.imu_t_bc.as_ref(),
            );
            let mut omega_raw = imu_information_matrix(&edge.preintegrated, params.imu_weight);
            if kf_local[i] < 0 && kf_local[j] >= 0 {
                for x in omega_raw.iter_mut() {
                    *x *= params.boundary_imu_info_scale;
                }
            }
            new_cost_imu +=
                preintegration::weight_and_cost(&res, &omega_raw, params.huber_imu_chi2).1;
        }
        let mut new_cost_bias_prior = 0.0f64;
        if params.accel_bias_prior_weight > 0.0 {
            let w = params.accel_bias_prior_weight;
            for (i, kf) in kfs_trial.iter().enumerate() {
                if kf_local[i] < 0 {
                    continue;
                }
                let ba = &kf.bias.accel;
                new_cost_bias_prior += 0.5 * w * (ba.x * ba.x + ba.y * ba.y + ba.z * ba.z);
            }
        }
        let new_cost_wheel = wheel_cost(&kfs_trial, &kf_local, wheel_edges, &wheel_info);
        let new_cost_stationary =
            stationary_cost(&kfs_trial, &kf_local, stationary_edges, &stationary_info);
        let new_cost_prior = prior.map_or(0.0, |(i, p)| p.quadratic_cost(&kfs_trial[i]));
        let new_cost = (new_cost_vis
            + new_cost_imu
            + new_cost_bias_prior
            + new_cost_wheel
            + new_cost_stationary
            + new_cost_prior) as f32;

        // ── 8. LM accept / reject ─────────────────────────────────────────
        if new_cost < cost {
            let rel = if prior.is_some() {
                // Without its constant a prior's cost can be zero or negative;
                // the cost is ½χ² in whitened units, so 1 floors the scale.
                (cost - new_cost) as f64 / (cost as f64).abs().max(1.0)
            } else if cost > 1e-12 {
                (cost - new_cost) as f64 / cost as f64
            } else {
                0.0
            };
            kfs = kfs_trial;
            se3s = se3s_trial;
            xyz = xyz_trial;
            final_cost = new_cost as f64;
            lambda = (lambda / 3.0).max(1e-8);
            if rel < params.cost_tolerance {
                converged = true;
                break;
            }
        } else {
            lambda *= 10.0;
            if lambda > 1e10 {
                break;
            }
        }
    }

    let newest_marginal = if params.newest_marginal {
        let state = SystemState {
            kfs: &kfs,
            se3s: &se3s,
            xyz: &xyz,
        };
        kf_local
            .last()
            .and_then(|&newest| usize::try_from(newest).ok())
            .and_then(|newest| {
                newest_marginal_covariance(&undamped_information(&inputs, &state), newest * KF_DOF)
            })
    } else {
        None
    };

    // ── Post-convergence residual diagnostic ──────────────────────────────
    for edge in imu_edges {
        let i = edge.from_idx;
        let j = edge.to_idx;
        if kf_local[i] < 0 && kf_local[j] < 0 {
            continue;
        }
        let (res, _, _) = preintegration::residual_and_jacobians(
            kfs[i].nav_state(),
            kfs[j].nav_state(),
            &edge.preintegrated,
            &params.gravity,
            params.imu_t_bc.as_ref(),
        );
        let [nr, nv, np, nbg, nba] = imu_residual_norms(&res);
        debug_eprintln!(
            "[vi_ba] FINAL edge {i}→{j}  dt={:.3}s  |r_R|={nr:.4e}  |r_v|={nv:.4e}  \
                |r_p|={np:.4e}  |r_bg|={nbg:.4e}  |r_ba|={nba:.4e}  \
                (iters={iters_done} conv={converged})",
            edge.preintegrated.dt,
        );
    }

    // Of the accepted state, after the loop: nothing here feeds the solve.
    let residuals = if params.report_residuals {
        observations
            .iter()
            .zip(&depth_on)
            .enumerate()
            .map(|(o, (obs, &depth_row))| {
                if obs.pose_idx >= n_kf || obs.point_idx >= n_pts {
                    return None;
                }
                let (obs_camera, obs_pose) = views.camera_pose(o, camera, &se3s[obs.pose_idx]);
                let point = &xyz[obs.point_idx];
                let (r, _, _) = residual_and_jacobians(&obs_pose, point, obs.pixel, obs_camera);
                let mut reprojection_chi2 = f64::from(r[0] * r[0] + r[1] * r[1]);
                if let Some(&sigma) = params.observation_sigma_px.get(o) {
                    reprojection_chi2 /= f64::from(sigma).powi(2);
                }
                let depth_chi2 = obs.depth_meas.filter(|_| depth_row).map(|d_meas| {
                    let sigma = (obs.depth_sigma as f64).max(1e-6);
                    let (r_z, _, _) = depth_residual_and_jacobian(
                        &se3s[obs.pose_idx],
                        point,
                        d_meas as f64,
                        sigma,
                    );
                    r_z * r_z
                });
                let in_camera = obs_pose * vec3_to_f32(*point);
                Some(ObservationResidual {
                    reprojection_chi2,
                    depth_chi2,
                    depth_m: f64::from(in_camera.z),
                    range_m: f64::from(in_camera.length()),
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    // ── Pack output ───────────────────────────────────────────────────────
    // Fixed keyframes get their original state back; free keyframes get
    // the optimised state.
    let out_kfs: Vec<ViBaKeyframe> = (0..n_kf)
        .map(|i| {
            if kf_local[i] >= 0 {
                kfs[i].clone()
            } else {
                keyframes[i].clone()
            }
        })
        .collect();
    let out_pts: Vec<Vec3F64> = (0..n_pts)
        .map(|i| {
            if point_local[i] >= 0 {
                xyz[i]
            } else {
                points[i]
            }
        })
        .collect();

    Ok(ViBaResult {
        keyframes: out_kfs,
        points: out_pts,
        iterations: iters_done,
        converged,
        final_cost,
        initial_cost,
        depth_rows_gated,
        points_reseeded,
        cheirality_rejections,
        cheirality_points_held,
        newest_marginal,
        residuals,
    })
}

/// The undamped reduced system at `state`, the system whose inverse is the
/// marginal covariance. A free point whose undamped block is rank-deficient
/// (a depth-free landmark) is left out: it says nothing about the poses, and
/// its inverse would be round-off.
fn undamped_information(inputs: &SystemInputs<'_>, state: &SystemState<'_>) -> Mat<f64> {
    let mut inliers = vec![false; inputs.observations.len()];
    let system = build_reduced_system(inputs, state, 0.0, &mut inliers, false, &[]);
    let rank_deficient: Vec<bool> = system.vis.c.iter().map(left_out_of_marginal).collect();
    if !rank_deficient.contains(&true) {
        return system.m_mat;
    }
    build_reduced_system(inputs, state, 0.0, &mut inliers, false, &rank_deficient).m_mat
}

/// Whether a free point's undamped block is rank-deficient: a free depth
/// (`λ_min ≤ 1e-9 λ_max`), or a block [`invert_point_block`] refuses, whose
/// rows would reach the poses with the point never eliminated.
fn left_out_of_marginal(c: &SMatF64<3, 3>) -> bool {
    let eigenvalues = c.symmetric_eigenvalues();
    eigenvalues.min() <= UNDAMPED_POINT_CONDITION * eigenvalues.max()
        || invert_point_block(c).is_none()
}

/// The 15×15 block of `information⁻¹` at `base`: the marginal covariance of
/// one keyframe, the points already eliminated by the Schur complement.
/// `None` when the block is outside the system or the system is not
/// positive definite.
fn newest_marginal_covariance(information: &Mat<f64>, base: usize) -> Option<Mat15F64> {
    const KF_DOF: usize = 15;
    let dim = information.nrows();
    if information.ncols() != dim || base.checked_add(KF_DOF)? > dim {
        return None;
    }
    let mut chol = DenseLlt::new(dim, faer::get_global_parallelism());
    chol.factor(information).ok()?;
    let mut solved = Mat::<f64>::from_fn(
        dim,
        KF_DOF,
        |row, col| {
            if row == base + col { 1.0 } else { 0.0 }
        },
    );
    chol.solve_in_place(&mut solved).ok()?;
    let covariance =
        Mat15F64::from_fn(|row, col| 0.5 * (solved[(base + row, col)] + solved[(base + col, row)]));
    covariance
        .iter()
        .all(|v| v.is_finite())
        .then_some(covariance)
}

#[path = "calibrated.rs"]
mod calibrated;
#[cfg(test)]
pub(crate) use calibrated::CALIBRATED_SOLVES;
pub(crate) use calibrated::{
    CalibratedBoundary, boundary_under_calibration, calibration_gate_open,
    visual_inertial_bundle_adjust_calibrated,
};

#[cfg(test)]
mod tests {
    use super::{
        ObservationViews, RigObservationCamera, ViBaParams, depth_residual_and_jacobian,
        residual_and_jacobians, visual_huber,
    };
    use kornia_algebra::{SE3F32, SO3F32, SO3F64, Vec3AF32, Vec3F64};

    /// The stereo depth row's analytic Jacobian matches central differences
    /// of the predicted depth under the solver's right perturbation
    /// `T · exp([ρ|ω])` (the convention of `SE3F32::retract`), for a rotated
    /// camera. The reference is evaluated in f64 from the same rotation
    /// entries, so the two agree to 1e-6.
    ///
    /// Red on the old code (2026-10-13): its translation part was
    /// `(0, 0, 1/σ)`, right only for R = I; here row 2 of R is
    /// `(0.673, 0.254, 0.695)`, so it is off by up to 0.67/σ.
    #[test]
    fn depth_jacobian_matches_numeric_differentiation() {
        let r = SO3F32::exp(Vec3AF32::new(0.4, -0.7, 0.3));
        let pose = SE3F32 {
            r,
            t: Vec3AF32::new(0.2, -0.1, 0.5),
        };
        let point = Vec3F64::new(0.8, -0.3, 3.1);
        let (d_meas, sigma) = (2.5, 0.07);
        let (r_z, j_pose, j_point) = depth_residual_and_jacobian(&pose, &point, d_meas, sigma);

        let m = pose.r.matrix();
        let rot: [[f64; 3]; 3] = std::array::from_fn(|i| {
            let c = [m.col(0), m.col(1), m.col(2)];
            std::array::from_fn(|j| [c[j].x, c[j].y, c[j].z][i] as f64)
        });
        let t = [pose.t.x as f64, pose.t.y as f64, pose.t.z as f64];
        // Residual at `T · exp([ρ|ω])` and world point `p`, first-order exact
        // in ρ (V(ω) = I + O(ω)).
        let residual = |rho: [f64; 3], omega: [f64; 3], p: Vec3F64| {
            let q = SO3F64::exp(Vec3F64::new(omega[0], omega[1], omega[2])).matrix() * p;
            let local = [q.x + rho[0], q.y + rho[1], q.z + rho[2]];
            let z: f64 = (0..3).map(|j| rot[2][j] * local[j]).sum::<f64>() + t[2];
            (z - d_meas) / sigma
        };
        let z0 = residual([0.0; 3], [0.0; 3], point);
        // r_z is computed in f32 for the point transform.
        assert!((z0 - r_z).abs() < 1e-4, "{z0} vs {r_z}");

        let h = 1e-6;
        for k in 0..6 {
            let (mut up, mut down) = ([0.0f64; 6], [0.0f64; 6]);
            up[k] = h;
            down[k] = -h;
            let eval = |d: [f64; 6]| residual([d[0], d[1], d[2]], [d[3], d[4], d[5]], point);
            let numeric = (eval(up) - eval(down)) / (2.0 * h);
            assert!(
                (numeric - j_pose[k]).abs() < 1e-6 * numeric.abs().max(1.0),
                "pose column {k}: numeric {numeric} vs analytic {}",
                j_pose[k]
            );
        }
        for k in 0..3 {
            let shifted = |dh: f64| {
                let mut a = [point.x, point.y, point.z];
                a[k] += dh;
                Vec3F64::new(a[0], a[1], a[2])
            };
            let (up, down) = (shifted(h), shifted(-h));
            let numeric =
                (residual([0.0; 3], [0.0; 3], up) - residual([0.0; 3], [0.0; 3], down)) / (2.0 * h);
            assert!(
                (numeric - j_point[k]).abs() < 1e-6 * numeric.abs().max(1.0),
                "point column {k}: numeric {numeric} vs analytic {}",
                j_point[k]
            );
        }

        // The reference perturbs the way the solver's retraction does: a
        // coarse f32 step through `SE3F32::retract` moves the depth by J·δ.
        for k in 0..6 {
            let mut delta = [0.0f32; 6];
            delta[k] = 1e-2;
            let moved = depth_residual_and_jacobian(&pose.retract(&delta), &point, d_meas, sigma).0;
            let predicted = r_z + j_pose[k] * 1e-2;
            assert!(
                (moved - predicted).abs() < 2e-3 * (1.0 / sigma),
                "retract column {k}: {moved} vs {predicted}"
            );
        }
    }

    /// A secondary rig camera's reprojection Jacobian, built from the
    /// composed pose `T_CP · T`, is the one with respect to the primary
    /// pose's right perturbation: `T_CP · (T · exp(δ)) = (T_CP · T) · exp(δ)`.
    #[test]
    fn a_rig_observation_differentiates_the_primary_pose() {
        let camera = kornia_3d::camera::PinholeCamera {
            fx: 240.0,
            fy: 240.0,
            cx: 380.0,
            cy: 286.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let camera_from_primary = kornia_3d::pose::Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.1, -1.3, -0.05)).matrix(),
            Vec3F64::new(-0.11, 0.01, 0.02),
        );
        let params = ViBaParams {
            rig_views: vec![RigObservationCamera {
                camera: camera.clone(),
                camera_from_primary,
            }],
            observation_views: vec![0, 1],
            ..ViBaParams::default()
        };
        let views = ObservationViews::new(&params);
        let pose = SE3F32 {
            r: SO3F32::exp(Vec3AF32::new(0.05, -0.2, 0.1)),
            t: Vec3AF32::new(0.3, -0.1, 0.2),
        };
        // In front of camera 1 (about 75 deg off the primary axis).
        let point = Vec3F64::new(4.0, 0.2, 1.5);
        let (cam, composed) = views.camera_pose(1, &camera, &pose);
        let (r0, j_pose, _) = residual_and_jacobians(&composed, &point, [380.0, 286.0], cam);
        for k in 0..6 {
            let mut delta = [0.0f32; 6];
            delta[k] = 1e-3;
            let (_, moved) = views.camera_pose(1, &camera, &pose.retract(&delta));
            let (r1, _, _) = residual_and_jacobians(&moved, &point, [380.0, 286.0], cam);
            for row in 0..2 {
                let predicted = r0[row] + j_pose[row * 6 + k] * 1e-3;
                assert!(
                    (r1[row] - predicted).abs() < 2e-2,
                    "row {row} column {k}: {} vs {predicted}",
                    r1[row]
                );
            }
        }
        let (primary, same) = views.camera_pose(0, &camera, &pose);
        assert!(std::ptr::eq(primary, &camera));
        assert_eq!(same.t, pose.t);
    }

    #[test]
    fn visual_huber_defaults_and_weights() {
        let params = ViBaParams::default();
        assert_eq!(params.huber_reproj_px_sq, 25.0);
        assert_eq!(params.huber_depth_sigma_sq, 9.0);
        assert_eq!(visual_huber(4.0, 25.0), (1.0, 2.0));
        assert_eq!(visual_huber(100.0, 25.0), (0.5, 37.5));
    }
}

#[cfg(test)]
#[path = "tests/wheel.rs"]
mod wheel_tests;

#[cfg(test)]
#[path = "tests/stationary.rs"]
mod stationary_tests;

#[cfg(test)]
#[path = "tests/flung_landmark.rs"]
mod flung_landmark_tests;

#[cfg(test)]
#[path = "tests/reduced_system.rs"]
mod reduced_system_tests;
