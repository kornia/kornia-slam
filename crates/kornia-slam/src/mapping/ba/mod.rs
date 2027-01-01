//! BA window selection, observation assembly, and numerical solving.
//!
//! Solvers consume immutable map snapshots and return numerical updates. The
//! map owns capture and writeback; the local-mapping worker owns scheduling.

pub(crate) mod calibration_states;
pub mod marginalization;
pub mod online_calibration;
pub mod outlier_erase;
pub mod schur;
pub mod stereo_depth_sigma;
pub mod visual_information;

use crate::features::ScalePyramid;
use crate::mapping::ba::marginalization::{
    BoundaryPrior, FrozenPoseSigma, MarginalPrior, marginalize_frozen,
};
use crate::mapping::ba::online_calibration::{
    CalibrationStamp, OnlineCalibrationConfig, OnlineCalibrationInput, OnlineCalibrationState,
};
use crate::mapping::ba::outlier_erase::{
    EraseCandidate, OutlierErase, OutlierLink, OutlierSelection, select_outliers,
};
use crate::mapping::ba::schur::{RigObservationCamera, ViBaKeyframe, ViBaParams, ViBaResult};
use crate::mapping::ba::stereo_depth_sigma::StereoDepthSigma;
use crate::mapping::ba::visual_information::VisualInformation;
use crate::mapping::map::{
    BaSnapshot, BaUpdate, BaUpdateError, BaWindow, Keyframe, LocalBaMerge, LocalBaStats, Map,
    ObservationKey, PriorUpdate,
};
use crate::pose_conversion::rigid;
use kornia_3d::ba::{BaObservation, BaParams};
use kornia_3d::ba_schur::{SchurBaError, bundle_adjust_schur};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::Vec3F64;
use kornia_factors::inertial::preintegration;
use kornia_factors::inertial::stationary::StationaryFactor;
use kornia_factors::wheel_odometry::WheelOdomFactor;
use std::collections::{HashMap, HashSet};

/// Relative standard deviation of a stereo depth measurement, as a fraction of
/// the measured depth (used to weight the BA depth residual). Depth-proportional
/// so far points—where disparity is least reliable—are downweighted.
pub const STEREO_DEPTH_REL_SIGMA: f32 = 0.05;
/// Floor on the stereo depth sigma (metres) to avoid over-trusting very near
/// points.
pub const STEREO_DEPTH_MIN_SIGMA: f32 = 0.02;
/// Bias change (rad/s for the gyro, m/s² for the accelerometer) past which a
/// preintegration is re-integrated rather than corrected to first order by
/// `delta_*_with_bias`. Without it, a solve that keeps re-optimizing the same
/// edge while the bias moves compounds a purely numerical linearization error
/// into what looks like more residual, which pushes the bias further.
pub(crate) const REPROPAGATE_BIAS_THRESHOLD: f64 = 0.02;

/// Local BA settings. The defaults are the solver's long-standing constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalBaParams {
    /// Keyframes a local BA optimizes; older keyframes enter only as fixed poses.
    pub active_keyframes: usize,
    /// Iteration cap of one VI-BA solve; the visual-only BA keeps kornia-3d's.
    pub max_iterations: usize,
    /// Levenberg-Marquardt initial damping of a VI-BA solve.
    pub initial_lambda: f64,
    /// Ask VI-BA for the newest keyframe's marginal covariance.
    pub newest_marginal: bool,
    /// Reprojection weighting by keypoint octave. Only VI-BA honours it:
    /// kornia-3d's visual-only solver has no per-observation weight.
    pub visual_information: VisualInformation,
    /// Stereo depth residual weight; it also sets the sigma the outlier
    /// erase tests a depth row against.
    pub stereo_depth_sigma: StereoDepthSigma,
    /// Baseline (m) of the rectified stereo pair, for
    /// [`StereoDepthSigma::Disparity`]; `None` without one.
    pub stereo_baseline_m: Option<f64>,
    /// Unlink the observations the solution rejects; VI-BA only. The solve
    /// lists them in its update, and the local-mapping worker erases them
    /// after an accepted merge: `Map::apply_ba_update` alone does not.
    pub outlier_erase: OutlierErase,
    /// What stands between the frozen past and the window; VI-BA only.
    pub boundary: BoundaryPrior,
    /// The window a strongly tracked keyframe solves in; VI-BA only.
    pub large_window: LargeWindow,
    /// Calibration states VI-BA estimates online, through the local-mapping
    /// worker, which carries the estimate; [`run_local_inertial_ba_with`]
    /// refuses a window with one on.
    pub online_calibration: OnlineCalibrationConfig,
    /// Whether the merge also corrects the keyframes inserted during the solve.
    pub merge: LocalBaMerge,
}

/// ORB-SLAM3's larger window when tracking is strong (`LocalMapping.cc:148`,
/// `Optimizer.cc:2389-2393`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LargeWindow {
    #[default]
    Off,
    /// Used for a keyframe tracked with more than `min_tracked_inliers`
    /// inliers. ORB-SLAM3: 100 (75 monocular), 25 keyframes, 4 iterations,
    /// initial λ 1e-2. That λ is not ORB-SLAM3's damping here: g2o adds
    /// `λ·I`, this solver `λ·diag(H)`, so 1e-2 damps every DOF by 1 %, orders
    /// of magnitude more; about 1e-6 is nearer g2o's.
    Enabled {
        min_tracked_inliers: usize,
        active_keyframes: usize,
        max_iterations: usize,
        initial_lambda: f64,
    },
}

impl Default for LocalBaParams {
    fn default() -> Self {
        Self {
            active_keyframes: 3,
            // 15-DOF-per-keyframe state (pose+velocity+bias) with information
            // entries spanning many more orders of magnitude than the pure
            // visual 6-DOF problem (see the Marquardt-damping note in
            // visual_inertial_bundle_adjust) converges more slowly to the same
            // strict cost_tolerance: over half of non-converged calls were
            // hitting the default max_iterations=20 cap while still making
            // small, steady progress (final residuals *smaller* than many calls
            // that did converge), not diverging. Give it more room.
            max_iterations: 50,
            initial_lambda: 1.0,
            newest_marginal: false,
            visual_information: VisualInformation::Unit,
            stereo_depth_sigma: StereoDepthSigma::Fixed,
            stereo_baseline_m: None,
            outlier_erase: OutlierErase::Off,
            boundary: BoundaryPrior::ScaledEdge,
            large_window: LargeWindow::Off,
            online_calibration: OnlineCalibrationConfig::default(),
            merge: LocalBaMerge::SnapshotOnly,
        }
    }
}

impl LocalBaParams {
    /// Whether a keyframe tracked with `tracked_inliers` PnP inliers solves
    /// in the large window (ORB-SLAM3's strict `bLarge`, `LocalMapping.cc:148`).
    pub(crate) fn large_window_applies(&self, tracked_inliers: usize) -> bool {
        matches!(
            self.large_window,
            LargeWindow::Enabled { min_tracked_inliers, .. } if tracked_inliers > min_tracked_inliers
        )
    }

    /// These settings with the large window's size, iteration cap and
    /// initial damping (`Optimizer.cc:2389-2393, 2513-2517`).
    pub(crate) fn large(&self) -> Self {
        match self.large_window {
            LargeWindow::Enabled {
                active_keyframes,
                max_iterations,
                initial_lambda,
                ..
            } => Self {
                active_keyframes,
                max_iterations,
                initial_lambda,
                ..*self
            },
            LargeWindow::Off => *self,
        }
    }
}

/// Write-back guard of [`run_local_inertial_ba`]: an optimized landmark whose
/// distance from its nearest observer grew by more than this factor...
const WRITE_BACK_MAX_GROWTH: f64 = 10.0;
/// ...and ended beyond this many metres is not written back. Both, so that a
/// near landmark refined from 5 cm to 1 m, or a far one from 300 to 400 m,
/// is kept.
const WRITE_BACK_FAR_M: f64 = 50.0;

/// The local BA window: the three newest keyframes and the live
/// landmarks they observe, plus, as fixed context, every other keyframe that
/// observes those landmarks and the IMU neighbours of the active keyframes.
///
/// Mirrors ORB-SLAM3's `LocalBundleAdjustment` selection. Fixed keyframes
/// always precede the active ones in slot order, because the active keyframes
/// are the newest.
pub fn local_window(map: &Map) -> BaWindow {
    local_window_with_neighbors(map, [])
}

/// [`local_window`], with the caller's own keyframe links (`(from, to)` by
/// `Frame::idx`, such as the stationary factors it holds) treated like IMU
/// edges: an endpoint in the active set pulls the other in as fixed context.
///
/// Without it a keyframe linked to the active window only by a caller-held
/// factor, and observing none of its landmarks, would be left out, and the
/// factor dropped with it.
pub fn local_window_with_neighbors(
    map: &Map,
    neighbors: impl IntoIterator<Item = (usize, usize)>,
) -> BaWindow {
    local_window_of(map, LocalBaParams::default().active_keyframes, neighbors)
}

/// [`local_window_with_neighbors`] with the `active_keyframes` newest keyframes active.
pub fn local_window_of(
    map: &Map,
    active_keyframes: usize,
    neighbors: impl IntoIterator<Item = (usize, usize)>,
) -> BaWindow {
    let keyframes = map.keyframes();
    let active_start = active_start(keyframes, active_keyframes);
    let active: Vec<&Keyframe> = keyframes[active_start..]
        .iter()
        .filter(|kf| !kf.anchor)
        .collect();
    let landmark_ids = live_landmarks_of(map, active.iter().copied());

    let active_ids: HashSet<usize> = active.iter().map(|kf| kf.frame.idx).collect();
    let mut context: HashSet<usize> = landmark_ids
        .iter()
        .flat_map(|&id| map.map_points()[id].observer_keyframes())
        .collect();
    let imu_links = map
        .imu_factors()
        .iter()
        .map(|f| (f.prev_kf_idx, f.curr_kf_idx));
    for (from, to) in imu_links.chain(neighbors) {
        if active_ids.contains(&from) || active_ids.contains(&to) {
            context.insert(from);
            context.insert(to);
        }
    }

    let keyframe_slots = keyframes
        .iter()
        .enumerate()
        .filter(|(slot, kf)| {
            (*slot >= active_start && !kf.anchor) || context.contains(&kf.frame.idx)
        })
        .map(|(slot, _)| slot)
        .collect();
    BaWindow {
        keyframe_slots,
        landmark_ids,
    }
}

/// Most keyframes [`local_window_for`] adds between the stored prior and the
/// window, as the window's own `active_keyframes` cap: each is a cloned,
/// fixed keyframe in the snapshot. A longer chain is not captured, and the
/// solve falls back to the scaled edge.
pub const MAX_PRIOR_CHAIN_KEYFRAMES: usize = 100;

/// [`local_window_of`] for `params`. With [`BoundaryPrior::Marginal`] it also
/// holds, as fixed context, the keyframes from the stored prior's keyframe up
/// to the window: the prior is carried to the boundary along their IMU
/// edges, and one the window does not see would break that chain.
pub fn local_window_for(
    map: &Map,
    params: &LocalBaParams,
    neighbors: impl IntoIterator<Item = (usize, usize)>,
) -> BaWindow {
    let mut window = local_window_of(map, params.active_keyframes, neighbors);
    if matches!(params.boundary, BoundaryPrior::Marginal(_)) {
        window
            .keyframe_slots
            .extend(prior_chain_slots(map, params.active_keyframes));
    }
    window
}

/// Map slots from the stored prior's keyframe up to the window's first
/// active slot; empty without a prior, with the prior inside the window, or
/// for a chain longer than [`MAX_PRIOR_CHAIN_KEYFRAMES`].
fn prior_chain_slots(map: &Map, active_keyframes: usize) -> std::ops::Range<usize> {
    let keyframes = map.keyframes();
    let active_start = active_start(keyframes, active_keyframes);
    let prior_slot = map.marginal_prior().and_then(|prior| {
        keyframes
            .iter()
            .position(|kf| kf.frame.idx == prior.frame_idx)
    });
    match prior_slot {
        Some(slot) if slot < active_start && active_start - slot <= MAX_PRIOR_CHAIN_KEYFRAMES => {
            slot..active_start
        }
        _ => 0..0,
    }
}

/// The bootstrap pair (the two newest keyframes) and the live landmarks they observe.
fn initial_window(map: &Map) -> BaWindow {
    let keyframes = map.keyframes();
    let start = keyframes.len().saturating_sub(2);
    BaWindow {
        keyframe_slots: (start..keyframes.len()).collect(),
        landmark_ids: live_landmarks_of(map, &keyframes[start..]),
    }
}

/// Slot of the `active`-th newest keyframe that is not an anchor, or 0 if
/// there are fewer: the active part of a window starts there, and the
/// anchors inside it stay fixed.
pub(crate) fn active_start<D>(keyframes: &[Keyframe<D>], active: usize) -> usize {
    let Some(nth) = active.checked_sub(1) else {
        return keyframes.len();
    };
    keyframes
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, kf)| !kf.anchor)
        .nth(nth)
        .map_or(0, |(slot, _)| slot)
}

/// Live landmark ids observed by `keyframes`, ascending.
fn live_landmarks_of<'a>(
    map: &Map,
    keyframes: impl IntoIterator<Item = &'a Keyframe>,
) -> Vec<usize> {
    let mut ids: Vec<usize> = keyframes
        .into_iter()
        .flat_map(|kf| kf.map_point_by_desc_idx.iter().flatten().copied())
        .filter(|&id| map.map_points().get(id).is_some_and(|mp| !mp.culled))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Whether [`run_initial_ba`] refined the map or had too little to work with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialBaOutcome {
    Refined,
    /// Fewer than two keyframes, no live landmarks, or too few observations.
    Skipped,
}

/// Why [`run_initial_ba`] left the map unrefined.
#[derive(Debug, thiserror::Error)]
pub enum InitialBaError {
    #[error("bundle adjustment failed: {0}")]
    Solver(#[from] SchurBaError),
    #[error("writeback refused: {0}")]
    Writeback(#[from] BaUpdateError),
}

/// Run a 2-keyframe bundle adjustment over the bootstrap pair.
///
/// Operates on the two most recently inserted keyframes (the bootstrap
/// pair). Optimizes the newer KF's pose and all map points observed by
/// either KF; the older KF is held fixed as the gauge anchor. Mirrors
/// ORB-SLAM3's `GlobalBundleAdjustemnt(map, 20)` in
/// `CreateInitialMapMonocular`.
///
/// The map is left untouched unless the outcome is [`InitialBaOutcome::Refined`].
pub fn run_initial_ba(
    map: &mut Map,
    camera: &PinholeCamera,
) -> Result<InitialBaOutcome, InitialBaError> {
    let mut update = map.ba_snapshot(&initial_window(map)).into_update();
    let snapshot = &update.snapshot;
    const MAX_ITERS: usize = 5;
    const HUBER_SCALE_SQ: f32 = 5.991;
    const MIN_OBSERVATIONS: usize = 8;

    let n = snapshot.keyframes().len();
    if n < 2 {
        return Ok(InitialBaOutcome::Skipped);
    }

    // Last two keyframes; older is gauge-fixed.
    let kf_indices = [n - 2, n - 1];

    let window = WindowPoints::collect(
        snapshot,
        kf_indices.iter().map(|&i| &snapshot.keyframes()[i]),
        false,
    );
    if window.is_empty() {
        return Ok(InitialBaOutcome::Skipped);
    }

    let poses: Vec<Pose3d> = kf_indices
        .iter()
        .map(|&i| snapshot.keyframes()[i].frame.pose_world_to_cam)
        .collect();

    let observations = window.observations(
        kf_indices
            .iter()
            .enumerate()
            .map(|(pose_idx, &kf_idx)| (pose_idx, &snapshot.keyframes()[kf_idx], pose_idx == 0)),
        camera,
    );

    if observations.len() < MIN_OBSERVATIONS {
        return Ok(InitialBaOutcome::Skipped);
    }

    let (sq_err_before, depth_before, kf1_t_before) =
        initial_ba_diagnostics(&poses, &window.positions, &observations, camera);

    let params = BaParams {
        max_iterations: MAX_ITERS,
        // Two-view monocular BA has a 1-DOF scale gauge (only KF0 is
        // fixed). Bump LM damping so the augmented normal equations stay
        // well-conditioned even though H is rank-deficient.
        initial_lambda: 1.0,
        robust: RobustKernelKind::Huber,
        robust_scale_sq: HUBER_SCALE_SQ,
        ..BaParams::default()
    };

    let ba_result = bundle_adjust_schur(&poses, &window.positions, &observations, camera, &params)?;

    let (sq_err_after, depth_after, kf1_t_after) =
        initial_ba_diagnostics(&ba_result.poses, &ba_result.points, &observations, camera);

    debug_eprintln!(
        "[init_ba] before: reproj_rms={:.3}px median_depth={:.3} kf1_t_norm={:.3} obs={}",
        sq_err_before.sqrt(),
        depth_before,
        kf1_t_before,
        observations.len()
    );
    debug_eprintln!(
        "[init_ba] after:  reproj_rms={:.3}px median_depth={:.3} kf1_t_norm={:.3} iters={} converged={}",
        sq_err_after.sqrt(),
        depth_after,
        kf1_t_after,
        ba_result.iterations,
        ba_result.converged
    );

    update.keyframes[kf_indices[1]].pose_world_to_cam = rigid(ba_result.poses[1]);
    window.write_back(&ba_result.points, &mut update.map_points);
    map.apply_ba_update(update)?;

    // Diagnostics: sample one point's scale state for a sanity check.
    if let Some(&sample) = window.global.first()
        && let Some(mp) = map.map_points().get(sample)
    {
        let normal_len = mp.mean_viewing_direction.length();
        let predicted = mp.predict_scale(depth_after.max(1e-6), map.scale_pyramid());
        debug_eprintln!(
            "[init_ba] scale_state[mp{sample}]: min_dist={:.3} max_dist={:.3} normal_len={:.3} predict_scale@median={predicted}",
            mp.min_distance,
            mp.max_distance,
            normal_len,
        );
    }

    Ok(InitialBaOutcome::Refined)
}

/// Run local bundle adjustment over recent keyframes and their observed map points.
///
/// Collects the last N active keyframes, gathers observations (undistorting keypoints
/// via camera), calls the Schur solver, and returns optimized poses and points.
/// An early exit returns an unchanged update for the worker to publish normally.
pub fn run_local_ba(snapshot: BaSnapshot, camera: &PinholeCamera) -> BaUpdate {
    run_local_ba_with(snapshot, camera, &LocalBaParams::default())
}

/// [`run_local_ba`] with `params`; the snapshot must come from a window of
/// the same `active_keyframes`.
pub fn run_local_ba_with(
    snapshot: BaSnapshot,
    camera: &PinholeCamera,
    params: &LocalBaParams,
) -> BaUpdate {
    let mut update = snapshot.into_update();
    update.merge = params.merge;
    let snapshot = &update.snapshot;
    const MIN_OBSERVATIONS: usize = 8;

    let n_kfs = snapshot.keyframes().len();
    if n_kfs < 2 {
        return update;
    }

    let active_start = active_start(snapshot.keyframes(), params.active_keyframes);
    let active = snapshot.keyframes()[active_start..]
        .iter()
        .filter(|kf| !kf.anchor);

    let window = WindowPoints::collect(snapshot, active, false);
    if window.is_empty() {
        return update;
    }

    let poses: Vec<Pose3d> = snapshot
        .keyframes()
        .iter()
        .map(|kf| kf.frame.pose_world_to_cam)
        .collect();

    let observations = window.observations(
        snapshot
            .keyframes()
            .iter()
            .enumerate()
            .map(|(kf_idx, kf)| (kf_idx, kf, kf_idx < active_start || kf.anchor)),
        camera,
    );

    if observations.len() < MIN_OBSERVATIONS {
        return update;
    }

    let ba_result = match bundle_adjust_schur(
        &poses,
        &window.positions,
        &observations,
        camera,
        &BaParams::default(),
    ) {
        Ok(r) => r,
        Err(_) => return update,
    };

    for (kf_idx, pose) in ba_result.poses.iter().enumerate() {
        if kf_idx >= active_start && !snapshot.keyframes()[kf_idx].anchor {
            update.keyframes[kf_idx].pose_world_to_cam = rigid(*pose);
        }
    }

    window.write_back(&ba_result.points, &mut update.map_points);
    update
}

/// Solves the same local window with velocity, bias and active IMU edges.
/// Repropagated preintegrations remain in the returned update even if solving fails.
///
/// The oldest snapshot keyframe stays fixed even when the window would make
/// every keyframe active: there is always a gauge anchor.
///
/// `wheel_factors` index keyframes by `Frame::idx`, like the map's IMU
/// factors; those with an endpoint outside the window, or with both endpoints
/// fixed, are dropped, and so is any that fails [`WheelOdomFactor::is_valid`]
/// (one such factor would otherwise fail the whole solve).
///
/// `stationary_factors` are filtered the same way (by
/// [`StationaryFactor::is_valid`]). Capture the window with
/// [`local_window_with_neighbors`] so a stationary neighbour of the active
/// keyframes is in it.
///
/// A landmark the solve left behind any keyframe observing it, or flung far
/// away (its distance from the nearest observer grown more than tenfold and
/// beyond 50 m), keeps its old position: such a landmark had no depth the
/// window could observe, and written back it would poison the next window.
/// [`BaUpdate::solve_stats`] reports how many, with the solver's own counts.
pub fn run_local_inertial_ba(
    snapshot: BaSnapshot,
    camera: &PinholeCamera,
    imu_t_bc: Option<Pose3d>,
    gravity_world: Vec3F64,
    wheel_factors: &[WheelOdomFactor],
    stationary_factors: &[StationaryFactor],
    newest_marginal: bool,
) -> BaUpdate {
    run_local_inertial_ba_with(
        snapshot,
        camera,
        imu_t_bc,
        gravity_world,
        wheel_factors,
        stationary_factors,
        &LocalBaParams {
            newest_marginal,
            ..LocalBaParams::default()
        },
    )
}

/// [`run_local_inertial_ba`] with `params`; the snapshot must come from a
/// window of the same `active_keyframes`. With
/// [`LocalBaParams::outlier_erase`] on, the update lists the rejected
/// observations for the local-mapping worker to erase. With
/// [`LocalBaParams::online_calibration`] on it does not solve and the update
/// changes nothing: the estimate lives on the local-mapping worker.
pub fn run_local_inertial_ba_with(
    snapshot: BaSnapshot,
    camera: &PinholeCamera,
    imu_t_bc: Option<Pose3d>,
    gravity_world: Vec3F64,
    wheel_factors: &[WheelOdomFactor],
    stationary_factors: &[StationaryFactor],
    params: &LocalBaParams,
) -> BaUpdate {
    if params.online_calibration.is_enabled() {
        debug_eprintln!("[vi_ba] online calibration needs the local-mapping worker: not solved");
        return snapshot.into_update();
    }
    run_local_inertial_ba_inner(
        snapshot,
        camera,
        (imu_t_bc, gravity_world),
        (wheel_factors, stationary_factors),
        params,
        None,
    )
}

/// [`run_local_inertial_ba_with`] that also estimates
/// [`LocalBaParams::online_calibration`]'s states, starting from
/// `calibration`; the update carries the estimate the next solve starts
/// from. With every state off it is [`run_local_inertial_ba_with`], whose
/// solver it then calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_local_inertial_ba_calibrated(
    snapshot: BaSnapshot,
    camera: &PinholeCamera,
    imu_t_bc: Option<Pose3d>,
    gravity_world: Vec3F64,
    wheel_factors: &[WheelOdomFactor],
    stationary_factors: &[StationaryFactor],
    params: &LocalBaParams,
    calibration: &OnlineCalibrationState,
) -> BaUpdate {
    run_local_inertial_ba_inner(
        snapshot,
        camera,
        (imu_t_bc, gravity_world),
        (wheel_factors, stationary_factors),
        params,
        params
            .online_calibration
            .is_enabled()
            .then_some(calibration),
    )
}

/// The one body of both entries; `None` solves with the plain solver.
fn run_local_inertial_ba_inner(
    snapshot: BaSnapshot,
    camera: &PinholeCamera,
    (imu_t_bc, gravity_world): (Option<Pose3d>, Vec3F64),
    (wheel_factors, stationary_factors): (&[WheelOdomFactor], &[StationaryFactor]),
    params: &LocalBaParams,
    calibration: Option<&OnlineCalibrationState>,
) -> BaUpdate {
    let mut update = snapshot.into_update();
    update.merge = params.merge;
    update.merge_inertial = Some((gravity_world, imu_t_bc));
    let snapshot = &update.snapshot;
    use crate::mapping::ba::schur::{
        boundary_under_calibration, calibration_gate_open, visual_inertial_bundle_adjust,
        visual_inertial_bundle_adjust_calibrated,
    };

    const MIN_OBSERVATIONS: usize = 8;

    let n_kfs = snapshot.keyframes().len();
    if n_kfs < 2 {
        return update;
    }

    // A VI problem has a 4-DOF gauge (translation, yaw): with every keyframe
    // free only damping would hold it, so the oldest stays fixed (ORB-SLAM3
    // `Nd = min(KFs - 2, maxOpt)`).
    let active_start = active_start(snapshot.keyframes(), params.active_keyframes).max(1);
    let active = snapshot.keyframes()[active_start..]
        .iter()
        .filter(|kf| !kf.anchor);

    let window = WindowPoints::collect(snapshot, active, true);
    if window.is_empty() {
        return update;
    }

    // Build VI-BA keyframes (all KFs; fixed flag controls which are optimised).
    let vi_keyframes: Vec<ViBaKeyframe> = snapshot
        .keyframes()
        .iter()
        .enumerate()
        .map(|(kf_idx, kf)| ViBaKeyframe {
            pose: kf.frame.pose_world_to_cam,
            velocity: kf.velocity_world,
            bias: kf.imu_bias,
            fixed: kf_idx < active_start || kf.anchor,
        })
        .collect();

    let WindowObservations {
        observations,
        views: observation_views,
        sigma_px: observation_sigma_px,
        links,
    } = window.observations_with_views(
        snapshot
            .keyframes()
            .iter()
            .enumerate()
            .map(|(kf_idx, kf)| (kf_idx, kf, kf_idx < active_start || kf.anchor)),
        camera,
        true,
        (params.visual_information, snapshot.scale_pyramid()),
        (
            params.stereo_depth_sigma,
            params.stereo_baseline_m.map(|b| (b * camera.fx) as f32),
        ),
        params.outlier_erase.is_enabled(),
    );
    let rig_views = rig_observation_cameras(snapshot.keyframes());

    if observations.len() < MIN_OBSERVATIONS {
        return update;
    }

    // Map global frame.idx → local keyframe slot (0..n_kfs).
    let frame_idx_to_slot: HashMap<usize, usize> = snapshot
        .keyframes()
        .iter()
        .enumerate()
        .map(|(slot, kf)| (kf.frame.idx, slot))
        .collect();

    // Repropagate any active edge whose current from-keyframe bias has
    // drifted past the point where `delta_*_with_bias`'s first-order
    // correction stays valid (`REPROPAGATE_BIAS_THRESHOLD`).
    let mut repropagated = HashSet::new();
    for (factor, preintegrated) in snapshot
        .imu_factors()
        .iter()
        .zip(&mut update.imu_preintegrations)
    {
        let Some(&from) = frame_idx_to_slot.get(&factor.prev_kf_idx) else {
            continue;
        };
        let Some(&to) = frame_idx_to_slot.get(&factor.curr_kf_idx) else {
            continue;
        };
        if from < active_start && to < active_start {
            continue;
        }
        let current_bias = snapshot.keyframes()[from].imu_bias;
        let d_accel = (current_bias.accel - preintegrated.bias.accel).length();
        let d_gyro = (current_bias.gyro - preintegrated.bias.gyro).length();
        if d_accel > REPROPAGATE_BIAS_THRESHOLD || d_gyro > REPROPAGATE_BIAS_THRESHOLD {
            // Keeps the walk over the edge's still time, which the samples
            // alone do not cover.
            *preintegrated = factor.repreintegrate(current_bias);
            repropagated.insert((factor.prev_kf_idx, factor.curr_kf_idx));
        }
    }

    // Build IMU edges; include only edges where at least one endpoint is active.
    let imu_edges: Vec<preintegration::ImuFactor> = snapshot
        .imu_factors()
        .iter()
        .zip(&update.imu_preintegrations)
        .filter_map(|(f, preintegrated)| {
            let from = *frame_idx_to_slot.get(&f.prev_kf_idx)?;
            let to = *frame_idx_to_slot.get(&f.curr_kf_idx)?;
            if from < active_start && to < active_start {
                return None;
            }
            Some(preintegration::ImuFactor::new(
                from,
                to,
                preintegrated.clone(),
            ))
        })
        .collect();

    let wheel_edges: Vec<WheelOdomFactor> = wheel_factors
        .iter()
        .filter_map(|f| {
            let from = *frame_idx_to_slot.get(&f.from_idx)?;
            let to = *frame_idx_to_slot.get(&f.to_idx)?;
            if from < active_start && to < active_start {
                return None;
            }
            // One bad factor would fail the whole solve, losing every
            // window update for as long as it stays in the window: drop it.
            if !f.is_valid() {
                debug_eprintln!(
                    "[vi_ba] skipping wheel factor {} -> {}: non-finite or not positive definite",
                    f.from_idx,
                    f.to_idx
                );
                return None;
            }
            let mut f = *f;
            (f.from_idx, f.to_idx) = (from, to);
            Some(f)
        })
        .collect();

    let stationary_edges: Vec<StationaryFactor> = stationary_factors
        .iter()
        .filter_map(|f| {
            let from = *frame_idx_to_slot.get(&f.from_idx)?;
            let to = *frame_idx_to_slot.get(&f.to_idx)?;
            if from < active_start && to < active_start {
                return None;
            }
            if !f.is_valid() {
                debug_eprintln!(
                    "[vi_ba] skipping stationary factor {} -> {}: invalid",
                    f.from_idx,
                    f.to_idx
                );
                return None;
            }
            let mut f = *f;
            (f.from_idx, f.to_idx) = (from, to);
            Some(f)
        })
        .collect();

    let mut vi_params = ViBaParams {
        imu_t_bc,
        gravity: gravity_world,
        max_iterations: params.max_iterations,
        initial_lambda: params.initial_lambda,
        rig_views: rig_views.clone(),
        observation_views: observation_views.clone(),
        observation_sigma_px,
        newest_marginal: params.newest_marginal,
        report_residuals: params.outlier_erase.is_enabled(),
        boundary: params.boundary,
        ..ViBaParams::default()
    };
    // The map edge of each IMU edge, in the same order, for the calibrated
    // solve's re-integration.
    let calibration_input = calibration.map(|start| OnlineCalibrationInput {
        config: params.online_calibration,
        start,
        map_edges: snapshot
            .imu_factors()
            .iter()
            .filter(|f| {
                let from = frame_idx_to_slot.get(&f.prev_kf_idx);
                let to = frame_idx_to_slot.get(&f.curr_kf_idx);
                from.zip(to)
                    .is_some_and(|(&from, &to)| from >= active_start || to >= active_start)
            })
            .collect(),
        active_keyframes: params.active_keyframes,
    });
    // The edge into the oldest active keyframe, as the solver's prior slot.
    let boundary = imu_edges
        .iter()
        .enumerate()
        .filter(|(_, e)| e.from_idx < active_start && e.to_idx >= active_start)
        .min_by_key(|(_, e)| e.to_idx)
        .map(|(i, _)| i);
    // A calibrated solve reads the boundary edge under its calibration, so
    // the prior is formed there: the carried values before the solve, the
    // solved ones for the fallback after it.
    let calibrated_boundary = |input: Option<&OnlineCalibrationInput<'_>>,
                               e: usize,
                               bias,
                               params: &ViBaParams,
                               gate_open: bool| {
        input.map(|input| {
            boundary_under_calibration(params, input, (e, &imu_edges[e]), bias, gate_open)
        })
    };
    let factory = CalibrationStamp::default();
    // A stored prior on the boundary keyframe absorbed the boundary edge's
    // old preintegration; a repropagated edge leaves it behind.
    let mut stored_prior_outdated = false;
    if let (BoundaryPrior::Marginal(sigma), Some(e)) = (params.boundary, boundary) {
        let bias = vi_keyframes[imu_edges[e].from_idx].bias;
        let gate_open = calibration_input.as_ref().is_some_and(|input| {
            calibration_gate_open(
                &vi_keyframes,
                &observations,
                (&imu_edges, &wheel_edges, &stationary_edges),
                &vi_params,
                input,
            )
        });
        let calibrated =
            calibrated_boundary(calibration_input.as_ref(), e, bias, &vi_params, gate_open);
        let reading = BoundaryReading::new(
            calibrated.as_ref(),
            BoundaryReading::plain(&vi_params, &imu_edges[e], &factory),
        );
        let edge = reading.edge;
        let frame = |slot: usize| snapshot.keyframes()[slot].frame.idx;
        let edge_repropagated = repropagated.contains(&(frame(edge.from_idx), frame(edge.to_idx)));
        stored_prior_outdated = edge_repropagated
            && snapshot
                .marginal_prior()
                .is_some_and(|prior| prior.frame_idx == frame(edge.to_idx));
        let carried = carried_prior(snapshot, &vi_keyframes, reading, edge_repropagated, sigma);
        vi_params.prior = match carried {
            Ok(prior) => Some(prior),
            Err(NoPrior(reason)) => {
                debug_eprintln!("[vi_ba] PRIOR fallback: {reason}");
                None
            }
        };
    }

    let solved = match calibration_input.as_ref() {
        None => visual_inertial_bundle_adjust(
            &vi_keyframes,
            &window.positions,
            &observations,
            &imu_edges,
            &wheel_edges,
            &stationary_edges,
            camera,
            &vi_params,
        )
        .map(|result| (result, None)),
        Some(input) => visual_inertial_bundle_adjust_calibrated(
            &vi_keyframes,
            &window.positions,
            &observations,
            &imu_edges,
            &wheel_edges,
            &stationary_edges,
            camera,
            &vi_params,
            input,
        )
        .map(|(result, outcome)| (result, Some(outcome))),
    };
    let (vi_result, outcome) = match solved {
        Ok(r) => r,
        Err(error) => {
            debug_eprintln!("[vi_ba] local inertial BA failed, window unchanged: {error}");
            // The refreshed preintegrations still merge (a later solve
            // would not repropagate them again), so the prior they outdate
            // must not.
            if stored_prior_outdated {
                update.prior_update = PriorUpdate::Clear;
            }
            return update;
        }
    };

    // Write back optimised poses, velocities, and biases for active keyframes.
    for kf_idx in (active_start..n_kfs).filter(|&slot| !snapshot.keyframes()[slot].anchor) {
        let vi_kf = &vi_result.keyframes[kf_idx];
        update.keyframes[kf_idx].pose_world_to_cam = rigid(vi_kf.pose);
        update.keyframes[kf_idx].velocity_world = vi_kf.velocity;
        update.keyframes[kf_idx].imu_bias = vi_kf.bias;
    }

    let camera_from_primary = |o: usize| {
        let k = (*observation_views.get(o)? as usize).checked_sub(1)?;
        rig_views.get(k).map(|view| view.camera_from_primary)
    };
    let keep = landmarks_to_write_back(
        &observations,
        camera_from_primary,
        (&vi_keyframes, &window.positions),
        (&vi_result.keyframes, &vi_result.points),
    );
    let points_rejected = keep.iter().filter(|&&k| !k).count();
    if points_rejected > 0 {
        debug_eprintln!(
            "[vi_ba] write-back guard kept {points_rejected} landmark(s) at their old position"
        );
    }
    window.write_back_where(&vi_result.points, &keep, &mut update.map_points);
    let newest_idx = snapshot.keyframes()[n_kfs - 1].frame.idx;
    if params.outlier_erase.is_enabled() {
        let selection = window_outliers(
            &params.outlier_erase,
            (&observations, &links),
            &vi_result,
            &keep,
            (
                n_kfs - 1,
                params.visual_information,
                snapshot.scale_pyramid(),
            ),
        );
        debug_erase_line(newest_idx, &selection);
        update.outlier_links = selection.links;
        update.erase_tested = selection.tested;
    }
    update.newest_marginal = vi_result
        .newest_marginal
        .map(|marginal| (newest_idx, marginal));
    if let BoundaryPrior::Marginal(sigma) = params.boundary {
        // A solve that fell back starts the chain from its own result, at
        // the state the merge writes.
        let next = boundary.and_then(|e| {
            vi_params.prior.take().or_else(|| {
                let (from, to) = (imu_edges[e].from_idx, imu_edges[e].to_idx);
                let solved_input =
                    calibration_input
                        .as_ref()
                        .zip(outcome.as_ref())
                        .map(|(input, outcome)| OnlineCalibrationInput {
                            start: &outcome.next,
                            map_edges: input.map_edges.clone(),
                            ..*input
                        });
                let bias = vi_result.keyframes[from].bias;
                let gate_open = outcome.as_ref().is_some_and(|outcome| !outcome.gated);
                let calibrated =
                    calibrated_boundary(solved_input.as_ref(), e, bias, &vi_params, gate_open);
                let BoundaryReading {
                    params: prior_params,
                    edge,
                    calibration: stamp,
                    ..
                } = BoundaryReading::new(
                    calibrated.as_ref(),
                    BoundaryReading::plain(&vi_params, &imu_edges[e], &factory),
                );
                let next = ViBaKeyframe {
                    pose: update.keyframes[to].pose_world_to_cam,
                    ..vi_result.keyframes[to].clone()
                };
                marginalize_frozen(
                    None,
                    &vi_result.keyframes[from],
                    &next,
                    edge,
                    prior_params,
                    sigma,
                    prior_params.boundary_imu_info_scale,
                )
                .ok()
                .map(|prior| stamped(prior, snapshot, to, stamp))
            })
        });
        update.prior_update = match next {
            Some(prior) => PriorUpdate::Set(Box::new(prior)),
            // A stored prior on a keyframe this solve freed describes
            // states it moved.
            None if prior_in_active_set(snapshot, active_start) => PriorUpdate::Clear,
            None => PriorUpdate::Keep,
        };
    }
    update.solve_stats = Some(LocalBaStats {
        initial_cost: vi_result.initial_cost,
        final_cost: vi_result.final_cost,
        iterations: vi_result.iterations,
        converged: vi_result.converged,
        depth_rows_gated: vi_result.depth_rows_gated,
        points_reseeded: vi_result.points_reseeded,
        cheirality_rejections: vi_result.cheirality_rejections,
        cheirality_points_held: vi_result.cheirality_points_held,
        points_rejected,
        calibration_gated: outcome.as_ref().is_some_and(|outcome| outcome.gated),
        calibration_columns: outcome.as_ref().map_or(0, |outcome| outcome.columns),
        calibration_edges_without_samples: outcome
            .as_ref()
            .map_or(0, |outcome| outcome.edges_without_samples),
    });
    update.online_calibration = outcome.map(|outcome| outcome.next);
    update
}

/// How a solve reads its boundary edge, for the prior that stands in for it.
#[derive(Clone, Copy)]
struct BoundaryReading<'a> {
    params: &'a ViBaParams,
    edge: &'a preintegration::ImuFactor,
    /// The online calibration `params` and `edge` are under.
    calibration: &'a CalibrationStamp,
    /// The solve re-integrates its IMU edges from raw samples.
    reintegrates: bool,
}

impl<'a> BoundaryReading<'a> {
    fn plain(
        params: &'a ViBaParams,
        edge: &'a preintegration::ImuFactor,
        factory: &'a CalibrationStamp,
    ) -> Self {
        Self {
            params,
            edge,
            calibration: factory,
            reintegrates: false,
        }
    }

    /// As `calibrated` reads the edge, or as the plain solve does.
    fn new(calibrated: Option<&'a schur::CalibratedBoundary>, plain: Self) -> Self {
        calibrated.map_or(plain, |boundary| Self {
            params: &boundary.params,
            edge: &boundary.edge,
            calibration: &boundary.stamp,
            reintegrates: boundary.reintegrates,
        })
    }
}

/// Why a window has no carried boundary prior: the solve falls back to the
/// scaled edge, and its own result starts a new chain.
struct NoPrior(String);

/// The boundary prior for the window whose boundary IMU edge is `edge`: the
/// map's prior if it is already on the edge's active keyframe, or moved onto
/// it by eliminating the frozen keyframes from the prior's up to the edge's,
/// along the snapshot's IMU edges (a skipped job, or a smaller window after
/// a large one, leaves it several behind). A prior on a keyframe inside the
/// active set is not carried: the solve frees that keyframe and the frozen
/// states the prior was linearized at, so it would describe states that no
/// longer exist. The walk takes at most one edge
/// per snapshot keyframe: each step moves to a strictly later slot, no
/// later than the edge's `from`.
///
/// A prior already on the edge's active keyframe was eliminated over the
/// edge's old preintegration; when this solve repropagated the edge
/// (`repropagated`), that prior is not reused. A prior formed under another
/// online calibration than this solve's is neither reused nor moved on: one
/// more elimination would join the two models under this solve's stamp. The
/// walk reads the snapshot's interior edges as they are, so it is refused
/// when this solve re-integrates its edges.
fn carried_prior<D>(
    snapshot: &BaSnapshot<D>,
    keyframes: &[ViBaKeyframe],
    reading: BoundaryReading<'_>,
    repropagated: bool,
    sigma: FrozenPoseSigma,
) -> Result<MarginalPrior, NoPrior> {
    let BoundaryReading {
        params,
        edge,
        calibration,
        reintegrates,
    } = reading;
    let (from, to) = (edge.from_idx, edge.to_idx);
    let frame = |slot: usize| snapshot.keyframes()[slot].frame.idx;
    let slot_of = |idx: usize| {
        snapshot
            .keyframes()
            .iter()
            .position(|kf| kf.frame.idx == idx)
    };
    let stored = snapshot
        .marginal_prior()
        .ok_or_else(|| NoPrior("no prior".into()))?;
    if !stored.is_finite() {
        return Err(NoPrior(format!(
            "prior on kf {} not finite",
            stored.frame_idx
        )));
    }
    if stored.calibration != *calibration {
        return Err(NoPrior(format!(
            "prior on kf {} formed under another calibration",
            stored.frame_idx
        )));
    }
    let stale = |prior: &MarginalPrior, slot: usize| {
        prior
            .is_stale(&keyframes[slot])
            .then(|| NoPrior(format!("stale on kf {}", prior.frame_idx)))
    };
    if stored.frame_idx == frame(to) {
        if repropagated {
            return Err(NoPrior(format!(
                "boundary {} -> {} repropagated",
                frame(from),
                frame(to)
            )));
        }
        return match stale(stored, to) {
            Some(reason) => Err(reason),
            None => Ok(stored.clone()),
        };
    }
    let mismatch = || {
        format!(
            "prior on kf {}, boundary {} -> {}",
            stored.frame_idx,
            frame(from),
            frame(to)
        )
    };
    let mut slot = slot_of(stored.frame_idx)
        .filter(|&slot| slot <= from)
        .ok_or_else(|| NoPrior(mismatch()))?;
    let eliminate =
        |prior: &MarginalPrior, frozen: usize, next: usize, edge: &preintegration::ImuFactor| {
            if let Some(reason) = stale(prior, frozen) {
                return Err(reason);
            }
            marginalize_frozen(
                Some(prior),
                &keyframes[frozen],
                &keyframes[next],
                edge,
                params,
                sigma,
                1.0,
            )
            .map(|prior| stamped(prior, snapshot, next, calibration))
            .map_err(|e| NoPrior(e.to_string()))
        };
    if slot < from && reintegrates {
        return Err(NoPrior(format!(
            "no walk from kf {} over edges as stored",
            stored.frame_idx
        )));
    }
    let mut chained: Option<MarginalPrior> = None;
    while slot < from {
        let next_edge = snapshot
            .imu_factors()
            .iter()
            .find(|f| f.prev_kf_idx == frame(slot))
            .and_then(|f| {
                let next = slot_of(f.curr_kf_idx).filter(|&next| next > slot && next <= from)?;
                Some(preintegration::ImuFactor::new(
                    slot,
                    next,
                    f.preintegrated.clone(),
                ))
            })
            .ok_or_else(|| NoPrior(format!("no edge on from kf {}", frame(slot))))?;
        let prior = eliminate(
            chained.as_ref().unwrap_or(stored),
            slot,
            next_edge.to_idx,
            &next_edge,
        )?;
        slot = next_edge.to_idx;
        chained = Some(prior);
    }
    eliminate(chained.as_ref().unwrap_or(stored), from, to, edge)
}

/// Whether the snapshot's stored prior sits on a keyframe at or after
/// `active_start`, one the solve frees.
fn prior_in_active_set<D>(snapshot: &BaSnapshot<D>, active_start: usize) -> bool {
    snapshot.marginal_prior().is_some_and(|prior| {
        snapshot.keyframes()[active_start..]
            .iter()
            .any(|kf| kf.frame.idx == prior.frame_idx)
    })
}

/// `prior` as the prior on snapshot slot `slot`, in the snapshot's epoch,
/// formed under `calibration`.
fn stamped<D>(
    prior: MarginalPrior,
    snapshot: &BaSnapshot<D>,
    slot: usize,
    calibration: &CalibrationStamp,
) -> MarginalPrior {
    MarginalPrior {
        frame_idx: snapshot.keyframes()[slot].frame.idx,
        world_epoch: snapshot.world_epoch(),
        calibration: calibration.clone(),
        ..prior
    }
}

/// The window observations `rule` erases at the solution. `links[o]` is
/// observation `o`'s map link; `newest_slot` the newest keyframe's slot.
///
/// The χ² thresholds hold for a residual whitened by the keypoint's octave
/// sigma: a solve at unit weights left it in px², so the test divides it by
/// that sigma; an `OctaveScaled` solve already did, with the same sigma.
fn window_outliers(
    rule: &OutlierErase,
    (observations, links): (&[BaObservation], &[WindowLink]),
    result: &ViBaResult,
    keep: &[bool],
    (newest_slot, information, pyramid): (usize, VisualInformation, ScalePyramid),
) -> OutlierSelection {
    debug_assert_eq!(links.len(), observations.len());
    let candidates = observations
        .iter()
        .zip(links)
        .enumerate()
        .map(|(o, (obs, link))| EraseCandidate {
            link: OutlierLink {
                key: link.key,
                landmark: link.landmark,
                newest: obs.pose_idx == newest_slot,
            },
            fixed_pose: obs.fixed_pose,
            residual: result.residuals.get(o).and_then(Option::as_ref),
            sigma_px: information
                .is_unit()
                .then(|| VisualInformation::OctaveScaled.sigma_px(link.octave, pyramid)),
            guarded: !keep.get(obs.point_idx).copied().unwrap_or(true),
        });
    select_outliers(rule, candidates)
}

fn debug_erase_line(newest_kf: usize, s: &OutlierSelection) {
    debug_eprintln!(
        "[vi_ba] ERASE kf={newest_kf} tested={} erase={} newest={}/{} fixed={}/{} \
            depth_nonpositive={} guard_skipped={}",
        s.tested.tested,
        s.links.len(),
        s.erased_newest,
        s.tested.tested_newest,
        s.erased_fixed,
        s.tested_fixed,
        s.depth_nonpositive,
        s.guard_skipped,
    );
}

/// Per window landmark, whether its optimized position may be written back:
/// not behind any keyframe observing it, and not flung far (its distance from
/// the nearest observer grown more than [`WRITE_BACK_MAX_GROWTH`]-fold and
/// beyond [`WRITE_BACK_FAR_M`]). States are `(keyframes, landmarks)` before
/// and after the solve.
///
/// `camera_from_primary(o)` is observation `o`'s secondary rig camera
/// extrinsic, `None` for the primary camera.
pub(super) fn landmarks_to_write_back(
    observations: &[BaObservation],
    camera_from_primary: impl Fn(usize) -> Option<Pose3d>,
    before: (&[ViBaKeyframe], &[Vec3F64]),
    after: (&[ViBaKeyframe], &[Vec3F64]),
) -> Vec<bool> {
    let n = after.1.len();
    let mut behind = vec![false; n];
    let mut nearest = vec![(f64::INFINITY, f64::INFINITY); n];
    let camera_centre = |pose: &Pose3d| pose.camera_centre();
    for (o, obs) in observations.iter().enumerate() {
        let (Some(kf_before), Some(kf_after)) =
            (before.0.get(obs.pose_idx), after.0.get(obs.pose_idx))
        else {
            continue;
        };
        let extrinsic = camera_from_primary(o);
        let in_camera = |pose: &Pose3d| match &extrinsic {
            Some(t) => t.compose(pose),
            None => *pose,
        };
        let (pose_before, pose_after) = (in_camera(&kf_before.pose), in_camera(&kf_after.pose));
        let (Some(p_before), Some(p_after)) =
            (before.1.get(obs.point_idx), after.1.get(obs.point_idx))
        else {
            continue;
        };
        let j = obs.point_idx;
        behind[j] |= pose_after.transform_point(p_after).z <= 0.0;
        let d_before = (*p_before - camera_centre(&pose_before)).length();
        let d_after = (*p_after - camera_centre(&pose_after)).length();
        nearest[j] = (nearest[j].0.min(d_before), nearest[j].1.min(d_after));
    }
    (0..n)
        .map(|j| {
            let (d_before, d_after) = nearest[j];
            if d_before == f64::INFINITY {
                // Unobserved: the solver did not move it.
                return true;
            }
            let flung = d_after > WRITE_BACK_FAR_M && d_after > WRITE_BACK_MAX_GROWTH * d_before;
            !behind[j] && d_after.is_finite() && !flung
        })
        .collect()
}

/// Secondary cameras of the window's rig, in rig order after the primary;
/// empty outside a rig.
fn rig_observation_cameras<D>(keyframes: &[Keyframe<D>]) -> Vec<RigObservationCamera> {
    keyframes
        .iter()
        .find_map(|kf| kf.frame.rig.geometry.as_ref().filter(|_| kf.frame.is_rig()))
        .map(|rig| {
            rig.views()
                .skip(1)
                .map(|view| RigObservationCamera {
                    camera: view.pinhole.clone(),
                    camera_from_primary: *view.camera_from_primary,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Observations of a window with, per observation, its rig camera, its
/// pixel sigma (empty at unit information) and, when asked, its map link.
struct WindowObservations {
    observations: Vec<BaObservation>,
    views: Vec<u8>,
    sigma_px: Vec<f32>,
    links: Vec<WindowLink>,
}

/// An observation's keyframe feature, landmark id and keypoint octave.
struct WindowLink {
    key: ObservationKey,
    landmark: usize,
    octave: u8,
}

/// Live landmarks a BA window observes, ordered by ascending map index; a
/// landmark's position in `global` is its solver index.
struct WindowPoints {
    global: Vec<usize>,
    /// Snapshot slot of each landmark in `global`.
    slots: Vec<usize>,
    local_of: HashMap<usize, usize>,
    positions: Vec<Vec3F64>,
}

impl WindowPoints {
    /// With `all_cameras` unset only landmarks a primary-camera feature
    /// holds: a single-camera solve has no rows for the others, and a point
    /// without rows has a singular block.
    fn collect<'a>(
        snapshot: &BaSnapshot,
        keyframes: impl IntoIterator<Item = &'a Keyframe>,
        all_cameras: bool,
    ) -> Self {
        let mut unique: HashSet<usize> = HashSet::new();
        for kf in keyframes {
            let held = kf
                .map_point_by_desc_idx
                .iter()
                .enumerate()
                .filter(|&(desc_idx, _)| all_cameras || kf.frame.camera_of(desc_idx) == 0)
                .filter_map(|(_, mp)| mp.as_ref());
            for &mp_idx in held {
                if let Some(slot) = snapshot.landmark_slot(mp_idx)
                    && !snapshot.map_points()[slot].culled
                {
                    unique.insert(mp_idx);
                }
            }
        }
        let mut global: Vec<usize> = unique.into_iter().collect();
        global.sort_unstable();
        let slots: Vec<usize> = global
            .iter()
            .filter_map(|&idx| snapshot.landmark_slot(idx))
            .collect();
        let local_of = global
            .iter()
            .enumerate()
            .map(|(local, &global)| (global, local))
            .collect();
        let positions = slots
            .iter()
            .map(|&slot| snapshot.map_points()[slot].position)
            .collect();
        Self {
            global,
            slots,
            local_of,
            positions,
        }
    }

    fn is_empty(&self) -> bool {
        self.global.is_empty()
    }

    /// Reprojection (and stereo depth) observations of the window's landmarks
    /// from each `(pose_idx, keyframe, fixed)` in order, by the primary
    /// camera only: the single-camera solvers cannot model a rig's other
    /// cameras.
    fn observations<'a>(
        &self,
        poses: impl IntoIterator<Item = (usize, &'a Keyframe, bool)>,
        camera: &PinholeCamera,
    ) -> Vec<BaObservation> {
        let unit = (VisualInformation::Unit, ScalePyramid::ORB);
        let fixed = (StereoDepthSigma::Fixed, None);
        self.observations_with_views(poses, camera, false, unit, fixed, false)
            .observations
    }

    /// Like [`Self::observations`], with every rig camera's observations
    /// when `all_cameras` is set, each one's rig camera index, each one's
    /// pixel sigma under `information` (empty when it is unit) and, with
    /// `with_links`, each one's map link (empty otherwise).
    fn observations_with_views<'a>(
        &self,
        poses: impl IntoIterator<Item = (usize, &'a Keyframe, bool)>,
        camera: &PinholeCamera,
        all_cameras: bool,
        (information, pyramid): (VisualInformation, ScalePyramid),
        stereo_depth: (StereoDepthSigma, Option<f32>),
        with_links: bool,
    ) -> WindowObservations {
        let mut observations = Vec::new();
        let mut views = Vec::new();
        let mut sigmas = Vec::new();
        let mut links = Vec::new();
        for (pose_idx, kf, fixed_pose) in poses {
            for (desc_idx, mp_opt) in kf.map_point_by_desc_idx.iter().enumerate() {
                let Some((mp_idx, &point_idx)) =
                    mp_opt.and_then(|mp_idx| Some((mp_idx, self.local_of.get(&mp_idx)?)))
                else {
                    continue;
                };
                let view = kf.frame.camera_of(desc_idx);
                if view != 0 && !all_cameras {
                    continue;
                }
                if let Some(pixel) = kf.frame.undistorted_xy(desc_idx, camera) {
                    let observation = BaObservation {
                        pose_idx,
                        point_idx,
                        pixel,
                        fixed_pose,
                        ..Default::default()
                    };
                    observations.push(with_stereo_depth(observation, kf, desc_idx, stereo_depth));
                    views.push(view as u8);
                    let octave = kf.frame.features.octaves.get(desc_idx).copied();
                    if !information.is_unit() {
                        sigmas.push(information.sigma_px(octave.unwrap_or(0), pyramid));
                    }
                    if with_links {
                        let key = ObservationKey {
                            keyframe_idx: kf.frame.idx,
                            feature_idx: desc_idx,
                        };
                        links.push(WindowLink {
                            key,
                            landmark: mp_idx,
                            octave: octave.unwrap_or(0),
                        });
                    }
                }
            }
        }
        WindowObservations {
            observations,
            views,
            sigma_px: sigmas,
            links,
        }
    }

    fn write_back(&self, optimized: &[Vec3F64], map_points: &mut [Vec3F64]) {
        for (&slot, point) in self.slots.iter().zip(optimized) {
            if let Some(mp) = map_points.get_mut(slot) {
                *mp = *point;
            }
        }
    }

    /// [`Self::write_back`] of the landmarks whose `keep` is true.
    fn write_back_where(&self, optimized: &[Vec3F64], keep: &[bool], map_points: &mut [Vec3F64]) {
        for ((&slot, point), _) in self
            .slots
            .iter()
            .zip(optimized)
            .zip(keep)
            .filter(|(_, keep)| **keep)
        {
            if let Some(mp) = map_points.get_mut(slot) {
                *mp = *point;
            }
        }
    }
}

/// `observation` with the stereo depth of `kf`'s keypoint `desc_idx` attached when
/// it has one, weighted by `model` (`bf` = focal × baseline, px·m), anchoring the
/// BA's metric scale; otherwise a pure reprojection observation.
fn with_stereo_depth(
    observation: BaObservation,
    kf: &Keyframe,
    desc_idx: usize,
    (model, bf): (StereoDepthSigma, Option<f32>),
) -> BaObservation {
    match kf.frame.stereo_depth(desc_idx) {
        Some(z) => observation.with_depth(z, model.sigma_m(z, bf)),
        None => observation,
    }
}

/// Returns (mean_sq_reproj_error, median_depth_in_kf0_frame, kf1_translation_norm).
fn initial_ba_diagnostics(
    poses: &[Pose3d],
    points: &[Vec3F64],
    observations: &[BaObservation],
    camera: &PinholeCamera,
) -> (f64, f64, f64) {
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for obs in observations {
        if let (Some(pose), Some(pt)) = (poses.get(obs.pose_idx), points.get(obs.point_idx))
            && let Some(err_sq) = camera.reprojection_error_sq_world(
                pose,
                pt,
                obs.pixel[0] as f64,
                obs.pixel[1] as f64,
            )
        {
            sum_sq += err_sq;
            count += 1;
        }
    }
    let mean_sq = if count > 0 {
        sum_sq / count as f64
    } else {
        0.0
    };

    let median_depth = match poses.first() {
        Some(kf0) => {
            let mut depths: Vec<f64> = points
                .iter()
                .map(|p| kf0.transform_point(p).z)
                .filter(|&z| z > 0.0)
                .collect();
            if depths.is_empty() {
                0.0
            } else {
                let mid = depths.len() / 2;
                depths.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                depths[mid]
            }
        }
        None => 0.0,
    };

    let kf1_t_norm = poses.get(1).map(|p| p.translation.length()).unwrap_or(0.0);

    (mean_sq, median_depth, kf1_t_norm)
}

#[cfg(test)]
#[path = "tests/bundle_adjustment.rs"]
pub(crate) mod tests;
