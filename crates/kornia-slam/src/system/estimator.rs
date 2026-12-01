//! Per-frame estimator state carried across frames: the IMU covariance trust
//! (OpenVINS gates on the propagated marginal, `Propagator.cpp:33-130`) and
//! ORB-SLAM3's pose-inertial solve per frame. Each part is behind its
//! setting; the defaults read none of it.

use std::collections::HashMap;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat15F64, SMatF64, Vec2F64, Vec3F64};
use kornia_factors::inertial::NavState;
use kornia_factors::inertial::preintegration::propagate_state_covariance;
use kornia_sensors::imu::{ImuBias, PreintegratedImu};

use crate::Frame;
use crate::inertial::trust::{ImuTrust, ImuTrustMode};
use crate::mapping::ba::schur::RigObservationCamera;
use crate::mapping::map::ImuFactor;
use crate::mapping::{Keyframe, Map, MapPoint};
use crate::tracking::motion::{InertialPrediction, predict_pose};
use crate::tracking::pose_estimation::Estimate;
use crate::tracking::pose_estimation::map_projection::{
    KeyframeObservations, MapProjectionRejectReason,
};
use crate::tracking::pose_estimation::pose_inertial::{
    Anchor, FrameNavState, NavPrior, PoseInertialObservation, solve_pose_inertial,
};
use crate::tracking::pose_gate::ConsistencyScale;
use crate::tracking::{KeyframeEvidence, KeyframeRules};

use super::stillness::StillnessState;
use super::{PoseInertial, PoseInertialMinInliers, RunCounters, SlamSystem, SnapbackFix};

/// ORB-SLAM3 stays visual for `mMaxFrames` frames after a relocalization
/// (`Tracking.cc:2973`): one second at the camera rate.
const VISUAL_AFTER_RELOCALIZATION_SEC: f64 = 1.0;
/// Longest window a keyframe is held exact over: white-noise information
/// alone overstates a longer gap.
const MAX_FIXED_WINDOW_SEC: f64 = 1.0;

/// Estimator state carried across frames.
#[derive(Debug, Default)]
pub(super) struct EstimatorState {
    /// The newest keyframe's id, the world epoch it was solved in and its
    /// marginal covariance from VI-BA.
    pub(super) newest_marginal: Option<(usize, u64, Mat15F64)>,
    /// The covariance trust of the frame at the timestamp it was taken for.
    pub(super) trust: Option<(f64, ImuTrust)>,
    /// The NIS consistency of frames the pose gate accepted.
    pub(super) innovation_scale: ConsistencyScale,
    pub(super) trusted_before: bool,
    /// Timestamp of the last relocalization.
    pub(super) last_relocalization_sec: Option<f64>,
    /// `Frame::idx` of the last relocalization.
    pub(super) last_relocalization_frame: Option<usize>,
    /// The last frame the pose-inertial solve tracked: its index, the map's
    /// world epoch then, and its prior for the next frame.
    pub(super) frame_prior: Option<(usize, u64, NavPrior)>,
    /// A local-BA write-back changed the map since the last solve
    /// (ORB-SLAM3's `mbMapUpdated`).
    pub(super) map_changed: bool,
    /// `snapback_fix`: the next tracked frame is solved from the corrected
    /// keyframe.
    pub(super) anchor_next_frame: bool,
}

/// What an accepted pose-inertial solve writes into the state; applied only
/// once the frame's pose is accepted.
pub(super) struct PoseInertialCommit {
    velocity: Vec3F64,
    bias: ImuBias,
    /// The frame index, world epoch and marginal prior for the next frame.
    prior: Option<(usize, u64, NavPrior)>,
    keyframe_anchored: bool,
}

/// What a frame writes before its deferred extraction can still fail: the
/// propagated velocity and bias, the estimators' tallies, the covariance
/// trust and the still-device detector. Restored on that failure, so the
/// retry counts once.
pub(super) struct FrameRollback {
    velocity_world: Vec3F64,
    bias: ImuBias,
    counters: RunCounters,
    trust: Option<(f64, ImuTrust)>,
    trusted_before: bool,
    search_scale_override: Option<f32>,
    stillness: StillnessState,
}

/// What the pose-inertial solve of a frame starts from.
enum SolveAnchor {
    /// The last keyframe, held fixed, from its timestamp.
    Keyframe(FrameNavState, f64),
    /// The previous frame under its prior; boxed, as it is ten times the
    /// keyframe variant.
    Frame(Box<NavPrior>),
}

/// A keyframe's inertial state, copied out of the map.
struct KeyframeNav {
    pose_cw: Pose3d,
    velocity: Vec3F64,
    bias: ImuBias,
}

impl KeyframeNav {
    fn of(kf: &Keyframe) -> Self {
        Self {
            pose_cw: kf.frame.pose_world_to_cam,
            velocity: kf.velocity_world,
            bias: kf.imu_bias,
        }
    }

    fn nav_state(&self) -> NavState<'_> {
        NavState {
            pose_cw: &self.pose_cw,
            velocity: self.velocity,
            bias: self.bias,
        }
    }
}

impl SlamSystem {
    pub(super) fn rollback_point(&self) -> FrameRollback {
        FrameRollback {
            velocity_world: self.state.velocity_world,
            bias: self.inertial.bias,
            counters: self.counters,
            trust: self.estimator.trust,
            trusted_before: self.estimator.trusted_before,
            search_scale_override: self.tracker.search_scale_override(),
            stillness: self.stillness.clone(),
        }
    }

    pub(super) fn roll_back(&mut self, point: FrameRollback) {
        self.state.velocity_world = point.velocity_world;
        self.inertial.bias = point.bias;
        self.counters = point.counters;
        self.estimator.trust = point.trust;
        self.estimator.trusted_before = point.trusted_before;
        self.tracker
            .set_search_scale_override(point.search_scale_override);
        self.stillness = point.stillness;
    }

    /// Under [`ImuTrustMode::Covariance`], decides this frame's trust from its
    /// predicted pose and caches it; the search scale goes to the tracker.
    /// A pose the IMU did not predict (`inertial` false: no sample in the
    /// frame's window, so the visual model guessed) is not trusted.
    pub(super) fn update_imu_trust(
        &mut self,
        frame_idx: usize,
        timestamp_sec: f64,
        predicted_pose: &Pose3d,
        inertial: bool,
    ) {
        let ImuTrustMode::Covariance { search_sigmas } = self.tracking_config.imu_trust else {
            return;
        };
        let trust = if inertial {
            self.covariance_trust(timestamp_sec, predicted_pose, search_sigmas)
        } else {
            ImuTrust::by_time(false)
        };
        if self.estimator.trusted_before && !trust.trusted {
            self.counters.imu_trust_lost += 1;
        }
        self.estimator.trusted_before = trust.trusted;
        self.estimator.trust = Some((timestamp_sec, trust));
        self.tracker.set_search_scale_override(trust.search_scale);
        if self.debug {
            debug_line!(
                self,
                "[trust] frame={frame_idx} t={timestamp_sec:.6} trusted={} sigma_px={:.2} scale={:.2}",
                u8::from(trust.trusted),
                trust.pixel_sigma.unwrap_or(f64::NAN),
                trust.search_scale.unwrap_or(f32::NAN),
            );
        }
    }

    /// The covariance rule at `timestamp_sec`: the cached verdict of this
    /// frame, or one taken at the current pose.
    pub(super) fn cached_covariance_trust(
        &self,
        timestamp_sec: f64,
        search_sigmas: f64,
    ) -> ImuTrust {
        match self.estimator.trust {
            Some((t, trust)) if t == timestamp_sec => trust,
            _ => self.covariance_trust(timestamp_sec, &self.state.pose_world_to_cam, search_sigmas),
        }
    }

    /// Trusted while `search_sigmas` predicted pixel sigmas fit inside the
    /// widest projection search; the search scale follows the spread. Without
    /// a marginal yet, the time rule decides.
    fn covariance_trust(
        &self,
        timestamp_sec: f64,
        predicted_pose: &Pose3d,
        search_sigmas: f64,
    ) -> ImuTrust {
        let by_time = ImuTrust::by_time(self.trusted_by_time(timestamp_sec));
        if !self.state.imu_initialized {
            return by_time;
        }
        let Some(covariance) = self.predicted_covariance(timestamp_sec, predicted_pose) else {
            return by_time;
        };
        let Some(pixel_sigma) = self.pixel_sigma(&covariance, predicted_pose) else {
            return by_time;
        };
        let config = self.tracker.map_projection_config();
        let radius = f64::from(config.projection.search_radius);
        let lost_scale = f64::from(config.lost_search_scale);
        let spread = search_sigmas * pixel_sigma;
        let trusted = spread <= lost_scale * radius;
        ImuTrust {
            trusted,
            search_scale: trusted.then(|| (spread / radius).max(1.0).min(lost_scale) as f32),
            pixel_sigma: Some(pixel_sigma),
            covariance: Some(covariance),
        }
    }

    /// The newest marginal propagated along the keyframe IMU chain to the last
    /// keyframe, then through this frame's window to `predicted_pose`. `None`
    /// when no IMU edge chain links them, or the map has changed world since
    /// the marginal was solved.
    pub(super) fn predicted_covariance(
        &self,
        timestamp_sec: f64,
        predicted_pose: &Pose3d,
    ) -> Option<Mat15F64> {
        self.covariance_over(&self.keyframe_window(timestamp_sec)?, predicted_pose)
    }

    /// The IMU window from the last keyframe to `timestamp_sec`, the one the
    /// keyframe-anchored prediction and its covariance both integrate.
    pub(super) fn keyframe_window(&self, timestamp_sec: f64) -> Option<PreintegratedImu> {
        let last_kf_sec = self.inertial.last_keyframe_timestamp_sec?;
        let (preintegrated, _) =
            self.inertial
                .preintegrate_window(self.rig.imu_noise(), last_kf_sec, timestamp_sec);
        Some(preintegrated)
    }

    /// [`Self::predicted_covariance`] over an already integrated keyframe
    /// `window`.
    pub(super) fn covariance_over(
        &self,
        window: &PreintegratedImu,
        predicted_pose: &Pose3d,
    ) -> Option<Mat15F64> {
        let (marginal_kf, marginal_epoch, marginal) = self.estimator.newest_marginal?;
        let last_kf = self.state.last_keyframe_idx?;
        let gravity = self.inertial.gravity_world;
        let t_bc = self.rig.camera_to_body();
        let (mut covariance, last) = {
            let map = self.map.lock().ok()?;
            if map.world_epoch() != marginal_epoch {
                return None;
            }
            // A marginal at the last keyframe, the usual case, needs no edge
            // and so no per-frame table.
            let edges: HashMap<(usize, usize), &ImuFactor> = if marginal_kf == last_kf {
                HashMap::new()
            } else {
                map.imu_factors()
                    .iter()
                    .map(|edge| ((edge.prev_kf_idx, edge.curr_kf_idx), edge))
                    .collect()
            };
            // Live keyframes in map order: each step takes the edge to the
            // next one, not whichever edge from this keyframe is listed first.
            let keyframes = map.keyframes();
            let start = keyframes
                .iter()
                .position(|kf| kf.frame.idx == marginal_kf)?;
            let mut covariance = marginal;
            let mut current = KeyframeNav::of(&keyframes[start]);
            let mut current_idx = marginal_kf;
            for next_kf in &keyframes[start + 1..] {
                if current_idx == last_kf {
                    break;
                }
                let next_idx = next_kf.frame.idx;
                let edge = edges.get(&(current_idx, next_idx))?;
                let next = KeyframeNav::of(next_kf);
                covariance = propagate_state_covariance(
                    current.nav_state(),
                    &covariance,
                    next.nav_state(),
                    &edge.preintegrated,
                    &gravity,
                    t_bc.as_ref(),
                )?;
                (current, current_idx) = (next, next_idx);
            }
            (current_idx == last_kf).then_some((covariance, current))?
        };
        if window.dt > 0.0 {
            let frame = NavState {
                pose_cw: predicted_pose,
                velocity: self.state.velocity_world,
                bias: self.inertial.bias,
            };
            covariance = propagate_state_covariance(
                last.nav_state(),
                &covariance,
                frame,
                window,
                &gravity,
                t_bc.as_ref(),
            )?;
        }
        Some(covariance)
    }

    /// This frame's pose predicted from the last keyframe's pose and velocity
    /// over the keyframe `window` ([`Self::keyframe_window`]): the mean
    /// [`Self::covariance_over`] describes, not the previous frame's
    /// prediction, which already holds the visual poses since the keyframe.
    pub(super) fn keyframe_prediction(&self, window: &PreintegratedImu) -> Option<Pose3d> {
        let keyframe = {
            let map = self.map.lock().ok()?;
            KeyframeNav::of(map.get_keyframe(self.state.last_keyframe_idx?)?)
        };
        let (pose, _) = predict_pose(
            keyframe.pose_cw,
            None,
            keyframe.velocity,
            Some(InertialPrediction {
                preintegrated: window,
                camera_to_body: self.rig.camera_to_body(),
                gravity_world: self.inertial.gravity_world,
            }),
        );
        Some(pose)
    }

    /// [`pixel_sigma_px`] at `predicted_pose` and the reference keyframe's
    /// median landmark depth.
    fn pixel_sigma(&self, covariance: &Mat15F64, predicted_pose: &Pose3d) -> Option<f64> {
        let depth = self.reference_median_depth()?;
        pixel_sigma_px(
            covariance,
            predicted_pose.camera_centre(),
            self.camera.fx,
            depth,
        )
    }

    /// Median camera-frame depth of the reference keyframe's landmarks.
    fn reference_median_depth(&self) -> Option<f64> {
        let map = self.map.lock().ok()?;
        map.scene_median_depth(self.state.current_keyframe_idx?)
    }

    /// Under `tracking.pose_inertial`, refines a tracked `estimate` with the
    /// pose-inertial solve, and returns the frame's velocity, bias and next
    /// prior as a commit for [`Self::apply_pose_inertial`]; the state is not
    /// written. Fails when the solve keeps fewer inliers than the
    /// `tracking.pose_inertial_min_inliers` bar: the frame is rejected, as
    /// ORB-SLAM3 fails it. Without a solve the visual estimate stays.
    pub(super) fn refine_pose_inertial(
        &mut self,
        frame: &Frame,
        estimate: &mut Estimate,
        prev_timestamp: f64,
        timestamp_sec: f64,
    ) -> Result<Option<PoseInertialCommit>, MapProjectionRejectReason> {
        let mode = self.pose_inertial_mode();
        if mode == PoseInertial::Off
            || !self.state.imu_initialized
            || self.recently_relocalized(timestamp_sec)
        {
            return Ok(None);
        }
        let Some(anchor) = self.solve_anchor(mode, frame.idx) else {
            return Ok(None);
        };
        let (start_sec, keyframe_anchored) = match &anchor {
            SolveAnchor::Keyframe(_, kf_sec) => (*kf_sec, true),
            SolveAnchor::Frame(_) => (prev_timestamp, false),
        };
        let (preintegrated, _) =
            self.inertial
                .preintegrate_window(self.rig.imu_noise(), start_sec, timestamp_sec);
        if preintegrated.dt <= 0.0 || (keyframe_anchored && preintegrated.dt > MAX_FIXED_WINDOW_SEC)
        {
            return Ok(None);
        }
        let (observations, match_of_row) =
            self.indexed_pose_inertial_observations(frame, &estimate.matches);
        let initial = FrameNavState {
            pose_cw: estimate.pose,
            velocity: self.state.velocity_world,
            bias: self.inertial.bias,
        };
        let solution = solve_pose_inertial(
            match &anchor {
                SolveAnchor::Keyframe(state, _) => Anchor::Fixed(state),
                SolveAnchor::Frame(prior) => Anchor::Prior(prior),
            },
            &preintegrated,
            self.inertial.gravity_world,
            self.rig.camera_to_body(),
            &rig_observation_cameras(frame),
            &self.camera,
            initial,
            &observations,
        );
        let inliers = solution.inliers.iter().filter(|&&inlier| inlier).count();
        let min_inliers = self.pose_inertial_min_inliers();
        if self.debug {
            debug_line!(
                self,
                "[pose_inertial] frame={} anchor={} inliers={inliers} imu_chi2={:.3} prior_pd={}",
                frame.idx,
                if keyframe_anchored { "kf" } else { "frame" },
                solution.imu_chi2,
                u8::from(solution.prior.is_some()),
            );
        }
        if inliers < min_inliers {
            self.counters.pose_inertial_rejects += 1;
            return Err(MapProjectionRejectReason::LowPnpInliers);
        }
        estimate.pose = solution.state.pose_cw;
        estimate.inliers = inliers;
        // The solve's outliers leave the frame, as ORB-SLAM3 drops them
        // (`mvbOutlier`), so neither the tracks nor the keyframe decision
        // read them.
        let kept: Vec<(usize, usize)> = match_of_row
            .iter()
            .zip(&solution.inliers)
            .filter(|&(_, &inlier)| inlier)
            .map(|(&at, _)| estimate.matches[at])
            .collect();
        // The solve's outliers stay claimed, as the PnP gate's do.
        if self.tracker.map_projection_config().keyframe_observations
            == KeyframeObservations::PnpInliersClaimed
        {
            let mut solved_inlier = vec![false; estimate.matches.len()];
            for (&at, _) in match_of_row
                .iter()
                .zip(&solution.inliers)
                .filter(|&(_, &inlier)| inlier)
            {
                if let Some(flag) = solved_inlier.get_mut(at) {
                    *flag = true;
                }
            }
            let dropped = estimate
                .matches
                .iter()
                .zip(&solved_inlier)
                .filter(|&(_, &inlier)| !inlier)
                .map(|(&pair, _)| pair);
            estimate.withheld.extend(dropped);
        }
        estimate.matches = kept;
        let epoch = self.map.lock().ok().map(|map| map.world_epoch());
        Ok(Some(PoseInertialCommit {
            velocity: solution.state.velocity,
            bias: solution.state.bias,
            prior: solution
                .prior
                .zip(epoch)
                .map(|(prior, epoch)| (frame.idx, epoch, prior)),
            keyframe_anchored,
        }))
    }

    /// Writes an accepted frame's pose-inertial solve into the state; without
    /// one, the next frame has no prior to chain from.
    pub(super) fn apply_pose_inertial(&mut self, commit: Option<PoseInertialCommit>) {
        // The anchor is the first accepted frame's; a rejected one keeps it.
        self.estimator.anchor_next_frame = false;
        let Some(commit) = commit else {
            self.estimator.frame_prior = None;
            return;
        };
        self.counters.pose_inertial_solves += 1;
        self.counters.pose_inertial_keyframe_anchored += u64::from(commit.keyframe_anchored);
        self.counters.pose_inertial_prior_dropped += u64::from(commit.prior.is_none());
        self.state.velocity_world = commit.velocity;
        self.inertial.bias = commit.bias;
        self.estimator.frame_prior = commit.prior;
        self.estimator.map_changed = false;
    }

    /// The solve this frame runs: the configured one, or with `snapback_fix`
    /// a `LastKeyframe` solve on the first tracked frame after a write-back
    /// (`Tracking.cc:2982-2991` without the rest of `OrbSlam3`).
    pub(super) fn pose_inertial_mode(&self) -> PoseInertial {
        match self.tracking_config.pose_inertial {
            PoseInertial::Off
                if self.tracking_config.snapback_fix == SnapbackFix::AnchorNextFrame
                    && self.estimator.anchor_next_frame =>
            {
                PoseInertial::LastKeyframe
            }
            mode => mode,
        }
    }

    /// The inliers a pose-inertial solve must keep.
    fn pose_inertial_min_inliers(&self) -> usize {
        let config = self.tracker.map_projection_config();
        match self.tracking_config.pose_inertial_min_inliers {
            PoseInertialMinInliers::Visual => config.pnp.min_inliers,
            PoseInertialMinInliers::WithPrediction => config.min_inliers_with_prediction,
        }
    }

    /// Whether the frame falls in the visual-only stretch after the last
    /// relocalization, [`VISUAL_AFTER_RELOCALIZATION_SEC`].
    fn recently_relocalized(&self, timestamp_sec: f64) -> bool {
        self.estimator
            .last_relocalization_sec
            .is_some_and(|reloc| timestamp_sec - reloc <= VISUAL_AFTER_RELOCALIZATION_SEC)
    }

    /// The previous frame's prior, when it is that frame's and the map has
    /// not changed since.
    fn valid_frame_prior(&self, frame_idx: usize) -> Option<NavPrior> {
        let (prior_frame, epoch, prior) = self.estimator.frame_prior?;
        let live_epoch = self.map.lock().ok()?.world_epoch();
        (!self.estimator.map_changed && prior_frame + 1 == frame_idx && epoch == live_epoch)
            .then_some(prior)
    }

    /// `OrbSlam3` solves from the previous frame under its prior while that
    /// prior is valid (`Tracking.cc:2970-2992`); otherwise, and always with
    /// `LastKeyframe`, from the last keyframe held fixed.
    fn solve_anchor(&self, mode: PoseInertial, frame_idx: usize) -> Option<SolveAnchor> {
        if mode == PoseInertial::OrbSlam3
            && let Some(prior) = self.valid_frame_prior(frame_idx)
        {
            return Some(SolveAnchor::Frame(Box::new(prior)));
        }
        let kf_sec = self.inertial.last_keyframe_timestamp_sec?;
        let map = self.map.lock().ok()?;
        let kf = map.get_keyframe(self.state.last_keyframe_idx?)?;
        Some(SolveAnchor::Keyframe(
            FrameNavState {
                pose_cw: kf.frame.pose_world_to_cam,
                velocity: kf.velocity_world,
                bias: kf.imu_bias,
            },
            kf_sec,
        ))
    }

    /// The tracked matches as reprojection rows: undistorted pixels weighted
    /// by their octave, `1/σ²` with `σ = factor^octave` of the map's scale
    /// pyramid (ORB-SLAM3's `invSigma2`).
    pub(super) fn pose_inertial_observations(
        &self,
        frame: &Frame,
        matches: &[(usize, usize)],
    ) -> Vec<PoseInertialObservation> {
        let Ok(map) = self.map.lock() else {
            return Vec::new();
        };
        matches
            .iter()
            .filter_map(|&found| self.observation_row(&map, frame, found))
            .collect()
    }

    /// [`Self::pose_inertial_observations`], with the position in `matches`
    /// each row came from: a match without a live landmark or pixel has none.
    fn indexed_pose_inertial_observations(
        &self,
        frame: &Frame,
        matches: &[(usize, usize)],
    ) -> (Vec<PoseInertialObservation>, Vec<usize>) {
        let Ok(map) = self.map.lock() else {
            return (Vec::new(), Vec::new());
        };
        matches
            .iter()
            .enumerate()
            .filter_map(|(at, &found)| Some((self.observation_row(&map, frame, found)?, at)))
            .unzip()
    }

    fn observation_row(
        &self,
        map: &Map,
        frame: &Frame,
        (mp_idx, kp_idx): (usize, usize),
    ) -> Option<PoseInertialObservation> {
        let mp = map.map_points().get(mp_idx).filter(|mp| !mp.culled)?;
        let [x, y] = frame.undistorted_xy(kp_idx, &self.camera)?;
        let octave = frame.features.octaves.get(kp_idx).copied().unwrap_or(0);
        Some(PoseInertialObservation {
            point_w: mp.position,
            pixel: Vec2F64::new(f64::from(x), f64::from(y)),
            // Pixel sigma at octave `o` is `factor^o` of the configured pyramid.
            information: map.scale_pyramid().factor.powi(-2 * i32::from(octave)),
            view: u8::try_from(frame.camera_of(kp_idx)).ok()?,
        })
    }
}

/// One-sigma reprojection spread, px: `f · √(σ_θ² + (σ_c / z)²)` from the
/// largest rotation and camera-centre variances at landmark depth `z`.
/// Under `T_cw·Exp(ρ, ω)` the centre `c` moves by `δc = −ρ + [c]×ω`, so its
/// covariance is `A Σ Aᵀ` with `A = [−I | [c]×]`; the ρ block alone grows
/// with the distance from the world origin.
fn pixel_sigma_px(covariance: &Mat15F64, centre: Vec3F64, fx: f64, depth: f64) -> Option<f64> {
    let largest = |block: SMatF64<3, 3>| block.symmetric_eigenvalues().max().max(0.0);
    let a = centre_jacobian(centre);
    let pose: SMatF64<6, 6> = covariance.fixed_view::<6, 6>(0, 0).into_owned();
    let centre_covariance = a * pose * a.transpose();
    let rotation = covariance.fixed_view::<3, 3>(3, 3).into_owned();
    let spread = fx * (largest(rotation) + largest(centre_covariance) / (depth * depth)).sqrt();
    spread.is_finite().then_some(spread)
}

/// `A = [−I | [c]×]`: the centre `c`'s change `δc = A (ρ, ω)` under
/// `T_cw·Exp(ρ, ω)`.
pub(super) fn centre_jacobian(centre: Vec3F64) -> SMatF64<3, 6> {
    let mut a = SMatF64::<3, 6>::zeros();
    a.fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&-SMatF64::<3, 3>::identity());
    a.fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&SMatF64::<3, 3>::new(
            0.0, -centre.z, centre.y, centre.z, 0.0, -centre.x, -centre.y, centre.x, 0.0,
        ));
    a
}

/// The secondary cameras of `frame`'s rig, in rig order after the primary;
/// empty outside a rig.
pub(super) fn rig_observation_cameras(frame: &Frame) -> Vec<RigObservationCamera> {
    frame
        .rig
        .geometry
        .as_ref()
        .filter(|_| frame.is_rig())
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

impl SlamSystem {
    /// `evidence` with what ORB-SLAM3's keyframe rules read; unchanged under
    /// the default rules, which ignore it. `tracked` is the frame and its
    /// `(map point, keypoint)` matches, for the close-point counts; `None`
    /// when the matches do not index the frame's keypoints.
    pub(super) fn with_orb_slam3_evidence(
        &self,
        evidence: KeyframeEvidence,
        frame: &Frame,
        tracked: Option<&[(usize, usize)]>,
    ) -> KeyframeEvidence {
        if self.keyframe_policy.rules == KeyframeRules::Kornia {
            return evidence;
        }
        let (ref_points_min_obs, map_keyframes) = {
            let map = self
                .map
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let map_keyframes = map.keyframes().len();
            // `Tracking.cc:3097-3100`.
            let min_observers = if map_keyframes <= 2 { 2 } else { 3 };
            let ref_points = self
                .state
                .current_keyframe_idx
                .and_then(|ki| map.get_keyframe(ki))
                .map_or(0, |kf| {
                    kf.map_point_by_desc_idx
                        .iter()
                        .flatten()
                        .filter(|&&mp_idx| {
                            map.map_points().get(mp_idx).is_some_and(|mp| {
                                !mp.culled
                                    && orb_slam3_observations(&map, mp, min_observers)
                                        >= min_observers
                            })
                        })
                        .count()
                });
            (ref_points, map_keyframes)
        };
        let (tracked_close, untracked_close) =
            tracked.map_or((0, 0), |matches| self.close_point_counts(frame, matches));
        KeyframeEvidence {
            ref_points_min_obs,
            tracked_close,
            untracked_close,
            recently_lost: self.state.lost_since_sec.is_some(),
            imu_initialized: self.state.imu_initialized,
            // From the capture: a flow stand-in frame carries no depth.
            mono_inertial: self.rig.imu.is_some()
                && self.stereo_baseline_m.is_none()
                && !self.multi_camera,
            // `curr_idx`: a windowed flow stand-in keeps a stale `idx`.
            frames_since_reloc: self
                .estimator
                .last_relocalization_frame
                .map(|reloc| evidence.curr_idx.saturating_sub(reloc)),
            map_keyframes,
            ..evidence
        }
    }

    /// Primary-camera keypoints with a stereo depth closer than the close
    /// depth (ORB-SLAM3's `mThDepth`), tracked and not (`Tracking.cc:3106-3127`).
    /// Counted without a per-frame set: a keypoint matches at most one map
    /// point (`match_by_projection` claims each keypoint once).
    pub(super) fn close_point_counts(
        &self,
        frame: &Frame,
        matches: &[(usize, usize)],
    ) -> (usize, usize) {
        let Some(close_depth) = self.stereo_close_depth else {
            return (0, 0);
        };
        let primary = frame.camera_range(0);
        let is_close = |i: usize| {
            primary.contains(&i)
                && frame
                    .stereo_depth(i)
                    .is_some_and(|z| f64::from(z) < close_depth)
        };
        let close = primary.clone().filter(|&i| is_close(i)).count();
        let tracked_close = matches
            .iter()
            .filter(|&&(_, kp_idx)| is_close(kp_idx))
            .count()
            .min(close);
        (tracked_close, close - tracked_close)
    }
}

/// ORB-SLAM3's observation count of `mp` (`MapPoint.cc:162-165`): 2 for a
/// keyframe whose feature has stereo depth, 1 otherwise; a rig keyframe
/// counts once. Counting stops once it reaches `enough`.
fn orb_slam3_observations(map: &Map, mp: &MapPoint, enough: usize) -> usize {
    let observations = mp.observations();
    let mut count = 0;
    for (i, o) in observations.iter().enumerate() {
        if count >= enough {
            break;
        }
        let seen = observations[..i]
            .iter()
            .any(|p| p.key.keyframe_idx == o.key.keyframe_idx);
        if seen {
            continue;
        }
        count += match map.get_keyframe(o.key.keyframe_idx) {
            Some(kf)
                if !kf.frame.is_rig() && kf.frame.stereo_depth(o.key.feature_idx).is_some() =>
            {
                2
            }
            _ => 1,
        };
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[c]×`, the cross-product matrix of `c`.
    fn hat(c: Vec3F64) -> SMatF64<3, 3> {
        SMatF64::<3, 3>::new(0.0, -c.z, c.y, c.z, 0.0, -c.x, -c.y, c.x, 0.0)
    }

    /// The state covariance of a camera centred at `centre` with isotropic
    /// centre and rotation sigmas, in `T_cw·Exp(ρ, ω)` coordinates:
    /// `ρ = [c]×ω − δc`.
    fn covariance_at(centre: Vec3F64, sigma_c: f64, sigma_theta: f64) -> Mat15F64 {
        let c = hat(centre);
        let omega = SMatF64::<3, 3>::identity() * sigma_theta.powi(2);
        let mut covariance = Mat15F64::identity() * 1e-6;
        covariance.fixed_view_mut::<3, 3>(0, 0).copy_from(
            &(SMatF64::<3, 3>::identity() * sigma_c.powi(2) + c * omega * c.transpose()),
        );
        covariance
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(c * omega));
        covariance
            .fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&(omega * c.transpose()));
        covariance.fixed_view_mut::<3, 3>(3, 3).copy_from(&omega);
        covariance
    }

    /// σ_θ 2 mrad, σ_c 5 mm, z 3 m, f 458 give 1.20 px wherever the camera
    /// is; the ρ block read as the centre's gave 2.87 px at 8.5 m and
    /// 26.06 px at 85 m.
    #[test]
    fn the_pixel_sigma_does_not_grow_with_the_distance_from_the_origin() {
        for distance in [0.0, 8.5, 85.0] {
            let centre = Vec3F64::new(
                distance / 3f64.sqrt(),
                distance / 3f64.sqrt(),
                -distance / 3f64.sqrt(),
            );
            let sigma =
                pixel_sigma_px(&covariance_at(centre, 5e-3, 2e-3), centre, 458.0, 3.0).unwrap();
            assert!((sigma - 1.192).abs() < 5e-3, "{sigma} px at {distance} m");
        }
    }
}
