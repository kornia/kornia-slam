//! Runtime state carried across frames, the system mode, and per-frame results.

use kornia_3d::pose::Pose3d;

use crate::frame::Frame;
use crate::inertial::AlignedTrackingState;
use crate::initialization::two_view::TwoViewRejectReason;
use crate::loop_closure::KeyframeGap;
use crate::pose_conversion::{
    apply_reference_pose_correction, apply_scaled_reference_pose_correction,
};
use crate::system::recovery::BridgeAnchor;
use kornia_algebra::Vec3F64;

/// Status of processing one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingStatus {
    /// Frame tracked successfully.
    Tracked,
    /// Frame processed but rejected (includes bootstrap frames before the map is ready).
    Skipped,
    /// Keyframe accepted and pose chained.
    KeyframeAccepted,
}

/// Result of processing one frame.
#[derive(Debug, Clone)]
pub struct TrackingResult {
    /// Current accumulated world-to-camera pose.
    pub pose_world_to_cam: Pose3d,
    /// Status for this frame.
    pub status: TrackingStatus,
    /// Why the frame was skipped; `None` unless `status` is `Skipped`.
    pub skip: Option<super::SkipKind>,
}

/// Mutable pipeline state carried across frames.
#[derive(Debug, Clone)]
pub(crate) struct SystemState {
    pub pose_world_to_cam: Pose3d,
    pub velocity: Option<Pose3d>,
    /// Metric body velocity in the world frame (m/s); valid once `imu_initialized`.
    pub velocity_world: Vec3F64,
    /// Timestamp of the previous processed frame, bounding the per-frame
    /// preintegration window.
    pub last_frame_timestamp_sec: f64,
    /// Whether visual-inertial initialization succeeded (gates IMU pose prediction).
    pub imu_initialized: bool,
    /// Timestamp (sec) at which inertial initialization completed. IMU-only
    /// pose prediction isn't trustworthy yet for a short window after this,
    /// so a tracking loss shortly after init is treated as fully lost rather
    /// than granted the longer inertial grace period.
    pub imu_init_timestamp_sec: Option<f64>,
    /// Reference keyframe tracking runs against (ORB-SLAM3's `mpReferenceKF`).
    pub current_keyframe_idx: Option<usize>,
    /// Most recently inserted keyframe (ORB-SLAM3's `mpLastKeyFrame`); spaces
    /// keyframe insertion and anchors the next IMU edge. Equal to
    /// `current_keyframe_idx` until the reference keyframe can change on its own.
    pub last_keyframe_idx: Option<usize>,
    /// Timestamp (sec) of the first frame in the current run of tracking
    /// failures, or `None` while tracking is healthy. Drives the
    /// recently-lost grace period (mirrors ORB-SLAM3's `mTimeStampLost`).
    pub lost_since_sec: Option<f64>,
    /// Pose at the end of the last frame tracked before `lost_since_sec`: the
    /// last one with visual support.
    pub pose_before_loss: Option<Pose3d>,
    /// The reference keyframe that pose was tracked against; while coasting
    /// the reference moves on to coast keyframes, and `pose_before_loss`
    /// moves with this one's corrections instead.
    pub loss_anchor_kf: Option<usize>,
    /// Timestamp of `pose_before_loss`: the frame before the loss began.
    pub pose_before_loss_sec: Option<f64>,
    /// The keyframe the next map's first keyframe is bridged from by an IMU
    /// edge, after a give-up that kept the inertial state.
    pub bridge_anchor: Option<BridgeAnchor>,
    /// Set by a `while_lost` relocalization until the next keyframe: the gap
    /// that keyframe joins the one before it at, across the jump, instead of
    /// an IMU edge.
    pub relocalization_jump: Option<KeyframeGap>,
    /// Timestamp (sec) of the newest anchor of the current loss; spaces
    /// anchors, which leave the last keyframe timestamp alone.
    pub last_anchor_timestamp_sec: Option<f64>,
    /// Consecutive descriptor-starved two-view attempts against the stored
    /// bootstrap reference.
    pub bootstrap_low_match_rejections: usize,
    pub bootstrap_frame: Option<Frame>,
    pub mode: SystemMode,
}

/// Which stage the system is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SystemMode {
    /// Bootstrap from two-view geometry before any map exists.
    Bootstrap,
    /// IMU initialization for scale and gravity
    ImuInit,
    /// Track against the existing map and insert keyframes when needed.
    Tracking,
}

impl SystemState {
    pub fn new() -> Self {
        Self {
            pose_world_to_cam: Pose3d::IDENTITY,
            velocity: None,
            velocity_world: Vec3F64::ZERO,
            current_keyframe_idx: None,
            last_keyframe_idx: None,
            lost_since_sec: None,
            pose_before_loss: None,
            loss_anchor_kf: None,
            pose_before_loss_sec: None,
            bridge_anchor: None,
            relocalization_jump: None,
            last_anchor_timestamp_sec: None,
            bootstrap_low_match_rejections: 0,
            bootstrap_frame: None,
            imu_initialized: false,
            imu_init_timestamp_sec: None,
            last_frame_timestamp_sec: 0.0,
            mode: SystemMode::Bootstrap,
        }
    }

    pub fn reset(&mut self) {
        self.mode = SystemMode::Bootstrap;
        self.current_keyframe_idx = None;
        self.last_keyframe_idx = None;
        self.velocity = None;
        self.lost_since_sec = None;
        self.pose_before_loss = None;
        self.loss_anchor_kf = None;
        self.pose_before_loss_sec = None;
        self.bridge_anchor = None;
        self.relocalization_jump = None;
        self.last_anchor_timestamp_sec = None;
        self.bootstrap_low_match_rejections = 0;
        self.bootstrap_frame = None;
        // The new map starts at an unknown monocular scale, so the metric
        // IMU state no longer applies until inertial init runs again.
        self.imu_initialized = false;
        self.imu_init_timestamp_sec = None;
        self.velocity_world = Vec3F64::ZERO;
    }

    /// Starts the lost clock at the first failed frame of a run, remembering
    /// `pose_before` (that frame's starting pose, the last tracked one, at
    /// `prev_timestamp_sec`) and the reference keyframe it was tracked
    /// against; returns when the run began.
    pub(crate) fn mark_lost(
        &mut self,
        timestamp_sec: f64,
        pose_before: Pose3d,
        prev_timestamp_sec: f64,
    ) -> f64 {
        if self.lost_since_sec.is_none() {
            self.pose_before_loss = Some(pose_before);
            self.pose_before_loss_sec = Some(prev_timestamp_sec);
            self.loss_anchor_kf = self.current_keyframe_idx;
        }
        *self.lost_since_sec.get_or_insert(timestamp_sec)
    }

    /// Carries the reference keyframe's correction from `before` to `after`
    /// into the tracking pose.
    pub(crate) fn correct_tracking_pose(&mut self, before: Pose3d, after: Pose3d) {
        self.pose_world_to_cam =
            apply_reference_pose_correction(self.pose_world_to_cam, before, after);
    }

    /// Carries the loss anchor keyframe's correction from `before` to `after`
    /// into the last tracked pose, its offset from the anchor scaled by
    /// `scale` (1 but for an inertial alignment).
    pub(crate) fn correct_pose_before_loss(&mut self, before: Pose3d, after: Pose3d, scale: f64) {
        self.pose_before_loss = self
            .pose_before_loss
            .map(|pose| apply_scaled_reference_pose_correction(pose, before, after, scale));
    }

    pub(crate) fn mark_tracked(&mut self) {
        self.lost_since_sec = None;
        self.pose_before_loss = None;
        self.pose_before_loss_sec = None;
        self.loss_anchor_kf = None;
        self.last_anchor_timestamp_sec = None;
    }

    /// [`Self::reset`] after giving up on a loss of a metric inertial map,
    /// keeping the inertial initialization: the next map starts at `seed`
    /// with `velocity_world`, in the same gravity-aligned metric world.
    pub(crate) fn reset_after_loss_keeping_inertial(
        &mut self,
        seed: Pose3d,
        velocity_world: Vec3F64,
        bridge_anchor: Option<BridgeAnchor>,
    ) {
        let imu_init_timestamp_sec = self.imu_init_timestamp_sec;
        self.reset();
        self.imu_initialized = true;
        self.imu_init_timestamp_sec = imu_init_timestamp_sec;
        self.velocity_world = velocity_world;
        self.pose_world_to_cam = seed;
        self.bridge_anchor = bridge_anchor;
    }

    /// Whether the map is being re-seeded after a give-up with the inertial
    /// state kept (a cold start has no inertial state yet).
    pub(crate) fn reseeding(&self) -> bool {
        self.mode == SystemMode::Bootstrap && self.imu_initialized
    }

    /// Counts a rejected two-view attempt against the bootstrap reference and
    /// reports whether more than `max_low_matches` attempts in a row failed to
    /// match it.
    pub(crate) fn bootstrap_reference_lost(
        &mut self,
        reason: &TwoViewRejectReason,
        max_low_matches: usize,
    ) -> bool {
        if matches!(reason, TwoViewRejectReason::LowMatches) {
            self.bootstrap_low_match_rejections += 1;
        } else {
            self.bootstrap_low_match_rejections = 0;
        }
        self.bootstrap_low_match_rejections > max_low_matches
    }

    /// Resumes tracking from an applied inertial initialization.
    pub(crate) fn adopt_inertial_initialization(&mut self, aligned: Option<AlignedTrackingState>) {
        if let Some(aligned) = aligned {
            self.velocity_world = aligned.velocity_world;
            self.pose_world_to_cam = aligned.pose_world_to_cam;
        }
        self.velocity = None;
        self.imu_initialized = true;
    }
}

impl Default for SystemState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::SystemState;
    use crate::inertial::AlignedTrackingState;
    use crate::initialization::two_view::TwoViewRejectReason;
    use kornia_3d::pose::Pose3d;
    use kornia_algebra::Vec3F64;

    #[test]
    fn adopting_an_initialization_resumes_from_the_aligned_keyframe() {
        let mut state = SystemState::new();
        state.velocity = Some(Pose3d::IDENTITY);
        let mut pose = Pose3d::IDENTITY;
        pose.translation = Vec3F64::new(1.0, 2.0, 3.0);

        state.adopt_inertial_initialization(Some(AlignedTrackingState {
            pose_world_to_cam: pose,
            velocity_world: Vec3F64::new(0.5, 0.0, 0.0),
        }));

        assert!(state.imu_initialized);
        assert!(
            state.velocity.is_none(),
            "the visual motion model is dropped"
        );
        assert_eq!(state.pose_world_to_cam, pose);
        assert_eq!(state.velocity_world, Vec3F64::new(0.5, 0.0, 0.0));
    }

    #[test]
    fn only_consecutive_low_match_rejections_lose_the_bootstrap_reference() {
        let mut state = SystemState::new();
        for _ in 0..3 {
            assert!(!state.bootstrap_reference_lost(&TwoViewRejectReason::LowMatches, 3));
        }
        assert!(!state.bootstrap_reference_lost(&TwoViewRejectReason::LowParallax, 3));
        for _ in 0..3 {
            assert!(!state.bootstrap_reference_lost(&TwoViewRejectReason::LowMatches, 3));
        }
        assert!(state.bootstrap_reference_lost(&TwoViewRejectReason::LowMatches, 3));
    }
}
