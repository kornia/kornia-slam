//! Run counters of the per-frame estimators, so their decisions are visible
//! without debug logs.

/// Tallies since [`SlamSystem::build`](super::SlamSystem::build).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunCounters {
    /// Frames tracked by the pose-inertial solve.
    pub pose_inertial_solves: u64,
    /// Of those, solves anchored at a keyframe rather than the previous frame.
    pub pose_inertial_keyframe_anchored: u64,
    /// Frame priors dropped because their marginal was not positive definite.
    pub pose_inertial_prior_dropped: u64,
    /// Frames rejected because the pose-inertial solve kept fewer than
    /// `min_inliers` (ORB-SLAM3 fails them too).
    pub pose_inertial_rejects: u64,
    /// Transitions of the IMU prediction from trusted to untrusted.
    pub imu_trust_lost: u64,
}
