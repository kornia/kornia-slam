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
    /// `pose_gate: Innovation`: tracked frames with a trusted prediction whose
    /// NIS was tested against the bound.
    pub pose_innovation_judged: u64,
    /// Of those, past the 99.9 % bound times the consistency scale.
    pub pose_innovation_over: u64,
    /// Poses refused under `Reject`; they coast.
    pub pose_innovation_rejects: u64,
    /// Frames not judged: no propagated covariance, a matrix not positive
    /// definite, or fewer than 50 frames behind the scale.
    pub pose_innovation_unavailable: u64,
    /// Largest consistency scale `c`, in thousandths.
    pub pose_innovation_scale_milli_max: u64,
}
