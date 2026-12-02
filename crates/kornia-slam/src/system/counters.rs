//! Run counters of the per-frame estimators, so their decisions are visible
//! without debug logs.

/// Why the latest frame was [`TrackingStatus::Skipped`](super::TrackingStatus::Skipped).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SkipKind {
    /// No map to track against: bootstrap is waiting, failed, or restarted
    /// after a give-up. The reported pose is the last one before the loss.
    Bootstrap,
    /// Tracking failed and the pose was carried on the motion prediction:
    /// the IMU when `inertial`, otherwise the constant-velocity model.
    /// `trusted` when the IMU was confident and the coast was not a runaway.
    Coasting { inertial: bool, trusted: bool },
    /// A re-seed is waiting for its map, and the pose was carried on the kept
    /// inertial state rather than held.
    Reseeding,
}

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
    /// Relocalizations adopted while the IMU was trusted
    /// (`tracking_loss.relocalization.while_lost`).
    pub relocalizations_while_lost: u64,
    /// Relocalizations adopted on the frames of a kept re-seed
    /// (`tracking_loss.reseed.relocalize_when_lost`).
    pub relocalizations_after_give_up: u64,
    /// The still-device detector (`keyframes.stillness`).
    pub stillness: StillnessCounters,
}

/// What the still-device detector saw and did; all zero with
/// `keyframes.stillness: Off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StillnessCounters {
    /// Frames judged still.
    pub still_frames: u64,
    /// Runs (one per keyframe) with at least one still frame.
    pub still_runs: u64,
    /// Bound asks withheld on still frames (`Gate` only).
    pub keyframe_asks_withheld: u64,
    /// Bound asks on still frames let through by the heartbeat (`Gate` only).
    pub heartbeat_keyframes: u64,
    /// Quality asks on still frames, which always insert.
    pub still_quality_keyframes: u64,
    /// Lost-interval keyframes withheld on still frames (`Gate` only).
    pub lost_keyframes_withheld: u64,
    /// Runs closed by each voter.
    pub runs_closed_imu: u64,
    pub runs_closed_image: u64,
    /// Still frames by the voter that vouched for rest.
    pub vouched_image: u64,
    pub vouched_imu: u64,
    /// Runs carried across a keyframe inserted on a still frame.
    pub runs_carried: u64,
}

/// Tracking losses and what the frames of a loss did; all zero on a run
/// that never lost tracking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CoastCounters {
    /// Losses: rejected frames that started a lost interval.
    pub lost_runs: u64,
    /// Losses that ran past their grace period and ended the map.
    pub give_ups: u64,
    /// Coasted frames by their final [`SkipKind::Coasting`].
    pub coast_inertial_trusted: u64,
    pub coast_inertial_untrusted: u64,
    pub coast_visual: u64,
    /// Coasted frames the runaway check judged too fast to trust.
    pub coast_runaway_frames: u64,
    /// Keyframes and anchors inserted at the coasted pose while lost.
    pub lost_keyframes: u64,
    pub lost_anchors: u64,
    /// Keyframes due while lost but refused for a runaway coast.
    pub lost_keyframes_refused_runaway: u64,
}

impl CoastCounters {
    /// Counts a frame by its final skip reason.
    pub(crate) fn record_skip(&mut self, skip: Option<SkipKind>) {
        match skip {
            Some(SkipKind::Coasting {
                inertial: true,
                trusted: true,
            }) => self.coast_inertial_trusted += 1,
            Some(SkipKind::Coasting {
                inertial: true,
                trusted: false,
            }) => self.coast_inertial_untrusted += 1,
            Some(SkipKind::Coasting {
                inertial: false, ..
            }) => self.coast_visual += 1,
            _ => {}
        }
    }
}

/// The counters of every stage beside the per-frame estimators', each owned
/// by the stage that increments it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StageCounters {
    pub loop_closure: crate::loop_closure::LoopCounters,
    pub reseed: super::ReseedCounters,
    pub relocalization: super::RelocalizationCounters,
    pub coast: CoastCounters,
    pub ba_writeback: crate::mapping::BaWritebackCounters,
    pub growth_queue: crate::mapping::GrowthQueueCounters,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coast_counters_count_frames_by_their_final_skip_kind() {
        let mut counters = CoastCounters::default();
        let coasting = |inertial, trusted| Some(SkipKind::Coasting { inertial, trusted });
        for skip in [
            coasting(true, true),
            coasting(true, false),
            coasting(true, false),
            coasting(false, false),
            Some(SkipKind::Reseeding),
            Some(SkipKind::Bootstrap),
            None,
        ] {
            counters.record_skip(skip);
        }
        assert_eq!(
            counters,
            CoastCounters {
                coast_inertial_trusted: 1,
                coast_inertial_untrusted: 2,
                coast_visual: 1,
                ..Default::default()
            }
        );
    }
}
