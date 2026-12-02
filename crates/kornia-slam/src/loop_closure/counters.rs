//! Tallies of the loop closer over a run.

use super::{LoopClosingOutcome, LoopClosureEvent};

/// What the loop closer saw and decided since it was built; all zero with
/// loop closing off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoopCounters {
    /// Keyframes whose place-recognition query returned a candidate.
    pub loop_candidate_keyframes: u64,
    /// Of those, keyframes not verified because correction waits for
    /// inertial initialization.
    pub loop_awaiting_imu: u64,
    /// Candidates refused by geometric verification.
    pub loop_verify_rejects: u64,
    /// Candidates refused by the odometry gate.
    pub loop_odometry_rejects: u64,
    /// Candidates held by the temporal-consistency gate.
    pub loop_temporal_holds: u64,
    /// Verified candidates whose episode was not ready yet.
    pub loop_episode_holds: u64,
    /// Episodes ready, each giving one loop to close.
    pub loop_episodes_ready: u64,
    /// Background solves submitted to the worker.
    pub loop_solves_submitted: u64,
    /// Background results discarded because the map changed world during the solve.
    pub loop_solves_discarded: u64,
    /// Background results queued again for lack of a reference keyframe.
    pub loop_solves_requeued: u64,
    /// Accepted loops reported applied, and not applied.
    pub loop_events_applied: u64,
    pub loop_events_unapplied: u64,
    /// Pose-graph solves or writebacks reported failed.
    pub loop_pgo_failures: u64,
    /// Outcomes whose applied solve stopped at its iteration cap.
    pub loop_pgo_capped: u64,
}

impl LoopCounters {
    /// Counts the events of an outcome the runtime is handed.
    pub(super) fn record_outcome(&mut self, outcome: &LoopClosingOutcome) {
        for event in &outcome.events {
            match event {
                LoopClosureEvent::Accepted { applied: true, .. } => self.loop_events_applied += 1,
                LoopClosureEvent::Accepted { applied: false, .. } => {
                    self.loop_events_unapplied += 1
                }
                LoopClosureEvent::PgoFailed { .. } => self.loop_pgo_failures += 1,
            }
        }
        self.loop_pgo_capped += u64::from(outcome.pgo_capped);
    }
}
