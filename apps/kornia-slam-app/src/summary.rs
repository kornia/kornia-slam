//! The `[summary]` lines printed at the end of a run.

use std::time::Duration;

use kornia_slam::SlamSystem;

use crate::run::PacingReport;

/// The `[summary]` lines of the system's counters, each printed only when
/// it differs from a default run's, so default runs print what they did.
pub fn print_counters(system: &SlamSystem, klt_first: bool) {
    let counters = system.run_counters();
    // Only when an estimator decided something, so default runs print what
    // they printed before. The still-device detector has its own line.
    let mut tracking = counters;
    tracking.stillness = Default::default();
    if tracking != kornia_slam::system::RunCounters::default() {
        eprintln!("{}", tracking_summary(&counters));
    }
    // Only with keyframes.stillness set.
    if counters.stillness != Default::default() {
        eprintln!("{}", stillness_summary(&counters.stillness));
    }
    // Only with flow.first, so default runs print what they printed before.
    if klt_first {
        eprintln!("{}", flow_summary(&system.flow_counters()));
    }
}

/// The `[summary] tracking` line: what the per-frame estimators decided.
/// `relocalizations_while_lost` and `relocalizations_after_give_up` only count
/// with their knobs, so each is printed only when set and a default run's line
/// is unchanged.
fn tracking_summary(c: &kornia_slam::system::RunCounters) -> String {
    let mut line = format!(
        "[summary] tracking pose_inertial_solves={} pose_inertial_keyframe_anchored={} \
         pose_inertial_prior_dropped={} pose_inertial_rejects={} imu_trust_lost={} \
         pose_innovation_judged={} pose_innovation_over={} pose_innovation_rejects={} \
         pose_innovation_unavailable={} pose_innovation_scale_milli_max={}",
        c.pose_inertial_solves,
        c.pose_inertial_keyframe_anchored,
        c.pose_inertial_prior_dropped,
        c.pose_inertial_rejects,
        c.imu_trust_lost,
        c.pose_innovation_judged,
        c.pose_innovation_over,
        c.pose_innovation_rejects,
        c.pose_innovation_unavailable,
        c.pose_innovation_scale_milli_max,
    );
    if c.relocalizations_while_lost > 0 {
        line += &format!(
            " relocalizations_while_lost={}",
            c.relocalizations_while_lost
        );
    }
    if c.relocalizations_after_give_up > 0 {
        line += &format!(
            " relocalizations_after_give_up={}",
            c.relocalizations_after_give_up
        );
    }
    line
}

/// The `[summary] stillness` line of a run with `keyframes.stillness` set.
fn stillness_summary(c: &kornia_slam::system::StillnessCounters) -> String {
    format!(
        "[summary] stillness still_frames={} still_runs={} keyframe_asks_withheld={} \
         heartbeat_keyframes={} still_quality_keyframes={} lost_keyframes_withheld={} \
         runs_closed_imu={} runs_closed_image={} vouched_image={} vouched_imu={} runs_carried={}",
        c.still_frames,
        c.still_runs,
        c.keyframe_asks_withheld,
        c.heartbeat_keyframes,
        c.still_quality_keyframes,
        c.lost_keyframes_withheld,
        c.runs_closed_imu,
        c.runs_closed_image,
        c.vouched_image,
        c.vouched_imu,
        c.runs_carried,
    )
}

/// The `[summary] flow` line of a `flow.first` run.
fn flow_summary(c: &kornia_slam::system::FlowCounters) -> String {
    format!(
        "[summary] flow flow_frames={} flow_keyframe_due={} flow_refused={} flow_unavailable={} \
         flow_due_orb_rejected={} flow_seeds={} flow_inliers={} klt_errors={} snap_errors={}",
        c.flow_frames,
        c.flow_keyframe_due,
        c.flow_refused,
        c.flow_unavailable,
        c.flow_due_orb_rejected,
        c.flow_seeds,
        c.flow_inliers,
        c.klt_errors,
        c.snap_errors,
    )
}

/// The `[summary] pacing` line of a `--pace-timestamps` run.
pub fn pacing(p: &PacingReport) -> String {
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    format!(
        "[summary] pacing frames_dropped_late={} source_ms_total={:.1} source_ms_max={:.1}",
        p.frames_dropped_late,
        ms(p.source),
        ms(p.source_max)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relocalizations_while_lost_print_only_when_counted() {
        let mut counters = kornia_slam::system::RunCounters::default();
        counters.pose_innovation_judged = 4;
        let line = tracking_summary(&counters);
        assert!(
            line.ends_with("pose_innovation_scale_milli_max=0"),
            "{line}"
        );
        counters.relocalizations_while_lost = 3;
        assert_eq!(
            tracking_summary(&counters),
            format!("{line} relocalizations_while_lost=3")
        );
        counters.relocalizations_after_give_up = 2;
        assert_eq!(
            tracking_summary(&counters),
            format!("{line} relocalizations_while_lost=3 relocalizations_after_give_up=2")
        );
    }
}
