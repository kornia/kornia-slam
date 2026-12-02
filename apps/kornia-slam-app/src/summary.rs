//! The `[summary]` lines printed at the end of a run.

use std::time::Duration;

use kornia_slam::SlamSystem;
use kornia_slam::odometry::{OdometryCounters, TimingStats};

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

/// The `[summary] vio` lines of a `pipeline: Vio` run; `errors` counts the
/// pairs the estimator saw and gave no estimate for.
pub fn format_vio(c: &OdometryCounters, errors: usize) -> String {
    let timing = |t: &TimingStats| format!("mean={:.1} max={:.1}", t.mean_ms(), t.max_ms);
    format!(
        "[summary] vio frames={} poses={} keyframes={} solves={} solve_failures={} resets={} \
         errors={errors} iterations_mean={:.3} rejected_steps={} landmarks_mean={:.1} \
         rows_left_mean={:.1} rows_right_mean={:.1} stereo_links={} fb_rejects={} \
         row_gate_rejects={} movement_rejects={} landmarks_fixed={} marg_pinv={} \
         marg_indefinite={} imu_chi2_nav={:.4} imu_chi2_marg={:.4} bias_walk_chi2={:.4} \
         visual_chi2={:.4}\n\
         [summary] vio_ms {}\n\
         [summary] vio_flow_ms {}\n\
         [summary] vio_solve_ms {}",
        c.frames,
        c.poses,
        c.keyframes,
        c.solves,
        c.solve_failures,
        c.resets,
        c.iterations_mean(),
        c.rejected_steps,
        c.landmarks_mean(),
        c.rows_left_mean(),
        c.rows_right_mean(),
        c.stereo_links,
        c.fb_rejects,
        c.row_gate_rejects,
        c.movement_rejects,
        c.landmarks_fixed,
        c.marg_pinv,
        c.marg_indefinite,
        c.imu_chi2_nav(),
        c.imu_chi2_marg(),
        c.bias_walk_chi2(),
        c.visual_chi2(),
        timing(&c.total),
        timing(&c.flow),
        timing(&c.solve),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `score.py` reads `(\w+)=(-?[\d.]+)`: every vio field is plain
    /// fixed-point, an empty run prints zeros, and no nullspace field is left.
    #[test]
    fn the_vio_lines_are_fixed_point_fields() {
        let text = format_vio(&kornia_slam::odometry::OdometryCounters::default(), 0);
        assert!(text.starts_with("[summary] vio frames=0 poses=0"), "{text}");
        assert!(text.contains(" errors=0 "), "{text}");
        assert!(text.contains("imu_chi2_marg=0.0000"), "{text}");
        assert!(text.contains("[summary] vio_ms mean=0.0 max=0.0"), "{text}");
        assert!(!text.contains("nullspace"), "{text}");
        assert!(!text.contains("NaN") && !text.contains("inf"), "{text}");
    }

    /// Pins today's text, so the counter lines added later leave it alone.
    #[test]
    fn the_tracking_summary_text_is_pinned() {
        let mut c = kornia_slam::system::RunCounters::default();
        c.pose_inertial_solves = 1;
        c.pose_inertial_keyframe_anchored = 2;
        c.pose_inertial_prior_dropped = 3;
        c.pose_inertial_rejects = 4;
        c.imu_trust_lost = 5;
        c.pose_innovation_judged = 6;
        c.pose_innovation_over = 7;
        c.pose_innovation_rejects = 8;
        c.pose_innovation_unavailable = 9;
        c.pose_innovation_scale_milli_max = 10;
        c.relocalizations_while_lost = 11;
        c.relocalizations_after_give_up = 12;
        assert_eq!(
            tracking_summary(&c),
            "[summary] tracking pose_inertial_solves=1 pose_inertial_keyframe_anchored=2 \
             pose_inertial_prior_dropped=3 pose_inertial_rejects=4 imu_trust_lost=5 \
             pose_innovation_judged=6 pose_innovation_over=7 pose_innovation_rejects=8 \
             pose_innovation_unavailable=9 pose_innovation_scale_milli_max=10 \
             relocalizations_while_lost=11 relocalizations_after_give_up=12"
        );
    }

    #[test]
    fn the_stillness_summary_text_is_pinned() {
        let mut c = kornia_slam::system::StillnessCounters::default();
        c.still_frames = 1;
        c.still_runs = 2;
        c.keyframe_asks_withheld = 3;
        c.heartbeat_keyframes = 4;
        c.still_quality_keyframes = 5;
        c.lost_keyframes_withheld = 6;
        c.runs_closed_imu = 7;
        c.runs_closed_image = 8;
        c.vouched_image = 9;
        c.vouched_imu = 10;
        c.runs_carried = 11;
        assert_eq!(
            stillness_summary(&c),
            "[summary] stillness still_frames=1 still_runs=2 keyframe_asks_withheld=3 \
             heartbeat_keyframes=4 still_quality_keyframes=5 lost_keyframes_withheld=6 \
             runs_closed_imu=7 runs_closed_image=8 vouched_image=9 vouched_imu=10 runs_carried=11"
        );
    }

    #[test]
    fn the_flow_summary_text_is_pinned() {
        let c = kornia_slam::system::FlowCounters {
            flow_frames: 1,
            flow_keyframe_due: 2,
            flow_refused: 3,
            flow_unavailable: 4,
            flow_due_orb_rejected: 5,
            flow_seeds: 6,
            flow_inliers: 7,
            klt_errors: 8,
            snap_errors: 9,
        };
        assert_eq!(
            flow_summary(&c),
            "[summary] flow flow_frames=1 flow_keyframe_due=2 flow_refused=3 flow_unavailable=4 \
             flow_due_orb_rejected=5 flow_seeds=6 flow_inliers=7 klt_errors=8 snap_errors=9"
        );
    }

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
