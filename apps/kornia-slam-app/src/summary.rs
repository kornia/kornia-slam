//! The `[summary]` lines printed at the end of a run.

use std::time::Duration;

use kornia_slam::SlamSystem;
use kornia_slam::loop_closure::LoopCounters;
use kornia_slam::mapping::{BaWritebackCounters, GrowthQueueCounters, KeyframeGrowth};
use kornia_slam::odometry::{OdometryCounters, TimingStats};
use kornia_slam::system::{
    CoastCounters, FlowCounters, LocalBaConfig, LostRelocalization, OrbSlamPipeline,
    RelocalizationCounters, ReseedCounters, RunCounters, SnapbackFix, StageCounters,
    TrackingLossConfig,
};

use crate::run::PacingReport;

/// The counter lines a run file turns on. All off for
/// `OrbSlamPipeline::default()`, so default runs print what they did before.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SummaryGroups {
    pub flow: bool,
    pub coast: bool,
    pub reseed: bool,
    pub relocalization: bool,
    pub loop_closure: bool,
    pub ba_writeback: bool,
    pub growth_queue: bool,
}

impl SummaryGroups {
    pub fn of(orb: &OrbSlamPipeline) -> Self {
        let loss = &orb.tracking_loss;
        Self {
            flow: orb.flow.first.min_tracks().is_some(),
            coast: *loss != TrackingLossConfig::default(),
            reseed: loss.reseed.keep_inertial,
            relocalization: loss.relocalization != LostRelocalization::default()
                || loss.reseed.relocalize_when_lost,
            loop_closure: orb.loop_closing.is_enabled(),
            ba_writeback: orb.mapping.local_ba != LocalBaConfig::default()
                || orb.tracking.snapback_fix != SnapbackFix::Off,
            growth_queue: orb.mapping.keyframe_growth == KeyframeGrowth::Mapping,
        }
    }
}

/// The `[summary]` lines of the system's counters.
pub fn print_counters(system: &SlamSystem, groups: SummaryGroups) {
    let lines = counter_lines(
        &system.run_counters(),
        &system.flow_counters(),
        &system.stage_counters(),
        groups,
    );
    for line in lines {
        eprintln!("{line}");
    }
}

/// The counter lines, in print order: the tracking and stillness lines
/// only when they differ from a default run's, the others only when
/// `groups` turns them on.
pub fn counter_lines(
    run: &RunCounters,
    flow: &FlowCounters,
    stage: &StageCounters,
    groups: SummaryGroups,
) -> Vec<String> {
    let mut lines = Vec::new();
    // Only when an estimator decided something. The still-device detector
    // has its own line.
    let mut tracking = *run;
    tracking.stillness = Default::default();
    if tracking != RunCounters::default() {
        lines.push(tracking_summary(run));
    }
    if run.stillness != Default::default() {
        lines.push(stillness_summary(&run.stillness));
    }
    let gated = [
        (groups.flow, flow_summary(flow)),
        (groups.coast, coast_summary(&stage.coast)),
        (groups.reseed, reseed_summary(&stage.reseed)),
        (
            groups.relocalization,
            relocalization_summary(&stage.relocalization),
        ),
        (groups.loop_closure, loop_summary(&stage.loop_closure)),
        (
            groups.ba_writeback,
            ba_writeback_summary(&stage.ba_writeback),
        ),
        (
            groups.growth_queue,
            growth_queue_summary(&stage.growth_queue),
        ),
    ];
    lines.extend(
        gated
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, line)| line),
    );
    lines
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

/// The `[summary] coast` line: the losses and what their frames did.
fn coast_summary(c: &CoastCounters) -> String {
    format!(
        "[summary] coast lost_runs={} give_ups={} coast_inertial_trusted={} \
         coast_inertial_untrusted={} coast_visual={} coast_runaway_frames={} lost_keyframes={} \
         lost_anchors={} lost_keyframes_refused_runaway={}",
        c.lost_runs,
        c.give_ups,
        c.coast_inertial_trusted,
        c.coast_inertial_untrusted,
        c.coast_visual,
        c.coast_runaway_frames,
        c.lost_keyframes,
        c.lost_anchors,
        c.lost_keyframes_refused_runaway,
    )
}

/// The `[summary] reseed` line of a run with `reseed.keep_inertial` set.
fn reseed_summary(c: &ReseedCounters) -> String {
    format!(
        "[summary] reseed reseeds_kept={} reseeds_cold={} reseeds_refused_before_viba2={} \
         reseeds_held={} reseed_tilt_relevels={} reseeds_bias_reset={} reseed_stall_frames={} \
         reseed_bridges={} reseed_bridges_rejected={} own_windows_opened={} own_windows_filled={}",
        c.reseeds_kept,
        c.reseeds_cold,
        c.reseeds_refused_before_viba2,
        c.reseeds_held,
        c.reseed_tilt_relevels,
        c.reseeds_bias_reset,
        c.reseed_stall_frames,
        c.reseed_bridges,
        c.reseed_bridges_rejected,
        c.own_windows_opened,
        c.own_windows_filled,
    )
}

/// The `[summary] relocalization` line.
fn relocalization_summary(c: &RelocalizationCounters) -> String {
    format!(
        "[summary] relocalization relocalization_attempts={} relocalization_candidates={} \
         relocalization_refused_jump={} relocalizations_adopted={}",
        c.relocalization_attempts,
        c.relocalization_candidates,
        c.relocalization_refused_jump,
        c.relocalizations_adopted,
    )
}

/// The `[summary] loop` line of a run with loop closing on.
fn loop_summary(c: &LoopCounters) -> String {
    format!(
        "[summary] loop loop_candidate_keyframes={} loop_awaiting_imu={} loop_verify_rejects={} \
         loop_odometry_rejects={} loop_temporal_holds={} loop_episode_holds={} \
         loop_episodes_ready={} loop_solves_submitted={} loop_solves_discarded={} \
         loop_solves_requeued={} loop_events_applied={} loop_events_unapplied={} \
         loop_pgo_failures={} loop_pgo_capped={}",
        c.loop_candidate_keyframes,
        c.loop_awaiting_imu,
        c.loop_verify_rejects,
        c.loop_odometry_rejects,
        c.loop_temporal_holds,
        c.loop_episode_holds,
        c.loop_episodes_ready,
        c.loop_solves_submitted,
        c.loop_solves_discarded,
        c.loop_solves_requeued,
        c.loop_events_applied,
        c.loop_events_unapplied,
        c.loop_pgo_failures,
        c.loop_pgo_capped,
    )
}

/// The `[summary] ba_writeback` line: the local-BA merges and their erase.
fn ba_writeback_summary(c: &BaWritebackCounters) -> String {
    format!(
        "[summary] ba_writeback ba_merges={} ba_merges_refused={} ba_keyframes_corrected={} \
         ba_keyframes_propagated={} ba_map_points_updated={} erase_tested={} erase_unlinked={} \
         erase_tested_newest={} erase_unlinked_newest={} erase_landmarks_retired={} \
         erase_stale_links={}",
        c.ba_merges,
        c.ba_merges_refused,
        c.ba_keyframes_corrected,
        c.ba_keyframes_propagated,
        c.ba_map_points_updated,
        c.erase_tested,
        c.erase_unlinked,
        c.erase_tested_newest,
        c.erase_unlinked_newest,
        c.erase_landmarks_retired,
        c.erase_stale_links,
    )
}

/// The `[summary] growth_queue` line of `keyframe_growth: Mapping`.
fn growth_queue_summary(c: &GrowthQueueCounters) -> String {
    format!(
        "[summary] growth_queue growth_queued={} growth_queue_full={} growth_queue_max={} \
         growth_lag_frames_max={}",
        c.growth_queued, c.growth_queue_full, c.growth_queue_max, c.growth_lag_frames_max,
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
    let starts = c.last_start.map_or_else(String::new, |_| {
        format!(
            " inertial_starts={} inertial_fallbacks={}",
            c.inertial_starts, c.inertial_fallbacks
        )
    });
    format!(
        "[summary] vio frames={} poses={} keyframes={} solves={} solve_failures={} resets={} \
         imu_gaps={}{starts} errors={errors} \
         iterations_mean={:.3} rejected_steps={} landmarks_mean={:.1} \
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
        c.imu_gaps,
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
        assert!(text.contains(" imu_gaps=0 errors=0 "), "{text}");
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

    fn coast() -> CoastCounters {
        let mut c = CoastCounters::default();
        c.lost_runs = 1;
        c.give_ups = 2;
        c.coast_inertial_trusted = 3;
        c.coast_inertial_untrusted = 4;
        c.coast_visual = 5;
        c.coast_runaway_frames = 6;
        c.lost_keyframes = 7;
        c.lost_anchors = 8;
        c.lost_keyframes_refused_runaway = 9;
        c
    }

    fn reseed() -> ReseedCounters {
        let mut c = ReseedCounters::default();
        c.reseeds_kept = 1;
        c.reseeds_cold = 2;
        c.reseeds_refused_before_viba2 = 3;
        c.reseeds_held = 4;
        c.reseed_tilt_relevels = 5;
        c.reseeds_bias_reset = 6;
        c.reseed_stall_frames = 7;
        c.reseed_bridges = 8;
        c.reseed_bridges_rejected = 9;
        c.own_windows_opened = 10;
        c.own_windows_filled = 11;
        c
    }

    fn relocalization() -> RelocalizationCounters {
        let mut c = RelocalizationCounters::default();
        c.relocalization_attempts = 1;
        c.relocalization_candidates = 2;
        c.relocalization_refused_jump = 3;
        c.relocalizations_adopted = 4;
        c
    }

    fn loop_closure() -> LoopCounters {
        let mut c = LoopCounters::default();
        c.loop_candidate_keyframes = 1;
        c.loop_awaiting_imu = 2;
        c.loop_verify_rejects = 3;
        c.loop_odometry_rejects = 4;
        c.loop_temporal_holds = 5;
        c.loop_episode_holds = 6;
        c.loop_episodes_ready = 7;
        c.loop_solves_submitted = 8;
        c.loop_solves_discarded = 9;
        c.loop_solves_requeued = 10;
        c.loop_events_applied = 11;
        c.loop_events_unapplied = 12;
        c.loop_pgo_failures = 13;
        c.loop_pgo_capped = 14;
        c
    }

    fn ba_writeback() -> BaWritebackCounters {
        let mut c = BaWritebackCounters::default();
        c.ba_merges = 1;
        c.ba_merges_refused = 2;
        c.ba_keyframes_corrected = 3;
        c.ba_keyframes_propagated = 4;
        c.ba_map_points_updated = 5;
        c.erase_tested = 6;
        c.erase_unlinked = 7;
        c.erase_tested_newest = 8;
        c.erase_unlinked_newest = 9;
        c.erase_landmarks_retired = 10;
        c.erase_stale_links = 11;
        c
    }

    fn growth_queue() -> GrowthQueueCounters {
        let mut c = GrowthQueueCounters::default();
        c.growth_queued = 1;
        c.growth_queue_full = 2;
        c.growth_queue_max = 3;
        c.growth_lag_frames_max = 4;
        c
    }

    /// Every stage counter non-zero.
    fn stage() -> StageCounters {
        let mut s = StageCounters::default();
        s.coast = coast();
        s.reseed = reseed();
        s.relocalization = relocalization();
        s.loop_closure = loop_closure();
        s.ba_writeback = ba_writeback();
        s.growth_queue = growth_queue();
        s
    }

    fn all_groups() -> SummaryGroups {
        SummaryGroups {
            flow: true,
            coast: true,
            reseed: true,
            relocalization: true,
            loop_closure: true,
            ba_writeback: true,
            growth_queue: true,
        }
    }

    #[test]
    fn the_coast_summary_text_is_fixed() {
        assert_eq!(
            coast_summary(&coast()),
            "[summary] coast lost_runs=1 give_ups=2 coast_inertial_trusted=3 \
             coast_inertial_untrusted=4 coast_visual=5 coast_runaway_frames=6 lost_keyframes=7 \
             lost_anchors=8 lost_keyframes_refused_runaway=9"
        );
    }

    #[test]
    fn the_reseed_summary_text_is_fixed() {
        assert_eq!(
            reseed_summary(&reseed()),
            "[summary] reseed reseeds_kept=1 reseeds_cold=2 reseeds_refused_before_viba2=3 \
             reseeds_held=4 reseed_tilt_relevels=5 reseeds_bias_reset=6 reseed_stall_frames=7 \
             reseed_bridges=8 reseed_bridges_rejected=9 own_windows_opened=10 own_windows_filled=11"
        );
    }

    #[test]
    fn the_relocalization_summary_text_is_fixed() {
        assert_eq!(
            relocalization_summary(&relocalization()),
            "[summary] relocalization relocalization_attempts=1 relocalization_candidates=2 \
             relocalization_refused_jump=3 relocalizations_adopted=4"
        );
    }

    #[test]
    fn the_loop_summary_text_is_fixed() {
        assert_eq!(
            loop_summary(&loop_closure()),
            "[summary] loop loop_candidate_keyframes=1 loop_awaiting_imu=2 loop_verify_rejects=3 \
             loop_odometry_rejects=4 loop_temporal_holds=5 loop_episode_holds=6 \
             loop_episodes_ready=7 loop_solves_submitted=8 loop_solves_discarded=9 \
             loop_solves_requeued=10 loop_events_applied=11 loop_events_unapplied=12 \
             loop_pgo_failures=13 loop_pgo_capped=14"
        );
    }

    #[test]
    fn the_ba_writeback_summary_text_is_fixed() {
        assert_eq!(
            ba_writeback_summary(&ba_writeback()),
            "[summary] ba_writeback ba_merges=1 ba_merges_refused=2 ba_keyframes_corrected=3 \
             ba_keyframes_propagated=4 ba_map_points_updated=5 erase_tested=6 erase_unlinked=7 \
             erase_tested_newest=8 erase_unlinked_newest=9 erase_landmarks_retired=10 \
             erase_stale_links=11"
        );
    }

    #[test]
    fn the_growth_queue_summary_text_is_fixed() {
        assert_eq!(
            growth_queue_summary(&growth_queue()),
            "[summary] growth_queue growth_queued=1 growth_queue_full=2 growth_queue_max=3 \
             growth_lag_frames_max=4"
        );
    }

    #[test]
    fn the_default_pipeline_turns_no_summary_group_on() {
        assert_eq!(
            SummaryGroups::of(&OrbSlamPipeline::default()),
            SummaryGroups::default()
        );
    }

    /// With default groups the stage counters print nothing, however high:
    /// the lines are the ones `print_counters` printed before.
    #[test]
    fn default_summary_groups_print_only_the_lines_printed_before() {
        let flow = FlowCounters {
            flow_frames: 3,
            ..FlowCounters::default()
        };
        let groups = SummaryGroups::default();
        let mut run = RunCounters::default();
        assert!(counter_lines(&run, &flow, &stage(), groups).is_empty());
        run.pose_inertial_solves = 2;
        assert_eq!(
            counter_lines(&run, &flow, &stage(), groups),
            [tracking_summary(&run)]
        );
    }

    /// Each knob prints its own line, in a fixed order after the old ones.
    #[test]
    fn each_summary_group_prints_its_line_in_order() {
        let lines = counter_lines(
            &RunCounters::default(),
            &FlowCounters::default(),
            &stage(),
            all_groups(),
        );
        let names: Vec<&str> = lines
            .iter()
            .map(|line| line.split(' ').nth(1).unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "flow",
                "coast",
                "reseed",
                "relocalization",
                "loop",
                "ba_writeback",
                "growth_queue"
            ]
        );
    }

    /// Only the loop presets turn a group on: loop closing. The stereo loop
    /// preset also tunes the local BA, so its writeback line prints too.
    #[test]
    fn shipped_run_files_turn_on_only_the_loop_summary() {
        let mut checked = 0;
        for entry in std::fs::read_dir(crate::config::tests::configs_dir()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|ext| ext != "ron") {
                continue;
            }
            let run = crate::config::RunConfig::from_ron_file(&path).unwrap();
            let Some(orb) = run.system.pipeline.orb() else {
                continue;
            };
            let name = path.file_name().unwrap().to_string_lossy();
            let expected = SummaryGroups {
                loop_closure: name.ends_with("-loop.ron"),
                ba_writeback: name == "euroc-stereo-imu-loop.ron",
                ..SummaryGroups::default()
            };
            assert_eq!(SummaryGroups::of(orb), expected, "{name}");
            checked += 1;
        }
        assert!(checked >= 2);
    }

    /// `score.py` flattens every `[summary]` field into one dict and then
    /// sets four keys of its own: no two lines may share a name.
    #[test]
    fn summary_field_names_are_unique_and_leave_score_py_keys_alone() {
        let mut run = RunCounters::default();
        run.pose_inertial_solves = 1;
        run.relocalizations_while_lost = 1;
        run.relocalizations_after_give_up = 1;
        run.stillness.still_frames = 1;
        let mut lines = counter_lines(&run, &FlowCounters::default(), &stage(), all_groups());
        lines.push(pacing(&PacingReport::default()));
        assert_eq!(lines.len(), 10);
        let mut names: Vec<&str> = lines
            .iter()
            .flat_map(|line| line.split(' ').filter_map(|field| field.split_once('=')))
            .map(|(name, _)| name)
            .collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "a field name repeats");
        for reserved in [
            "loops_accepted",
            "loops_applied",
            "pgo_failed",
            "frame_ms_sum",
        ] {
            assert!(!names.contains(&reserved), "{reserved}");
        }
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
