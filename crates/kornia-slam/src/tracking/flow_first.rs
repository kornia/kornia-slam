//! Optical-flow-first tracking (`flow.first`): a capture whose flow survivors
//! carry its pose is tracked without ORB. This module owns the deferred
//! capture, the flow-first settings and tallies, and the flow-only pose
//! attempt. The system decides whether the frame is due as a keyframe, and
//! commits the frame or rolls it back.

use std::sync::Mutex;
use std::time::Instant;

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_image::{Image, ImageSize};

use crate::Frame;
use crate::mapping::map::Map;
use crate::system::FlowPose;
use crate::tracking::flow_counters::FlowCounters;
use crate::tracking::flow_tracker::RigFlow;
use crate::tracking::optical_flow::FlowSurvivor;
use crate::tracking::pose_estimation::Estimate;
use crate::tracking::timings::TrackingTimings;
use crate::tracking::tracker::{AnalyticSeedSource, FrameInput, Tracker};

/// The images of one capture, kept until its features are extracted.
#[derive(Clone, Copy)]
pub(crate) enum Capture<'a> {
    Mono(&'a Image<u8, 1>),
    Stereo(&'a Image<u8, 1>, &'a Image<u8, 1>),
    Rig(&'a [&'a Image<u8, 1>]),
}

/// A capture numbered as frame `idx`, not yet extracted.
#[derive(Clone, Copy)]
pub(crate) struct PendingFrame<'a> {
    pub(crate) idx: usize,
    pub(crate) capture: Capture<'a>,
}

/// A frame's features: extracted, or deferred until tracking needs them.
pub(crate) enum FrameSource<'a> {
    Ready(Box<Frame>),
    Deferred(PendingFrame<'a>),
}

impl FrameSource<'_> {
    pub(crate) fn idx(&self) -> usize {
        match self {
            Self::Ready(frame) => frame.idx,
            Self::Deferred(pending) => pending.idx,
        }
    }
}

/// The frame tracking settled on: an ORB frame, or the source of one that
/// optical flow tracked without ORB.
pub(crate) enum TrackedFrame<'a> {
    Orb(Box<Frame>),
    Flow(FrameSource<'a>),
}

/// Per-frame estimation inputs from the motion model and loss state.
pub(crate) struct Estimation {
    pub(crate) candidate_pose: Pose3d,
    pub(crate) pose_before: Pose3d,
    pub(crate) lost_for_sec: f64,
    pub(crate) trusted_prediction: bool,
}

/// What tracking a deferred frame from its flow survivors alone gave.
pub(crate) enum FlowOnly {
    /// Too few survivors with a map point, or no flow at all.
    Unavailable,
    /// The flow-only pose was not accepted.
    Refused,
    /// The flow-only pose was accepted, but the frame is due as a keyframe,
    /// which needs ORB; the pose seeds the full estimate.
    KeyframeDue(Pose3d),
    /// Tracked without ORB, on the tracker's flow stand-in frame; the tracks
    /// advance once the pose is accepted.
    Tracked(Estimate, FlowFrame),
}

/// What a flow-tracked frame records once its pose is accepted.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlowFrame {
    pub(crate) n_seeded: usize,
    pub(crate) secondary: usize,
    pub(crate) analytic: bool,
    /// The frontend observes the seeds' pixels, not the stand-in frame's
    /// (`WindowedU8` with the analytic pose).
    pub(crate) seed_pixels: bool,
}

/// A flow-only pose, before the keyframe policy has seen it.
pub(crate) enum FlowAttempt {
    /// Too few survivors with a map point.
    Unavailable,
    /// The flow solve refused the pose.
    Refused { n_seeded: usize },
    /// The pose the survivors carry.
    Solved(Estimate, FlowFrame),
}

/// What a flow-only attempt reads from the system for one frame.
pub(crate) struct FlowAttemptInput<'a> {
    pub(crate) idx: usize,
    pub(crate) image_size: ImageSize,
    pub(crate) survivors: &'a [FlowSurvivor],
    pub(crate) estimation: &'a Estimation,
    pub(crate) current_keyframe_idx: Option<usize>,
    pub(crate) map: &'a Mutex<Map>,
    pub(crate) camera: &'a PinholeCamera,
    /// The `WindowedU8` flow, when it runs.
    pub(crate) rig_flow: Option<&'a RigFlow>,
    /// Secondary-camera inliers are counted only for debug output.
    pub(crate) debug: bool,
}

/// The `flow.first` settings and the run's tallies of deferred frames.
pub(crate) struct FlowFirst {
    /// Survivors with a map point a frame needs to be tracked by optical flow
    /// alone; `None` extracts ORB on every frame.
    min_tracks: Option<usize>,
    pose: FlowPose,
    /// `(max_level, max_iter)` of the optical-flow search from a trusted
    /// inertial prediction; `None` searches the full pyramid.
    prediction: Option<(usize, usize)>,
    counters: FlowCounters,
}

impl FlowFirst {
    pub(crate) fn new(
        min_tracks: Option<usize>,
        pose: FlowPose,
        prediction: Option<(usize, usize)>,
    ) -> Self {
        Self {
            min_tracks,
            pose,
            prediction,
            counters: FlowCounters::default(),
        }
    }

    /// Whether a capture's extraction waits for tracking: flow-first is on,
    /// the map is past its bootstrap and flow has a previous frame to track
    /// from.
    pub(crate) fn defers(&self, bootstrapping: bool, has_previous_frame: bool) -> bool {
        self.min_tracks.is_some() && !bootstrapping && has_previous_frame
    }

    /// The `(max_level, max_iter)` of `flow.prediction` when `predicted`: this
    /// frame's pose comes from a trusted inertial prediction, and the system
    /// is not lost. A trusted IMU whose window held no samples falls back to
    /// the visual model, too weak a start for the shallow search, and a lost
    /// frame is a coast whose error grows with the coast, so both keep the
    /// full pyramid.
    pub(crate) fn predicted_search(&self, predicted: bool) -> Option<(usize, usize)> {
        self.prediction.filter(|_| predicted)
    }

    /// The pose a deferred frame's survivors carry, by the analytic flow pose
    /// (`FlowPose::AnalyticGn`) or, when it falls back, RANSAC PnP on the
    /// tracker's flow stand-in frame.
    pub(crate) fn attempt(
        &self,
        tracker: &mut Tracker,
        input: &FlowAttemptInput<'_>,
        timings: &mut TrackingTimings,
    ) -> FlowAttempt {
        let Some(min_tracks) = self.min_tracks else {
            return FlowAttempt::Unavailable;
        };
        if let FlowPose::AnalyticGn { max_iter } = self.pose
            && let Some(attempt) = attempt_analytic(tracker, input, timings, min_tracks, max_iter)
        {
            return attempt;
        }
        let map = input
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(seeded) = tracker.flow_frame(
            input.idx,
            input.survivors,
            &map,
            input.image_size,
            min_tracks,
            input.camera,
        ) else {
            return FlowAttempt::Unavailable;
        };
        let n_seeded = seeded.len();
        let result = tracker.estimate_flow_only(
            flow_input(
                tracker.flow_stand_in(),
                input.estimation,
                input.current_keyframe_idx,
            ),
            seeded,
            &map,
            input.camera,
            timings,
        );
        let Ok(estimate) = result else {
            return FlowAttempt::Refused { n_seeded };
        };
        let stand_in = tracker.flow_stand_in();
        let secondary = if input.debug && stand_in.is_rig() {
            let threshold_px = tracker
                .map_projection_config()
                .pnp
                .final_reproj_threshold_px;
            secondary_inliers(
                stand_in,
                &estimate.matches,
                &map,
                &estimate.pose,
                threshold_px,
            )
        } else {
            0
        };
        FlowAttempt::Solved(
            estimate,
            FlowFrame {
                n_seeded,
                secondary,
                analytic: false,
                seed_pixels: false,
            },
        )
    }

    /// Counts what a deferred frame's flow-only attempt gave; `flow_frames`
    /// counts the tracked ones where they are accepted.
    pub(crate) fn count_decision(&mut self, flow_only: &FlowOnly) {
        let counter = match flow_only {
            FlowOnly::Unavailable => &mut self.counters.flow_unavailable,
            FlowOnly::Refused => &mut self.counters.flow_refused,
            FlowOnly::KeyframeDue(_) => &mut self.counters.flow_keyframe_due,
            FlowOnly::Tracked(..) => return,
        };
        *counter += 1;
    }

    /// Counts a frame tracked from flow alone, once its pose is accepted.
    pub(crate) fn count_tracked(&mut self, n_seeded: usize, estimate: &Estimate) {
        self.counters.flow_frames += 1;
        self.counters.flow_seeds += n_seeded as u64;
        self.counters.flow_inliers += estimate.inliers as u64;
    }

    /// Counts a flow-tracked frame whose pose was refused after the flow
    /// solve (the pose gate or the pose-inertial solve).
    pub(crate) fn count_refused(&mut self) {
        self.counters.flow_refused += 1;
    }

    /// Counts a keyframe-due flow frame whose ORB estimate was rejected.
    pub(crate) fn count_due_rejected(&mut self, rejected: bool) {
        self.counters.flow_due_orb_rejected += u64::from(rejected);
    }

    /// The tallies so far; the flow and snap errors are the tracker's.
    pub(crate) fn counters(&self) -> FlowCounters {
        self.counters
    }
}

/// [`FlowFirst::attempt`] by the analytic flow pose; `None` when it falls back
/// to RANSAC PnP. On `WindowedU8` the seeds are built from the tracks' stored
/// positions, without the map lock.
fn attempt_analytic(
    tracker: &mut Tracker,
    input: &FlowAttemptInput<'_>,
    timings: &mut TrackingTimings,
    min_tracks: usize,
    max_iter: usize,
) -> Option<FlowAttempt> {
    let seeded = match input.rig_flow {
        Some(rig_flow) => tracker
            .analytic_seeds(AnalyticSeedSource::Windowed(rig_flow), min_tracks)
            .is_some(),
        None => {
            let map = input
                .map
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tracker
                .flow_frame(
                    input.idx,
                    input.survivors,
                    &map,
                    input.image_size,
                    min_tracks,
                    input.camera,
                )
                .and_then(|seeded| {
                    tracker.analytic_seeds(
                        AnalyticSeedSource::Frame {
                            seeded: &seeded,
                            map: &map,
                        },
                        min_tracks,
                    )
                })
                .is_some()
        }
    };
    if !seeded {
        return Some(FlowAttempt::Unavailable);
    }
    let n_seeded = tracker.flow_seeds().len();
    let started = Instant::now();
    let solved = tracker.estimate_flow_analytic(
        &input.estimation.candidate_pose,
        input.estimation.trusted_prediction,
        input.camera,
        max_iter,
    );
    timings.flow_pose += started.elapsed();
    let Ok((estimate, secondary)) = solved? else {
        return Some(FlowAttempt::Refused { n_seeded });
    };
    Some(FlowAttempt::Solved(
        estimate,
        FlowFrame {
            n_seeded,
            secondary,
            analytic: true,
            seed_pixels: input.rig_flow.is_some(),
        },
    ))
}

/// Inliers of `matches` on the rig's secondary cameras, within `threshold_px`
/// at `pose`.
fn secondary_inliers(
    frame: &Frame,
    matches: &[(usize, usize)],
    map: &Map,
    pose: &Pose3d,
    threshold_px: f64,
) -> usize {
    let threshold_sq = threshold_px * threshold_px;
    matches
        .iter()
        .filter(|&&(mp_idx, kp_idx)| {
            let (Some(view), Some(mp), Some(pixel)) = (
                frame.secondary_view(kp_idx),
                map.map_points().get(mp_idx),
                frame.keypoints_undist.get(kp_idx),
            ) else {
                return false;
            };
            view.pinhole
                .reprojection_error_sq_world(
                    &view.pose(pose),
                    &mp.position,
                    pixel[0] as f64,
                    pixel[1] as f64,
                )
                .is_some_and(|error_sq| error_sq <= threshold_sq)
        })
        .count()
}

/// The estimation inputs of `frame` from this frame's `estimation`.
fn flow_input<'a>(
    frame: &'a Frame,
    estimation: &Estimation,
    current_keyframe_idx: Option<usize>,
) -> FrameInput<'a> {
    FrameInput {
        frame,
        candidate_pose: estimation.candidate_pose,
        pose_before: estimation.pose_before,
        current_keyframe_idx,
        lost_for_sec: estimation.lost_for_sec,
        trusted_prediction: estimation.trusted_prediction,
    }
}
