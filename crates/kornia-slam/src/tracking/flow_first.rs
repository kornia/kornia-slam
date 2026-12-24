//! Optical-flow-first tracking (`flow.first`): a frame's ORB extraction is
//! deferred while its flow survivors may carry its pose alone. This module
//! owns the deferred-capture types, the flow-only pose attempt and its
//! tallies; the system decides whether the frame is due as a keyframe and
//! commits or rolls back.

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

/// Grayscale images from the same capture timestamp.
#[derive(Clone, Copy)]
pub enum Capture<'a> {
    /// Image from the mono camera.
    Mono(&'a Image<u8, 1>),
    /// Rectified left and right stereo images, in that order.
    Stereo(&'a Image<u8, 1>, &'a Image<u8, 1>),
    /// Images in [`SensorRig::cameras`](kornia_sensors::SensorRig::cameras) order.
    Rig(&'a [&'a Image<u8, 1>]),
}

/// A capture numbered as frame `idx`, not yet extracted.
#[derive(Clone, Copy)]
pub(crate) struct PendingFrame<'a> {
    pub idx: usize,
    pub capture: Capture<'a>,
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
    pub candidate_pose: Pose3d,
    pub pose_before: Pose3d,
    pub lost_for_sec: f64,
    pub trusted_prediction: bool,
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
    pub n_seeded: usize,
    pub secondary: usize,
    pub analytic: bool,
    /// The frontend observes the seeds' pixels, not the stand-in frame's
    /// (`WindowedU8` with the analytic pose).
    pub seed_pixels: bool,
}

/// The pose a deferred frame's flow survivors carry, before the keyframe
/// decision.
pub(crate) enum FlowAttempt {
    /// Too few survivors with a map point, or no flow at all.
    Unavailable,
    /// The flow solve refused the pose of `n_seeded` seeds.
    Refused { n_seeded: usize },
    /// The flow solve's pose, on the tracker's stand-in frame or, when
    /// [`FlowFrame::seed_pixels`], on its seeds.
    Solved(Estimate, FlowFrame),
}

/// What a flow-only pose attempt reads besides the tracker.
pub(crate) struct FlowScene<'a> {
    pub idx: usize,
    pub image_size: ImageSize,
    pub map: &'a Mutex<Map>,
    pub camera: &'a PinholeCamera,
    /// `WindowedU8` flow; `None` on the full-pyramid kernels.
    pub rig_flow: Option<&'a RigFlow>,
    pub current_keyframe_idx: Option<usize>,
    /// Counts the inliers in rig cameras 1 and up, which only debug output
    /// reads.
    pub count_secondary: bool,
}

/// The `flow.first` settings and the tallies of the frames it deferred.
pub(crate) struct FlowFirst {
    /// Survivors with a map point a frame needs to be tracked by optical flow
    /// alone; `None` extracts ORB on every frame.
    min_tracks: Option<usize>,
    pose: FlowPose,
    counters: FlowCounters,
}

impl FlowFirst {
    pub(crate) fn new(min_tracks: Option<usize>, pose: FlowPose) -> Self {
        Self {
            min_tracks,
            pose,
            counters: FlowCounters::default(),
        }
    }

    /// Whether a frame's extraction may be deferred to tracking.
    pub(crate) fn enabled(&self) -> bool {
        self.min_tracks.is_some()
    }

    /// The tallies so far, without the tracker's flow and snap errors.
    pub(crate) fn counters(&self) -> FlowCounters {
        self.counters
    }

    /// The flow-only pose of deferred frame `scene.idx` from its
    /// `survivors`: by the analytic pose (`FlowPose::AnalyticGn`) when it
    /// solves, by RANSAC PnP on the tracker's stand-in frame otherwise.
    pub(crate) fn attempt(
        &self,
        tracker: &mut Tracker,
        scene: &FlowScene<'_>,
        survivors: Option<&[FlowSurvivor]>,
        estimation: &Estimation,
        timings: &mut TrackingTimings,
    ) -> FlowAttempt {
        let (Some(min_tracks), Some(survivors)) = (self.min_tracks, survivors) else {
            return FlowAttempt::Unavailable;
        };
        if let FlowPose::AnalyticGn { max_iter } = self.pose
            && let Some(attempt) = analytic_attempt(
                tracker,
                scene,
                survivors,
                estimation,
                timings,
                (min_tracks, max_iter),
            )
        {
            return attempt;
        }
        ransac_attempt(tracker, scene, survivors, estimation, timings, min_tracks)
    }

    /// Counts what a deferred frame's flow-only attempt gave;
    /// [`Self::count_tracked`] counts the tracked ones where they are
    /// accepted.
    pub(crate) fn count_decision(&mut self, flow_only: &FlowOnly) {
        let counter = match flow_only {
            FlowOnly::Unavailable => &mut self.counters.flow_unavailable,
            FlowOnly::Refused => &mut self.counters.flow_refused,
            FlowOnly::KeyframeDue(_) => &mut self.counters.flow_keyframe_due,
            FlowOnly::Tracked(..) => return,
        };
        *counter += 1;
    }

    /// Counts a frame tracked from flow alone once its pose is accepted.
    pub(crate) fn count_tracked(&mut self, n_seeded: usize, estimate: &Estimate) {
        self.counters.flow_frames += 1;
        self.counters.flow_seeds += n_seeded as u64;
        self.counters.flow_inliers += estimate.inliers as u64;
    }

    /// Counts a flow-only pose refused after the flow solve.
    pub(crate) fn count_refused(&mut self) {
        self.counters.flow_refused += 1;
    }

    /// Counts a frame found due by its flow-only pose whose ORB estimate was
    /// then rejected.
    pub(crate) fn count_due_orb_rejected(&mut self, rejected: bool) {
        self.counters.flow_due_orb_rejected += u64::from(rejected);
    }
}

/// [`FlowFirst::attempt`] by RANSAC PnP on the tracker's stand-in frame.
fn ransac_attempt(
    tracker: &mut Tracker,
    scene: &FlowScene<'_>,
    survivors: &[FlowSurvivor],
    estimation: &Estimation,
    timings: &mut TrackingTimings,
    min_tracks: usize,
) -> FlowAttempt {
    let map = scene
        .map
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(seeded) = tracker.flow_frame(
        scene.idx,
        survivors,
        &map,
        scene.image_size,
        min_tracks,
        scene.camera,
    ) else {
        return FlowAttempt::Unavailable;
    };
    let n_seeded = seeded.len();
    let result = tracker.estimate_flow_only(
        flow_input(
            tracker.flow_stand_in(),
            estimation,
            scene.current_keyframe_idx,
        ),
        seeded,
        &map,
        scene.camera,
        timings,
    );
    let secondary = match &result {
        Ok(estimate) if scene.count_secondary && tracker.flow_stand_in().is_rig() => {
            let threshold_px = tracker
                .map_projection_config()
                .pnp
                .final_reproj_threshold_px;
            secondary_inliers(
                tracker.flow_stand_in(),
                &estimate.matches,
                &map,
                &estimate.pose,
                threshold_px,
            )
        }
        _ => 0,
    };
    drop(map);
    match result {
        Ok(estimate) => FlowAttempt::Solved(
            estimate,
            FlowFrame {
                n_seeded,
                secondary,
                analytic: false,
                seed_pixels: false,
            },
        ),
        Err(_) => FlowAttempt::Refused { n_seeded },
    }
}

/// [`FlowFirst::attempt`] by the analytic flow pose; `None` when it falls
/// back to RANSAC PnP. On `WindowedU8` the seeds are built from the tracks'
/// stored positions, without the map lock.
fn analytic_attempt(
    tracker: &mut Tracker,
    scene: &FlowScene<'_>,
    survivors: &[FlowSurvivor],
    estimation: &Estimation,
    timings: &mut TrackingTimings,
    (min_tracks, max_iter): (usize, usize),
) -> Option<FlowAttempt> {
    let seeded = match scene.rig_flow {
        Some(rig_flow) => tracker
            .analytic_seeds(AnalyticSeedSource::Windowed(rig_flow), min_tracks)
            .is_some(),
        None => {
            let map = scene
                .map
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tracker
                .flow_frame(
                    scene.idx,
                    survivors,
                    &map,
                    scene.image_size,
                    min_tracks,
                    scene.camera,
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
        &estimation.candidate_pose,
        estimation.trusted_prediction,
        scene.camera,
        max_iter,
    );
    timings.flow_pose += started.elapsed();
    Some(match solved? {
        Ok((estimate, secondary)) => FlowAttempt::Solved(
            estimate,
            FlowFrame {
                n_seeded,
                secondary,
                analytic: true,
                seed_pixels: scene.rig_flow.is_some(),
            },
        ),
        Err(_) => FlowAttempt::Refused { n_seeded },
    })
}

/// How many of `matches` are rig cameras 1 and up within `threshold_px` of
/// their map point at `pose`.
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
