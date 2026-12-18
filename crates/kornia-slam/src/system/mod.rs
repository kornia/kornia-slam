//! SLAM runtime: its configuration, construction and processing flow.
//!
//! The processing flow is kept in this file so it can be read from top to
//! bottom in the same order frames move through the system. With the `serde`
//! feature, configurations load from versioned RON files.

// Declared before the submodules so they can use it. Unlike `SlamSystem::dbg`,
// the message is formatted only when debug output is on.
macro_rules! debug_line {
    ($system:expr, $($arg:tt)*) => {
        if $system.debug {
            let message = format!($($arg)*);
            $system.debug_messages.push(message);
        }
    };
}

mod build;
mod config;
mod counters;
mod estimator;
#[cfg(feature = "serde")]
mod file;
mod flow_counters;
mod innovation;
pub(crate) mod input;
mod recovery;
mod session_log;
mod state;
mod stillness;
mod validation;
mod wheel;

pub use build::BuildError;
pub use config::{
    CameraSelection, FixedPointFlow, FlowCameras, FlowConfig, FlowKernel, FlowOnlyFrames, FlowPose,
    ForwardBackward, FrameVelocity, FrontendConfig, GyroGuess, KLT_WINDOW, KltFirst, KltPrediction,
    KltRetry, LocalBaConfig, LoopClosingExecution, LoopClosingMode, LostRelocalization,
    MAX_ACTIVE_KEYFRAMES, MAX_FLOW_THREADS, MAX_KLT_WINDOW, MappingConfig, OrbFrontendConfig,
    OrbSlamPipeline, OrbTuning, PipelineDefinition, PoseInertial, PoseInertialMinInliers,
    SYSTEM_CONFIG_VERSION, SensorSelection, SnapbackFix, StereoCloseDepth, SystemConfig,
    TrackRefill, TrackingConfig, TrackingLossConfig, WindowedFlow,
};
pub use counters::{CoastCounters, RunCounters, SkipKind, StageCounters, StillnessCounters};
#[cfg(feature = "serde")]
pub use file::LoadError;
pub use flow_counters::FlowCounters;
pub use input::ProcessError;
pub use recovery::{
    BridgeBias, RecoveryConfig, RelocalizationCounters, ReseedCounters, SeedPlacement,
};
pub use state::{TrackingResult, TrackingStatus};
pub use validation::ConfigError;

use crate::frontend::{FrontendObservation, OrbFrontend};
use crate::inertial::divergence::{self, RunawayDetector, TiltMonitor};
use recovery::{BridgeAnchor, OwnWindow, Segments};
use state::{SystemMode, SystemState};

use crate::tracking::{
    KeyframeEvidence, KeyframePolicy, KeyframesWhileLost, TrackingLossRecoveryPolicy,
    median_parallax_px,
};

use crate::tracking::flow_tracker::{
    FlowStepInput, RefillCameras, RigFlow, RigFlowCamera, RigFlowSettings,
};
use crate::tracking::local_map::{LocalMapRules, select_local_map_points};
use crate::tracking::motion::{
    InertialPrediction, body_to_world, predict_pose, propagate_keyframe_velocity,
};
use crate::tracking::optical_flow::{FlowSurvivor, LkKernel};
use crate::tracking::parallax::{NoiseDisplacement, median_parallax_px_with};
use crate::tracking::pose_estimation::Estimate;
use crate::tracking::pose_estimation::map_projection::MapProjectionRejectReason;
use crate::tracking::pose_gate::{GateReference, PoseGate};
use crate::tracking::timings::TrackingTimings;
use crate::tracking::tracker::{AnalyticSeedSource, FlowGuess, FrameInput, Tracker};

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::Frame;
use crate::inertial::trust::{ImuTrust, ImuTrustMode};
use crate::inertial::{
    AppliedInitialization, ImuInitResult, InertialState, viba0_accel_bias_prior,
};
use crate::initialization::bootstrap::{
    self, BootstrapDecision, MIN_KEYPOINTS_FOR_BOOTSTRAP, MIN_VALID_POINTS, TooFewStereoPoints,
    evaluate_bootstrap,
};
use crate::initialization::two_view::TwoViewInitConfig;
use crate::loop_closure::{
    KeyframeGap, LoopCloser, LoopClosingContext, LoopClosingOutcome, LoopClosureEvent, LoopTiming,
};
use crate::mapping::ba::LocalBaParams;
use crate::mapping::keyframe_mapping::{
    self, KeyframeGrowthPlan, KeyframeGrowthResult, KeyframeInsertion, TrackedMatches,
};
use crate::mapping::local_mapping::{GrowthJob, GrowthQueueCounters, GrowthSubmission};
use crate::mapping::map::{
    InertialAlignmentError, Keyframe, LocalBaMergeResult, Map, MapInsertion, MapMutationError,
    MapPoint,
};
use crate::mapping::session::{
    ImuSample, SESSION_DUMP_VERSION, SessionDump, nearest_ns, session_rig, snapshot_map,
};
use crate::mapping::{GrowthNeighbours, KeyframeGrowth, KeyframeJob, LocalMapping};
use crate::trajectory::{KeyframeAnchoredTrajectory, KeyframePoses, TrajectoryAnchor};
use build::{FlowSettings, SystemSettings};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Mat9F64, SO3F64, Vec3F64};
use kornia_image::Image;
use kornia_sensors::SensorRig;
use kornia_sensors::imu::ImuMeasurement;
use kornia_sensors::wheel::WheelMeasurement;

/// Grayscale images from the same capture timestamp.
#[derive(Clone, Copy)]
pub enum Capture<'a> {
    /// Image from the mono camera.
    Mono(&'a Image<u8, 1>),
    /// Rectified left and right stereo images, in that order.
    Stereo(&'a Image<u8, 1>, &'a Image<u8, 1>),
    /// Images in [SensorRig::cameras] order.
    Rig(&'a [&'a Image<u8, 1>]),
}

/// A capture numbered as frame `idx`, not yet extracted.
#[derive(Clone, Copy)]
struct PendingFrame<'a> {
    idx: usize,
    capture: Capture<'a>,
}

/// A frame's features: extracted, or deferred until tracking needs them.
enum FrameSource<'a> {
    Ready(Box<Frame>),
    Deferred(PendingFrame<'a>),
}

impl FrameSource<'_> {
    fn idx(&self) -> usize {
        match self {
            Self::Ready(frame) => frame.idx,
            Self::Deferred(pending) => pending.idx,
        }
    }
}

/// The frame tracking settled on: an ORB frame, or the source of one that
/// optical flow tracked without ORB.
enum TrackedFrame<'a> {
    Orb(Box<Frame>),
    Flow(FrameSource<'a>),
}

/// Per-frame estimation inputs from the motion model and loss state.
struct Estimation {
    candidate_pose: Pose3d,
    pose_before: Pose3d,
    lost_for_sec: f64,
    trusted_prediction: bool,
}

/// What tracking a deferred frame from its flow survivors alone gave.
enum FlowOnly {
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
struct FlowFrame {
    n_seeded: usize,
    secondary: usize,
    analytic: bool,
    /// The frontend observes the seeds' pixels, not the stand-in frame's
    /// (`WindowedU8` with the analytic pose).
    seed_pixels: bool,
}

/// The tracks a frame's estimate has not settled yet.
enum Unsettled {
    /// An ORB estimate, with the flow survivors the tracker handed back.
    Orb(Option<Vec<FlowSurvivor>>),
    /// A flow-tracked frame.
    Flow(FlowFrame),
}

/// What a new keyframe is to the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyframeRole {
    /// A full BA state with an IMU edge: tracked, or inserted while lost
    /// under [`KeyframesWhileLost::Enabled`].
    Tracked,
    /// Inserted while lost and held fixed ([`KeyframesWhileLost::Anchor`]).
    Anchor,
}

/// Top-level ORB-SLAM system: orchestrates tracking, mapping, and state transitions.
pub struct SlamSystem {
    rig: SensorRig,
    /// The primary camera's measurement pinhole, cached once.
    camera: PinholeCamera,
    /// Baseline of the selected rectified pair; `None` unless stereo is selected.
    stereo_baseline_m: Option<f64>,
    /// Every rig camera is tracked; only under `CameraSelection::Rig`.
    multi_camera: bool,
    tracker: Tracker,
    two_view_init_config: TwoViewInitConfig,
    keyframe_policy: KeyframePolicy,
    tracking_loss_grace: TrackingLossRecoveryPolicy,
    keyframes_while_lost: KeyframesWhileLost,
    recovery: RecoveryConfig,
    relocalization: LostRelocalization,
    /// Fed only while `recovery.keep_inertial`: a kept give-up reads it.
    runaway: RunawayDetector,
    tilt: TiltMonitor,
    /// World epoch `runaway` and `tilt` were recorded in.
    recovery_world_epoch: u64,
    /// The current re-seed holds its translation at the last tracked
    /// position; the attitude still follows the gyro.
    reseed_held: bool,
    /// Why the frame in progress was skipped; read into its [`TrackingResult`].
    last_skip: Option<SkipKind>,
    /// Start of the current re-seed's IMU-only stretch: the bridge anchor, or
    /// the give-up when there is none.
    reseed_coast_from_sec: f64,
    /// Angle, radians, the current re-seed was levelled by; 0 when it was not.
    reseed_level_rad: f64,
    /// When the pose a held re-seed sits at was last tracked.
    reseed_tracked_sec: f64,
    /// The map's segments, kept only with `recovery.relocalize_when_lost`.
    segments: Segments,
    /// The re-seeded segment's own window while it is open
    /// (`reseed.own_window_keyframes`).
    own_window: Option<OwnWindow>,
    /// `None` unless a session is recorded.
    session: Option<session_log::SessionLog>,
    tracking_config: TrackingConfig,
    pose_gate: PoseGate,
    estimator: estimator::EstimatorState,
    // mThDepth (metres): back-project close stereo points at each keyframe when set
    stereo_close_depth: Option<f64>,
    debug: bool,
    debug_messages: Vec<String>,
    map: Arc<Mutex<Map>>,
    // Serializes compound map publication and short local-BA snapshot/merge phases.
    map_publication_gate: Option<Arc<Mutex<()>>>,
    // IMU estimates, sample buffer and the inertial-initialization schedule
    inertial: InertialState,
    local_mapping: LocalMapping,
    local_ba: LocalBaParams,
    growth_neighbours: GrowthNeighbours,
    keyframe_growth: KeyframeGrowth,
    growth_min_baseline_ratio: f64,
    // The newest keyframe whose queued growth has come back (`KeyframeGrowth::Mapping`).
    growth_done_through: Option<usize>,
    growth_queue: GrowthQueueCounters,
    // Place recognition for every keyframe, and loop closing when configured.
    loop_closer: Option<LoopCloser>,
    loop_closure_events: Vec<LoopClosureEvent>,
    state: SystemState,
    frontend: OrbFrontend,
    // The last processed image, for optical-flow tracks into the next frame.
    previous_image: Option<Image<u8, 1>>,
    tracking_duration: Duration,
    tracking_timings: TrackingTimings,
    /// Extraction time of a deferred frame, kept out of `tracking_duration`.
    deferred_extraction: Duration,
    /// Survivors with a map point a frame needs to be tracked by optical flow
    /// alone (`flow.first`); `None` extracts ORB on every frame.
    klt_min_tracks: Option<usize>,
    flow_counters: FlowCounters,
    counters: RunCounters,
    coast_counters: CoastCounters,
    reseed_counters: ReseedCounters,
    relocalization_counters: RelocalizationCounters,
    /// The still run since the last keyframe (`keyframes.stillness`).
    stillness: stillness::StillnessState,
    /// `(max_level, max_iter)` of the optical-flow search from a trusted
    /// inertial prediction; `None` searches the full pyramid.
    klt_prediction: Option<(usize, usize)>,
    flow: FlowSettings,
    /// `WindowedU8` flow: level-0 frames, shards and workers; `None` on the
    /// full-pyramid kernels.
    rig_flow: Option<RigFlow>,
    /// The last images of rig cameras 1 and up, when the full-pyramid
    /// kernels track every camera.
    previous_secondary: Vec<Image<u8, 1>>,
    /// The primary camera's `R_cur_prev` from this frame's preintegrated
    /// gyro (`GyroGuess::RotatedRay`).
    gyro_rotation: Option<Mat3F64>,
    /// The keyframe whose landmarks were last adopted (`adopt_landmarks`).
    adopted_keyframe: Option<usize>,
    // Number given to the next frame; it becomes the keyframe's id in the map.
    next_frame_idx: usize,
    /// `None` unless the rig has wheels.
    wheel: Option<wheel::WheelOdometry>,
}

impl SlamSystem {
    /// Builds the system `config` describes from the source's calibrated rig,
    /// restricted to the selected sensors. Resources such as the vocabulary
    /// are loaded before any mapping worker starts.
    pub fn build(config: SystemConfig, rig: SensorRig) -> Result<Self, BuildError> {
        let Some(orb) = config.orb_config() else {
            return Err(ConfigError::PipelineNotOrbSlam.into());
        };
        config.validate()?;
        let rig = config.sensors.select_rig(rig)?;
        orb.validate_flow_threads(&rig)?;
        orb.validate_raw_fisheye(&rig)?;
        let settings = orb.settings(&rig);
        let frontend = OrbFrontend::new(
            orb.orb_detector(),
            &rig,
            settings.stereo_baseline_m,
            settings.multi_camera,
        );
        let loop_closer = orb.loop_closer(&rig)?;
        let rig_flow = match settings.klt_kernel {
            LkKernel::WindowedU8 => Some(RigFlow::new(
                rig_flow_settings(&settings),
                rig_flow_cameras(&rig, &frontend, settings.flow.rig),
            )?),
            LkKernel::F32 | LkKernel::FixedPointU8 => None,
        };
        let wheel = rig
            .wheels
            .as_ref()
            .map(wheel::WheelOdometry::new)
            .transpose()?;
        Ok(Self {
            wheel,
            ..Self::assemble(rig, settings, frontend, loop_closer, rig_flow)
        })
    }

    fn assemble(
        rig: SensorRig,
        settings: SystemSettings,
        frontend: OrbFrontend,
        loop_closer: Option<LoopCloser>,
        rig_flow: Option<RigFlow>,
    ) -> Self {
        let camera = rig.primary().pinhole();
        let flow = settings.flow;
        let mut tracker = Tracker::new(settings.map_projection)
            .with_lk_kernel(settings.klt_kernel)
            .with_lk_window(flow.window)
            .with_track_refill(flow.refill)
            .with_relocalization_solver(settings.relocalization.solver)
            .with_local_map_rules(settings.tracking.local_map);
        if flow.rig == FlowCameras::AllCameras
            && let Some(geometry) = frontend.rig_geometry()
        {
            tracker = tracker.with_rig_flow(Arc::clone(geometry), flow.threads);
        }
        let map = Map::new();
        let recovery_world_epoch = map.world_epoch();
        let map = Arc::new(Mutex::new(map));
        let local_mapping =
            LocalMapping::new(settings.local_mapping, Arc::clone(&map), camera.clone());
        let map_publication_gate = local_mapping.publication_gate();
        Self {
            rig,
            camera,
            stereo_baseline_m: settings.stereo_baseline_m,
            multi_camera: settings.multi_camera,
            tracker,
            two_view_init_config: settings.two_view_init,
            keyframe_policy: settings.keyframe_policy,
            tracking_loss_grace: settings.tracking_loss_grace,
            keyframes_while_lost: settings.keyframes_while_lost,
            recovery: settings.recovery,
            relocalization: settings.relocalization,
            runaway: RunawayDetector::new(
                divergence::RUNAWAY_WINDOW_SEC,
                settings.recovery.max_coast_speed_mps,
            ),
            tilt: TiltMonitor::default(),
            recovery_world_epoch,
            reseed_held: false,
            last_skip: None,
            reseed_coast_from_sec: 0.0,
            reseed_level_rad: 0.0,
            reseed_tracked_sec: 0.0,
            segments: Segments::default(),
            own_window: None,
            session: None,
            tracking_config: settings.tracking,
            growth_neighbours: settings.growth_neighbours,
            keyframe_growth: settings.keyframe_growth,
            growth_min_baseline_ratio: settings.growth_min_baseline_ratio,
            growth_done_through: None,
            pose_gate: settings.pose_gate,
            estimator: estimator::EstimatorState::default(),
            stereo_close_depth: settings.stereo_close_depth_m,
            debug: false,
            debug_messages: Vec::new(),
            map,
            map_publication_gate,
            local_mapping,
            local_ba: settings.local_ba,
            state: SystemState::new(),
            inertial: InertialState::new(),
            growth_queue: GrowthQueueCounters::default(),
            loop_closer,
            loop_closure_events: Vec::new(),
            frontend,
            previous_image: None,
            tracking_duration: Duration::ZERO,
            tracking_timings: TrackingTimings::default(),
            deferred_extraction: Duration::ZERO,
            klt_min_tracks: settings.klt_min_tracks,
            flow_counters: FlowCounters::default(),
            counters: RunCounters::default(),
            coast_counters: CoastCounters::default(),
            reseed_counters: ReseedCounters::default(),
            relocalization_counters: RelocalizationCounters::default(),
            stillness: stillness::StillnessState::default(),
            klt_prediction: settings.klt_prediction,
            flow,
            rig_flow,
            previous_secondary: Vec::new(),
            gyro_rotation: None,
            adopted_keyframe: None,
            next_frame_idx: 0,
            wheel: None,
        }
    }

    /// Ends the run: a loop solve still in flight, and the loops queued behind it, are written
    /// back now instead of at a frame boundary that will not come. Call it after the last frame;
    /// [`Self::drain_loop_closure_events`] then reports them.
    ///
    /// Keyframe growth queued to the mapping worker
    /// (`mapping.keyframe_growth: Mapping`) is waited for first, so the final
    /// map holds every keyframe's landmarks. An asynchronous local BA still
    /// in flight is not waited for.
    pub fn finish(&mut self) {
        self.flush_growth();
        let context = self.loop_closing_context();
        let Some(loop_closer) = self.loop_closer.as_mut() else {
            return;
        };
        let outcome = {
            let mut map = self.map.lock().unwrap();
            loop_closer.finish(&mut map, &self.camera, context)
        };
        self.adopt_loop_outcome(outcome);
    }

    pub fn drain_loop_closure_events(&mut self) -> Vec<LoopClosureEvent> {
        std::mem::take(&mut self.loop_closure_events)
    }

    /// The system's sensor calibration, restricted to the selected sensors.
    pub fn rig(&self) -> &SensorRig {
        &self.rig
    }

    /// Buffers IMU samples for the frames to come, in the body frame. Call it
    /// as samples arrive; each frame uses the samples up to its own
    /// timestamp. The caller must feed every sample up to an image's
    /// timestamp before passing that image: a frame processed ahead of its
    /// samples predicts from stale ones, and its keyframe's IMU edge stays
    /// short for good. Samples with a non-finite timestamp or more than 30 s
    /// ahead of the latest image are ignored, and so are all samples when the
    /// rig has no IMU.
    pub fn process_imu(&mut self, samples: &[ImuMeasurement]) {
        if self.rig.imu.is_none() {
            return;
        }
        self.inertial.insert_buffer_samples(samples);
    }

    /// Buffers wheel-encoder samples for the keyframes to come. Call it as
    /// samples arrive, every sample up to an image's timestamp before that
    /// image, like [`Self::process_imu`]. Each pair of consecutive keyframes
    /// the samples cover becomes a wheel factor in local visual-inertial BA;
    /// an interval with more than 0.5 s between samples, or between a
    /// keyframe and its nearest sample, gets none. Ignored when the rig has
    /// no wheels.
    pub fn process_wheel(&mut self, samples: &[WheelMeasurement]) {
        if let Some(wheel) = &mut self.wheel {
            wheel.push(samples);
        }
    }

    /// Extracts features from one image captured at `timestamp_sec` (on the
    /// IMU samples' clock) and tracks it. The system numbers its frames
    /// itself, in call order. For a rig with a fisheye model the image is the
    /// raw fisheye image (see [`SensorRig`]).
    ///
    /// # Errors
    ///
    /// Invalid input (including a timestamp not later than the previous
    /// processed frame's), a stereo rig (use [`Self::process_stereo`]) or a
    /// feature-extraction failure; the system state, including image history,
    /// is then unchanged, except that `flow.kernel: WindowedU8` keeps the
    /// failed image as its previous flow frame and so drops its tracks on the
    /// next call. IMU samples already buffered are kept.
    pub fn process_image(
        &mut self,
        timestamp_sec: f64,
        image: &Image<u8, 1>,
    ) -> Result<TrackingResult, ProcessError> {
        self.process_capture(timestamp_sec, Capture::Mono(image), |_, _| ())
            .map(|(result, ())| result)
    }

    /// Like [`Self::process_image`] for a rectified stereo pair; a mono
    /// pipeline rejects it (use [`Self::process_image`]).
    pub fn process_stereo(
        &mut self,
        timestamp_sec: f64,
        left: &Image<u8, 1>,
        right: &Image<u8, 1>,
    ) -> Result<TrackingResult, ProcessError> {
        self.process_capture(timestamp_sec, Capture::Stereo(left, right), |_, _| ())
            .map(|(result, ())| result)
    }

    /// Like [`Self::process_image`] for one capture of a multi-camera rig:
    /// `images[c]` comes from rig camera `c` (see [`SensorRig::cameras`]),
    /// all taken at `timestamp_sec`. Other pipelines reject it.
    pub fn process_rig(
        &mut self,
        timestamp_sec: f64,
        images: &[&Image<u8, 1>],
    ) -> Result<TrackingResult, ProcessError> {
        self.process_capture(timestamp_sec, Capture::Rig(images), |_, _| ())
            .map(|(result, ())| result)
    }

    /// Tracks a capture at `timestamp_sec` and copies its trajectory anchor
    /// before the mapper can publish another pose correction. For a scored
    /// frame, call [`KeyframeAnchoredTrajectory::record_anchor`] on the same
    /// trajectory before processing the next capture.
    ///
    /// # Errors
    ///
    /// The same input and feature-extraction errors as the corresponding
    /// mono, stereo, or rig entry point.
    pub fn process_with_trajectory(
        &mut self,
        timestamp_sec: f64,
        capture: Capture<'_>,
        trajectory: &KeyframeAnchoredTrajectory,
    ) -> Result<(TrackingResult, TrajectoryAnchor), ProcessError> {
        self.process_capture(timestamp_sec, capture, |system, result| {
            // As in keyframe_poses_of, a poisoned map supplies no reference.
            let map = system.map.lock().ok();
            trajectory.capture_anchor(
                result.pose_world_to_cam,
                system.state.current_keyframe_idx,
                map.as_ref().map_or(1.0, |map| map.world_scale()),
                |id| {
                    map.as_ref()?
                        .get_keyframe(id)
                        .map(|kf| kf.frame.pose_world_to_cam)
                },
            )
        })
    }

    fn process_capture<T>(
        &mut self,
        timestamp_sec: f64,
        capture: Capture<'_>,
        snapshot: impl FnOnce(&Self, &TrackingResult) -> T,
    ) -> Result<(TrackingResult, T), ProcessError> {
        let latest = self.inertial.latest_image_timestamp_sec;
        let image = match capture {
            Capture::Mono(image) => {
                input::validate_image(timestamp_sec, latest, image)?;
                if self.stereo_baseline_m.is_some() {
                    return Err(ProcessError::StereoRequired);
                }
                if self.multi_camera {
                    return Err(ProcessError::RigRequired);
                }
                image
            }
            Capture::Stereo(left, right) => {
                input::validate_stereo_pair(timestamp_sec, latest, left, right)?;
                if self.multi_camera {
                    return Err(ProcessError::RigRequired);
                }
                if self.stereo_baseline_m.is_none() {
                    return Err(ProcessError::MonoPipeline);
                }
                left
            }
            Capture::Rig(images) => {
                if !self.multi_camera {
                    return Err(ProcessError::NotARig);
                }
                input::validate_rig_images(timestamp_sec, latest, images, self.rig.cameras())?;
                let Some(&primary) = images.first() else {
                    return Err(ProcessError::NotARig);
                };
                primary
            }
        };
        let pending = PendingFrame {
            idx: self.next_frame_idx,
            capture,
        };
        let primary_only = [image];
        let images: &[&Image<u8, 1>] = match capture {
            Capture::Rig(images) => images,
            Capture::Mono(_) | Capture::Stereo(..) => &primary_only,
        };
        let deferrable = self.klt_min_tracks.is_some()
            && self.state.mode != SystemMode::Bootstrap
            && (self.previous_image.is_some()
                || self.rig_flow.as_ref().is_some_and(RigFlow::has_frames));
        let source = if deferrable {
            FrameSource::Deferred(pending)
        } else {
            FrameSource::Ready(Box::new(self.extract(pending)?))
        };
        self.track_frame(source, image, images, timestamp_sec, snapshot)
    }

    /// ORB features of a capture.
    fn extract(&mut self, pending: PendingFrame<'_>) -> Result<Frame, ProcessError> {
        match pending.capture {
            Capture::Mono(image) => self.frontend.prepare_image(pending.idx, image),
            Capture::Stereo(left, right) => {
                self.frontend.prepare_stereo_pair(pending.idx, left, right)
            }
            Capture::Rig(images) => self.frontend.prepare_rig(pending.idx, images),
        }
        .map_err(ProcessError::Frontend)
    }

    /// The frame `source` describes, extracting it if it was deferred; the
    /// extraction time is kept out of `tracking_duration`.
    fn resolve(&mut self, source: FrameSource<'_>) -> Result<Box<Frame>, ProcessError> {
        match source {
            FrameSource::Ready(frame) => Ok(frame),
            FrameSource::Deferred(pending) => {
                let mut frame = self.extract(pending)?;
                self.deferred_extraction += self.frontend.observation().duration;
                self.report_stereo(&frame);
                frame.ensure_undistorted(&self.camera);
                Ok(Box::new(frame))
            }
        }
    }

    /// The ORB frame of `tracked`, extracting it when optical flow tracked
    /// the frame without one.
    fn orb_frame(&mut self, tracked: TrackedFrame<'_>) -> Result<Frame, ProcessError> {
        match tracked {
            TrackedFrame::Orb(frame) => Ok(*frame),
            TrackedFrame::Flow(source) => self.resolve(source).map(|frame| *frame),
        }
    }

    /// Takes a prepared or deferred frame as the next one and tracks it. On
    /// an error, from a deferred extraction, the system is left as it was,
    /// but for `WindowedU8`'s flow frames, which already hold this capture.
    fn track_frame<T>(
        &mut self,
        source: FrameSource<'_>,
        image: &Image<u8, 1>,
        images: &[&Image<u8, 1>],
        timestamp_sec: f64,
        snapshot: impl FnOnce(&Self, &TrackingResult) -> T,
    ) -> Result<(TrackingResult, T), ProcessError> {
        let next_frame_idx = self.next_frame_idx;
        let latest_image_timestamp_sec = self.inertial.latest_image_timestamp_sec;
        let tracking_timings = self.tracking_timings;
        self.next_frame_idx += 1;
        self.inertial.latest_image_timestamp_sec = Some(timestamp_sec);
        if let FrameSource::Ready(frame) = &source {
            self.report_stereo(frame);
        }
        // Taken out for the call so tracking can borrow it alongside `self`.
        let previous_image = self.previous_image.take();
        self.tracking_timings = TrackingTimings::default();
        self.deferred_extraction = Duration::ZERO;
        let tracking_start = Instant::now();
        self.last_skip = None;
        self.prepare_flow(images, next_frame_idx as u64);
        match self.process_prepared(
            source,
            previous_image.as_ref(),
            image,
            images,
            timestamp_sec,
            snapshot,
        ) {
            Ok((mut result, anchor)) => {
                if result.status != TrackingStatus::Skipped {
                    self.last_skip = None;
                }
                result.skip = self.last_skip;
                self.coast_counters.record_skip(result.skip);
                self.tracking_duration = tracking_start
                    .elapsed()
                    .saturating_sub(self.deferred_extraction);
                // `WindowedU8` keeps its own level-0 copies.
                if self.rig_flow.is_none() {
                    self.retain_previous_image(image, previous_image);
                }
                if self.tracker.flows_rig() {
                    self.retain_secondary_images(images.get(1..).unwrap_or_default());
                }
                if let Some(session) = self.session.as_mut() {
                    session.record_frame(next_frame_idx, timestamp_sec);
                }
                Ok((result, anchor))
            }
            Err(error) => {
                self.next_frame_idx = next_frame_idx;
                self.inertial.latest_image_timestamp_sec = latest_image_timestamp_sec;
                self.tracking_timings = tracking_timings;
                self.previous_image = previous_image;
                Err(error)
            }
        }
    }

    /// Prepares the `WindowedU8` flow frames of capture `frame_idx`. The
    /// tracks' pixels refer to the previous capture: when prepare fails, or
    /// the previous frame is not capture `frame_idx - 1` (a failed prepare
    /// left a fresh pair of this capture, or a failed extraction this
    /// capture), they are cleared, so no template is cut at stale pixels in
    /// another image.
    fn prepare_flow(&mut self, images: &[&Image<u8, 1>], frame_idx: u64) {
        let Some(rig_flow) = self.rig_flow.as_mut() else {
            return;
        };
        match rig_flow.prepare(images, frame_idx, &mut self.tracking_timings) {
            Ok(()) => {
                let follows = rig_flow
                    .previous_frame(0)
                    .is_some_and(|previous| previous.frame_id() + 1 == frame_idx);
                if !follows {
                    self.tracker.reset_tracks();
                }
            }
            Err(error) => {
                self.tracker.reset_tracks();
                if self.debug {
                    debug_line!(
                        self,
                        "[flow] frame={frame_idx} frames not prepared: {error}"
                    );
                }
            }
        }
    }

    /// Time the latest successfully processed frame spent in tracking and
    /// mapping, excluding feature extraction (see [`Self::frontend_observation`]).
    pub fn tracking_duration(&self) -> Duration {
        self.tracking_duration
    }

    /// Per-stage times of the latest successfully processed frame's
    /// tracking; zero for stages it did not run (in bootstrap all but
    /// `WindowedU8`'s `flow_prepare`).
    pub fn tracking_timings(&self) -> &TrackingTimings {
        &self.tracking_timings
    }

    /// Tallies of the per-frame estimators since the system was built.
    pub fn run_counters(&self) -> RunCounters {
        RunCounters {
            stillness: self.stillness.counters,
            ..self.counters
        }
    }

    /// Tallies of the stages beside the per-frame estimators so far. An
    /// asynchronous local BA or loop solve still in flight is not counted yet.
    pub fn stage_counters(&self) -> StageCounters {
        StageCounters {
            loop_closure: self
                .loop_closer
                .as_ref()
                .map(LoopCloser::counters)
                .unwrap_or_default(),
            reseed: self.reseed_counters,
            relocalization: self.relocalization_counters,
            coast: self.coast_counters,
            ba_writeback: self.local_mapping.ba_writeback_counters(),
            growth_queue: self.growth_queue,
        }
    }

    /// Tallies of optical-flow-first tracking (`flow.first`) so far.
    pub fn flow_counters(&self) -> FlowCounters {
        let (klt_errors, snap_errors) = self.tracker.flow_errors();
        FlowCounters {
            klt_errors,
            snap_errors,
            ..self.flow_counters
        }
    }

    /// The frontend output of the latest successfully processed frame.
    pub fn frontend_observation(&self) -> &FrontendObservation {
        self.frontend.observation()
    }

    /// Copies `image` into the previous-image buffer, reusing its allocation.
    fn retain_previous_image(&mut self, image: &Image<u8, 1>, buffer: Option<Image<u8, 1>>) {
        self.previous_image = match buffer {
            Some(mut buffer) if buffer.size() == image.size() => {
                buffer.as_slice_mut().copy_from_slice(image.as_slice());
                Some(buffer)
            }
            _ => Some(image.clone()),
        };
    }

    /// Copies rig cameras 1 and up into their previous-image buffers.
    fn retain_secondary_images(&mut self, images: &[&Image<u8, 1>]) {
        self.previous_secondary.truncate(images.len());
        for (camera, image) in images.iter().enumerate() {
            match self.previous_secondary.get_mut(camera) {
                Some(buffer) if buffer.size() == image.size() => {
                    buffer.as_slice_mut().copy_from_slice(image.as_slice());
                }
                Some(buffer) => *buffer = (*image).clone(),
                None => self.previous_secondary.push((*image).clone()),
            }
        }
    }

    fn report_stereo(&mut self, frame: &Frame) {
        if !self.debug {
            return;
        }
        if frame.is_rig() {
            let mut depths: Vec<f64> = frame
                .rig
                .stereo_points
                .iter()
                .flatten()
                .map(|p| p.z)
                .collect();
            depths.sort_by(f64::total_cmp);
            let median = depths.get(depths.len() / 2).copied().unwrap_or(0.0);
            let per_camera: Vec<usize> = frame.rig.camera_ranges.iter().map(|r| r.len()).collect();
            debug_line!(
                self,
                "[overlap] frame={} features={per_camera:?} triangulated={} median_depth={median:.3}m",
                frame.idx,
                depths.len()
            );
            return;
        }
        let Some(matched) = self.frontend.observation().stereo_matched else {
            return;
        };
        let mut depths: Vec<f32> = frame.depth.iter().copied().filter(|&d| d > 0.0).collect();
        let median = if depths.is_empty() {
            0.0
        } else {
            depths.sort_by(|a, b| a.total_cmp(b));
            depths[depths.len() / 2]
        };
        debug_line!(
            self,
            "[stereo] frame={} matched={matched} median_depth={median:.3}m",
            frame.idx
        );
    }

    /// Tracks one frame of prepared or deferred features.
    fn process_prepared<T>(
        &mut self,
        source: FrameSource<'_>,
        previous_image: Option<&Image<u8, 1>>,
        current_image: &Image<u8, 1>,
        images: &[&Image<u8, 1>],
        timestamp_sec: f64,
        snapshot: impl FnOnce(&Self, &TrackingResult) -> T,
    ) -> Result<(TrackingResult, T), ProcessError> {
        // Local-BA snapshots, merges, and their correction messages can only
        // cross this boundary between complete tracking frames.
        let publication_gate = self.map_publication_gate.clone();
        let _publication = publication_gate
            .as_ref()
            .map(|gate| gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        self.apply_local_mapping_results();
        self.apply_growth_results();
        self.apply_loop_closing_results();
        self.adopt_landmarks();
        // Fill the per-frame undistortion cache once; tracking, BA gathering,
        // growth, and fuse all read from it. A deferred frame fills it when
        // it is extracted.
        let source = match source {
            FrameSource::Ready(mut frame) => {
                frame.ensure_undistorted(&self.camera);
                FrameSource::Ready(frame)
            }
            deferred => deferred,
        };

        let result = match self.state.mode {
            SystemMode::Bootstrap => {
                let frame = self.resolve(source)?;
                Ok(self.bootstrap_step(*frame, timestamp_sec))
            }
            SystemMode::ImuInit => self.inertial_init_step(
                source,
                previous_image,
                current_image,
                images,
                timestamp_sec,
            ),
            SystemMode::Tracking => {
                self.tracking_step(source, previous_image, current_image, images, timestamp_sec)
            }
        }?;
        let captured = snapshot(self, &result);
        Ok((result, captured))
    }

    /// Runs `f` against the live map points, holding the map lock only for the
    /// duration of the call. Avoids cloning the whole point list (descriptors
    /// included) for read-only consumers such as viz logging and summaries.
    pub fn with_map_points<R>(&self, f: impl FnOnce(&[MapPoint]) -> R) -> R {
        f(self.map.lock().unwrap().map_points())
    }

    /// Returns the index of the current reference keyframe, if tracking has one.
    pub fn current_keyframe_idx(&self) -> Option<usize> {
        self.state.current_keyframe_idx.and_then(|ki| {
            self.map
                .lock()
                .unwrap()
                .get_keyframe(ki)
                .map(|kf| kf.frame.idx)
        })
    }

    /// `T_cw` of each keyframe numbered in `frame_indices` that the map
    /// holds, and the world scale, read under one map lock so no correction
    /// lands between them. Empty if the map lock is poisoned.
    pub fn keyframe_poses_of(&self, frame_indices: &[usize]) -> KeyframePoses {
        let Ok(map) = self.map.lock() else {
            return KeyframePoses::default();
        };
        let poses = frame_indices.iter().filter_map(|&idx| {
            map.get_keyframe(idx)
                .map(|kf| (idx, kf.frame.pose_world_to_cam))
        });
        KeyframePoses::new(poses, map.world_scale())
    }

    /// Every keyframe's `T_cw` and the world scale, read under one map lock.
    /// An asynchronous local BA still in flight lands after it. Empty if the
    /// map lock is poisoned.
    pub fn keyframe_poses(&self) -> KeyframePoses {
        let Ok(map) = self.map.lock() else {
            return KeyframePoses::default();
        };
        let poses = map
            .keyframes()
            .iter()
            .map(|kf| (kf.frame.idx, kf.frame.pose_world_to_cam));
        KeyframePoses::new(poses, map.world_scale())
    }

    /// Returns the number of active (non-culled) map points.
    pub fn num_active_map_points(&self) -> usize {
        self.map.lock().unwrap().num_active_map_points()
    }

    /// Drain any debug messages accumulated since the last call.
    pub fn drain_debug_messages(&mut self) -> Vec<String> {
        std::mem::take(&mut self.debug_messages)
    }

    /// Records a session for an offline pass: a stamp per tracked frame and
    /// the seeds of the map. The online run behaves as without it. Off after
    /// [`SlamSystem::build`]; turning it off drops what was recorded.
    pub fn set_session_recording(&mut self, on: bool) {
        match (on, self.session.is_some()) {
            (true, false) => {
                let mut log = session_log::SessionLog::default();
                // Started on a seeded map: its keyframes form one segment in
                // the map's current inertial state. Those tracked before now
                // are unstamped and stay out of an offline solve.
                if self.state.current_keyframe_idx.is_some() {
                    log.begin_segment(0, self.state.imu_initialized);
                }
                self.session = Some(log);
            }
            (false, true) => self.session = None,
            _ => {}
        }
    }

    /// The recorded session with `imu`, the samples fed to it; `None` unless
    /// recording. `source_ns` gives the source's own stamp (ns) of a frame
    /// processed at `t` seconds when the caller has one; otherwise the nearest
    /// ns of `t` is kept. A keyframe tracked before recording began is
    /// stamped NaN and `None`.
    pub fn session_dump(
        &self,
        imu: Vec<ImuSample>,
        source_ns: impl Fn(f64) -> Option<i64>,
    ) -> Option<SessionDump> {
        let log = self.session.as_ref()?;
        let map = self
            .map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (keyframes, landmarks) = snapshot_map(
            &map,
            &self.rig,
            |kf| log.tag_of(kf),
            |frame| {
                let t = log.timestamp_of(frame);
                (t, source_ns(t).or_else(|| nearest_ns(t)))
            },
        );
        Some(SessionDump {
            version: SESSION_DUMP_VERSION,
            rig: session_rig(&self.rig),
            scale_factor: map.scale_pyramid().factor,
            keyframes,
            landmarks,
            imu,
            gravity_world: self.inertial.gravity_world.to_array(),
            revisit_edges: Vec::new(),
        })
    }

    /// Toggles per-frame diagnostics: bootstrap skip and reject reasons,
    /// tracking reject reasons, keyframe growth and fuse counters. Off after
    /// [`SlamSystem::build`].
    pub fn set_debug(&mut self, on: bool) {
        self.debug = on;
        if !on {
            self.debug_messages.clear();
        }
    }

    fn apply_local_mapping_results(&mut self) {
        let Some(reference_idx) = self.state.current_keyframe_idx else {
            // Still drain results so a completed worker cannot build a result backlog.
            let _ = self.local_mapping.drain_results();
            return;
        };

        let results = self.local_mapping.drain_results();
        if !results.is_empty() {
            self.refresh_track_positions();
        }
        for result in &results {
            self.apply_local_mapping_result(reference_idx, result);
        }
    }

    /// One local-BA `result`, tracking against `reference_idx`.
    fn apply_local_mapping_result(&mut self, reference_idx: usize, result: &LocalBaMergeResult) {
        if let Some((kf_idx, marginal)) = result.newest_marginal {
            self.estimator.newest_marginal = Some((kf_idx, result.world_epoch, marginal));
        }
        // Propagated corrections come only with a solved one; the solve is
        // what changed the map.
        if result.keyframe_corrections.iter().any(|c| !c.propagated) {
            self.estimator.map_changed = true;
            self.estimator.anchor_next_frame =
                self.tracking_config.snapback_fix == SnapbackFix::AnchorNextFrame;
        }
        let correction_of = |kf_idx: Option<usize>| {
            result
                .keyframe_corrections
                .iter()
                .find(|correction| Some(correction.kf_idx) == kf_idx)
        };
        if let Some(anchor) = correction_of(self.state.loss_anchor_kf) {
            self.state
                .correct_pose_before_loss(anchor.pose_before, anchor.pose_after, 1.0);
        }
        let Some(correction) = correction_of(Some(reference_idx)) else {
            return;
        };

        self.state
            .correct_tracking_pose(correction.pose_before, correction.pose_after);
        // A decoupled reference's state is what the refresh keeps out.
        if !self.reference_decoupled(reference_idx) {
            self.state.velocity_world = correction.velocity_world;
            self.inertial.bias = correction.imu_bias;
        }
    }

    /// Rewrites the tracks' stored map-point positions after a map change,
    /// under one map lock; only `WindowedU8` shards read them.
    fn refresh_track_positions(&mut self) {
        if self.rig_flow.is_none() {
            return;
        }
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.tracker.refresh_positions(&map);
    }

    /// Spawns tracks on the landmarks the latest keyframe created, on the
    /// frame after its insertion (`adopt_landmarks`). Tracks refer to the
    /// previous frame here: a landmark of that very frame starts at its
    /// keypoint; an older keyframe's is tracked into it from the kept
    /// keyframe frames, starting at its projection.
    fn adopt_landmarks(&mut self) {
        let (true, Some(kf_idx)) = (self.flow.adopt_landmarks, self.state.last_keyframe_idx) else {
            return;
        };
        if self.adopted_keyframe == Some(kf_idx) {
            return;
        }
        // Its new landmarks exist only once its queued growth is back.
        if self.keyframe_growth == KeyframeGrowth::Mapping
            && self.growth_done_through < Some(kf_idx)
        {
            return;
        }
        self.adopted_keyframe = Some(kf_idx);
        let previous_idx = self.next_frame_idx.checked_sub(2);
        let pose = self.state.pose_world_to_cam;
        let cameras = self.rig_flow.as_ref().map_or(1, RigFlow::cameras);
        let landmarks: Vec<([f32; 2], usize, usize, Vec3F64)> = {
            let map = self
                .map
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(kf) = map.get_keyframe(kf_idx) else {
                return;
            };
            kf.map_point_by_desc_idx
                .iter()
                .enumerate()
                .filter_map(|(desc_idx, mp_idx)| {
                    let mp_idx = (*mp_idx)?;
                    let mp = map
                        .map_points()
                        .get(mp_idx)
                        .filter(|mp| !mp.culled && mp.keyframe_idx == kf_idx)?;
                    let camera = kf.frame.camera_of(desc_idx);
                    let pixel = *kf.frame.features.keypoints_xy.get(desc_idx)?;
                    (camera < cameras).then_some((pixel, camera, mp_idx, mp.position))
                })
                .collect()
        };
        // The index alone is not enough: a failed prepare leaves a fresh
        // pair of the next capture, where the keyframe's pixels do not hold.
        let at_keyframe = previous_idx == Some(kf_idx)
            && self.rig_flow.as_ref().is_none_or(|flow| {
                flow.previous_frame(0)
                    .is_some_and(|previous| previous.frame_id() == kf_idx as u64)
            });
        for (pixel, camera, mp_idx, position) in landmarks {
            let pixel = if at_keyframe {
                Some(pixel)
            } else {
                self.carry_landmark(kf_idx, camera, pixel, &pose, &position)
            };
            if let Some(pixel) = pixel {
                self.tracker.adopt(pixel, camera, mp_idx, position);
            }
        }
        self.tracker.finish_adoption();
    }

    /// A kept keyframe landmark's pixel in the previous frame (`WindowedU8`
    /// only), starting at its projection at that frame's pose.
    fn carry_landmark(
        &mut self,
        kf_idx: usize,
        camera: usize,
        pixel: [f32; 2],
        pose_world_to_primary: &Pose3d,
        position: &Vec3F64,
    ) -> Option<[f32; 2]> {
        let (model, pose) = match camera {
            0 => (&self.camera, *pose_world_to_primary),
            c => {
                let view = self.frontend.rig_geometry()?.view(c)?;
                (view.pinhole, view.pose(pose_world_to_primary))
            }
        };
        let start =
            crate::tracking::tracker::project_raw(model, &pose.transform_point(position), pixel)
                .unwrap_or(pixel);
        self.rig_flow
            .as_mut()?
            .adopt(kf_idx as u64, camera, pixel, start)
    }

    fn dbg(&mut self, msg: String) {
        if self.debug {
            self.debug_messages.push(msg);
        }
    }

    fn bootstrap_step(&mut self, curr_frame: Frame, timestamp_sec: f64) -> TrackingResult {
        self.bootstrap_step_with(curr_frame, timestamp_sec, |system, frame, timestamp_sec| {
            system.relocalize_with(frame, timestamp_sec, true)
        })
    }

    /// [`Self::bootstrap_step`] with `relocalize` in place of the lost
    /// [`Self::relocalize_with`], so a test can relocalize without a vocabulary.
    fn bootstrap_step_with(
        &mut self,
        curr_frame: Frame,
        timestamp_sec: f64,
        relocalize: impl FnOnce(&mut Self, &Frame, f64) -> bool,
    ) -> TrackingResult {
        // Stereo frames carry metric per-keypoint depth, so we can build a
        // metric map from a single keyframe (ORB-SLAM3's StereoInitialization)
        // instead of waiting for two-view parallax.
        // A re-seed starts only from stereo; a frame without keypoints (no
        // depth, so not metric) must still coast and keep the bridge's samples.
        let mut carried = false;
        let result = if self.state.reseeding() {
            carried = self.coast_while_reseeding(curr_frame.idx, timestamp_sec);
            if self.recovery.relocalize_when_lost && relocalize(self, &curr_frame, timestamp_sec) {
                self.counters.relocalizations_after_give_up += 1;
                self.resume_after_lost_relocalization(timestamp_sec);
                return self.frame_result(TrackingStatus::Tracked);
            }
            self.bootstrap_stereo(curr_frame, timestamp_sec)
        } else if curr_frame.is_metric() {
            self.bootstrap_stereo(curr_frame, timestamp_sec)
        } else {
            self.bootstrap_mono(curr_frame, timestamp_sec)
        };
        if result.status == TrackingStatus::Skipped {
            self.reseed_counters.reseed_stall_frames += u64::from(self.state.reseeding());
            self.last_skip = Some(if carried {
                SkipKind::Reseeding
            } else {
                SkipKind::Bootstrap
            });
        }
        result
    }

    /// Marks this frame's coast trusted when the IMU is confident and the
    /// coasted pose is not a runaway; the runaway check sees every frame.
    fn settle_coast_trust(&mut self, imu_confident: bool) {
        if let Some(SkipKind::Coasting { inertial, .. }) = self.last_skip {
            let runaway = self.runaway.runaway();
            self.coast_counters.coast_runaway_frames += u64::from(runaway);
            self.last_skip = Some(SkipKind::Coasting {
                inertial,
                trusted: imu_confident && !runaway,
            });
        }
    }

    /// Single-frame metric initialization from stereo depth.
    fn bootstrap_stereo(&mut self, mut curr_frame: Frame, timestamp_sec: f64) -> TrackingResult {
        // The map will start at this frame or a later one, so older samples
        // can never enter an edge; a failed attempt (too few stereo points,
        // as in the dark) must not keep them, or the buffer grows for as
        // long as bootstrap keeps failing. A pending bridge keeps its own.
        let bridge_anchor = self.live_bridge_anchor(timestamp_sec);
        self.prune_imu_before(bridge_anchor.map_or(timestamp_sec, |anchor| anchor.timestamp_sec));
        // Build the new map in the current odometry frame (identity at start,
        // or the recovery pose after a tracking loss).
        curr_frame.pose_world_to_cam = self.state.pose_world_to_cam;
        let curr_idx = curr_frame.idx;
        let mut keyframe = Keyframe::from_frame(curr_frame);
        // A kept inertial state only needs a few points to start the map;
        // keyframes at the inertial poses grow it.
        let min_points = if self.state.reseeding() {
            keyframe.velocity_world = self.state.velocity_world;
            keyframe.imu_bias = self.inertial.bias;
            keyframe.segment_start = true;
            self.recovery.min_seed_points
        } else {
            self.recovery.min_cold_start_points
        };

        let insertion = match bootstrap::stereo_initial_map(keyframe, &self.camera, min_points) {
            Ok(insertion) => insertion,
            Err(TooFewStereoPoints { found }) => {
                debug_line!(
                    self,
                    "[bootstrap_stereo] frame={curr_idx} skip: only {found} stereo points \
                     (need >= {min_points})"
                );
                return self.frame_result(TrackingStatus::Skipped);
            }
        };

        // The keyframe and its seeds are published together; tracker state is
        // adopted below only once that succeeded.
        let published = self.map.lock().unwrap().apply_insertion(insertion);
        let added = match published {
            Ok(result) => result.landmark_ids.len(),
            Err(error) => {
                debug_line!(
                    self,
                    "[bootstrap_stereo] frame={curr_idx} publication rejected: {error}"
                );
                return self.frame_result(TrackingStatus::Skipped);
            }
        };

        debug_line!(
            self,
            "[bootstrap_stereo] frame={curr_idx} metric map created with {added} points",
        );
        let bridged =
            bridge_anchor.and_then(|anchor| self.publish_bridge(anchor, curr_idx, timestamp_sec));
        if bridge_anchor.is_some() {
            let counters = &mut self.reseed_counters;
            match bridged {
                Some(_) => counters.reseed_bridges += 1,
                None => counters.reseed_bridges_rejected += 1,
            }
        }
        if self.state.reseeding() {
            let gap = bridged.unwrap_or_else(|| self.unbridged_reseed_gap(timestamp_sec));
            self.note_graph_gap(curr_idx, gap);
        }
        self.state.bridge_anchor = None;

        self.state.velocity = None;
        // The map is already metric (stereo baseline), but gravity, velocities,
        // and the gyro bias still need the inertial init before IMU prediction
        // can run; the solve there keeps scale fixed at 1.
        self.chain_wheel_keyframe(None, curr_idx, timestamp_sec);
        self.finish_bootstrap(curr_idx, curr_idx, timestamp_sec);
        self.prune_imu_before(timestamp_sec);

        self.frame_result(TrackingStatus::KeyframeAccepted)
    }

    fn bootstrap_mono(&mut self, mut curr_frame: Frame, timestamp_sec: f64) -> TrackingResult {
        // Stamp frames with current odometry pose so bootstrap builds
        // the new map in the existing coordinate frame.
        curr_frame.pose_world_to_cam = self.state.pose_world_to_cam;

        let decision = evaluate_bootstrap(
            self.state.bootstrap_frame.as_ref(),
            &curr_frame,
            &self.camera,
            &self.two_view_init_config,
        );
        let two_view_estimate = match decision {
            // A stale reference is dropped with the frame: neither is viable.
            BootstrapDecision::Unusable { keypoints } => {
                debug_line!(
                    self,
                    "[bootstrap] frame={} skip: too few keypoints ({}, need > {})",
                    curr_frame.idx,
                    keypoints,
                    MIN_KEYPOINTS_FOR_BOOTSTRAP,
                );
                self.state.bootstrap_frame = None;
                // No reference is held: the next one is a later frame.
                self.prune_imu_before(timestamp_sec);
                return self.frame_result(TrackingStatus::Skipped);
            }
            BootstrapDecision::StoreAsReference => {
                debug_line!(
                    self,
                    "[bootstrap] frame={} stored as reference (awaiting second frame)",
                    curr_frame.idx,
                );
                self.store_bootstrap_reference(curr_frame, timestamp_sec);
                return self.frame_result(TrackingStatus::Skipped);
            }
            // The reference is kept: only the second frame was unsuitable.
            BootstrapDecision::Rejected {
                reference_idx,
                reason,
            } => {
                debug_line!(
                    self,
                    "[bootstrap] frame={} (ref={}) reject: {:?}",
                    curr_frame.idx,
                    reference_idx,
                    reason,
                );
                // A reference that keeps failing to match has lost the scene
                // (ORB-SLAM3 replaces it on the first such frame; waiting a
                // little keeps the better-conditioned early pairs).
                if self
                    .state
                    .bootstrap_reference_lost(&reason, MAX_LOW_MATCH_REJECTIONS)
                {
                    debug_line!(
                        self,
                        "[bootstrap] frame={} replaces reference {reference_idx}",
                        curr_frame.idx
                    );
                    self.store_bootstrap_reference(curr_frame, timestamp_sec);
                }
                return self.frame_result(TrackingStatus::Skipped);
            }
            BootstrapDecision::Initialized(estimate) => *estimate,
        };
        let prev_bootstrap_frame = self
            .state
            .bootstrap_frame
            .take()
            .expect("an accepted bootstrap consumes the reference it matched against");

        debug_line!(
            self,
            "[bootstrap] frame={} accept: model={} triangulated={} inliers={}",
            curr_frame.idx,
            two_view_estimate.model_kind,
            two_view_estimate.points3d.len(),
            two_view_estimate.estimate.inliers,
        );

        let estimated_pose = two_view_estimate.estimate.pose;
        let prev_pose_world_to_cam = curr_frame.pose_world_to_cam;
        self.state.pose_world_to_cam = estimated_pose;
        curr_frame.pose_world_to_cam = estimated_pose;

        // Promote to Keyframes
        let prev_idx = prev_bootstrap_frame.idx;
        let reference_kf = Keyframe::from_frame(prev_bootstrap_frame);
        let current_kf = Keyframe::from_frame(curr_frame);
        let curr_idx = current_kf.frame.idx;

        // A rejected publication writes nothing, so there is no map to
        // evaluate; treat it like a failed health gate.
        let insertion =
            bootstrap::two_view_initial_map(reference_kf, current_kf, &two_view_estimate);
        if let Err(error) = self.publish_initial_map(insertion, [prev_idx, curr_idx]) {
            debug_line!(
                self,
                "[bootstrap] frame={curr_idx} publication rejected: {error}"
            );
            self.reset_tracking();
            return self.frame_result(TrackingStatus::Skipped);
        }

        // The gate runs after initial BA, which can collapse a badly
        // conditioned pair.
        let health = crate::initialization::initial_map_health(&self.map.lock().unwrap());
        if health.is_degenerate() {
            debug_line!(
                self,
                "[init_gate] reject: valid_in_both={} median_depth={:.3} (need >= {} and > 0)",
                health.valid_in_both,
                health.median_depth_older_kf,
                MIN_VALID_POINTS,
            );
            self.map.lock().unwrap().clear_active();
            self.local_mapping.clear_growth();
            self.reset_tracking();
            return self.frame_result(TrackingStatus::Skipped);
        }

        // Initial BA in publish_initial_map may have refined KF1's pose; sync state
        // and recompute velocity from the post-BA pose.
        if let Some(kf) = self.map.lock().unwrap().get_keyframe(curr_idx) {
            self.state.pose_world_to_cam = kf.frame.pose_world_to_cam;
        }

        if let Some(prev_ts) = self.inertial.bootstrap_timestamp_sec {
            if let Some(edge) = self.inertial.keyframe_edge(
                self.rig.imu_noise(),
                prev_idx,
                curr_idx,
                prev_ts,
                timestamp_sec,
            ) {
                // Through the validated path: endpoints must exist, the edge
                // must be new, and the interval finite and ordered.
                let published = self.map.lock().unwrap().apply_insertion(MapInsertion {
                    imu_factors: vec![edge],
                    ..Default::default()
                });
                if let Err(error) = published {
                    debug_line!(
                        self,
                        "[bootstrap] frame={curr_idx} imu edge rejected: {error}"
                    );
                }
            }
            self.prune_imu_before(timestamp_sec);
        }

        self.state.velocity = Some(Pose3d::between(
            &prev_pose_world_to_cam,
            &self.state.pose_world_to_cam,
        ));

        if let Some(prev_ts) = self.inertial.bootstrap_timestamp_sec {
            self.chain_wheel_keyframe(None, prev_idx, prev_ts);
        }
        self.chain_wheel_keyframe(Some(prev_idx), curr_idx, timestamp_sec);
        self.finish_bootstrap(prev_idx, curr_idx, timestamp_sec);

        self.frame_result(TrackingStatus::KeyframeAccepted)
    }

    fn store_bootstrap_reference(&mut self, frame: Frame, timestamp_sec: f64) {
        self.state.bootstrap_frame = Some(frame);
        self.state.bootstrap_low_match_rejections = 0;
        self.inertial.bootstrap_timestamp_sec = Some(timestamp_sec);
        // Samples before the reference frame can never enter an edge.
        self.prune_imu_before(timestamp_sec);
    }

    /// Publishes the two-view map, refines it with initial BA, and offers both
    /// keyframes to place recognition so a later revisit of the start can
    /// match them.
    fn publish_initial_map(
        &mut self,
        insertion: MapInsertion,
        keyframes: [usize; 2],
    ) -> Result<(), MapMutationError> {
        self.map.lock().unwrap().apply_insertion(insertion)?;
        let refined =
            crate::mapping::ba::run_initial_ba(&mut self.map.lock().unwrap(), &self.camera);
        if let Err(error) = refined {
            debug_line!(self, "[init_ba] {error}; keeping the unrefined map");
        }
        for kf_idx in keyframes {
            self.register_place_recognition(kf_idx);
        }
        Ok(())
    }

    /// Leaves bootstrap with `kf_idx` as the reference keyframe; the seed's
    /// keyframes start at `first_kf_idx` (the two-view reference for a mono
    /// seed), where its segment begins. Inertial initialization follows when
    /// the camera-to-body extrinsic is known, since it relates IMU deltas to
    /// camera poses; otherwise tracking is visual-only.
    fn finish_bootstrap(&mut self, first_kf_idx: usize, kf_idx: usize, timestamp_sec: f64) {
        let own_window = (self.state.reseeding() && self.recovery.own_window_keyframes > 1)
            .then_some(OwnWindow {
                start_kf: first_kf_idx,
                keyframes: 1,
            });
        self.reseed_counters.own_windows_opened += u64::from(own_window.is_some());
        self.set_own_window(own_window);
        // A seed queues no growth: its landmarks exist once it is published.
        self.growth_done_through = self.growth_done_through.max(Some(kf_idx));
        if self.recovery.relocalize_when_lost {
            self.segments.begin(first_kf_idx);
        }
        if let Some(session) = self.session.as_mut() {
            session.begin_segment(first_kf_idx, self.state.imu_initialized);
        }
        self.state.current_keyframe_idx = Some(kf_idx);
        self.state.last_keyframe_idx = Some(kf_idx);
        // A map re-seeded with the inertial state kept tracks inertially at once.
        self.state.mode = if self.state.imu_initialized {
            SystemMode::Tracking
        } else if self.rig.camera_to_body().is_some() {
            self.inertial.schedule.start(kf_idx, timestamp_sec);
            SystemMode::ImuInit
        } else {
            SystemMode::Tracking
        };
        self.inertial.last_keyframe_timestamp_sec = Some(timestamp_sec);
    }

    /// Opens or closes the own window, in the tracker's local map too.
    fn set_own_window(&mut self, own_window: Option<OwnWindow>) {
        self.own_window = own_window;
        self.tracker
            .set_window_start(own_window.map(|window| window.start_kf));
    }

    /// Counts a keyframe into the open own window, closing it once it holds
    /// `own_window_keyframes`.
    fn count_own_window_keyframe(&mut self) {
        let Some(mut window) = self.own_window else {
            return;
        };
        window.keyframes += 1;
        let open = window.keyframes < self.recovery.own_window_keyframes;
        self.reseed_counters.own_windows_filled += u64::from(!open);
        self.set_own_window(open.then_some(window));
    }

    /// Tracks on from a relocalization found while re-seeding. The pose jumped
    /// to the map's, so neither the bridge nor an IMU edge from the last
    /// keyframe holds across it: the next keyframe starts a new chain.
    fn resume_after_lost_relocalization(&mut self, timestamp_sec: f64) {
        self.state.mode = SystemMode::Tracking;
        self.state.last_keyframe_idx = None;
        self.state.bridge_anchor = None;
        self.inertial.last_keyframe_timestamp_sec = Some(timestamp_sec);
        self.reseed_held = false;
    }

    fn frame_result(&self, status: TrackingStatus) -> TrackingResult {
        TrackingResult {
            pose_world_to_cam: self.state.pose_world_to_cam,
            status,
            skip: None,
        }
    }

    /// Drops buffered IMU samples strictly older than `t` (typically the last
    /// keyframe timestamp: the next edge and all per-frame windows start there).
    fn prune_imu_before(&mut self, t: f64) {
        self.inertial.prune_before(t);
    }

    /// Samples older than the last keyframe can't enter any future window
    /// (the next edge and all per-frame predictions start at or after it),
    /// except those an open still run has yet to judge.
    fn prune_imu_after_frame(&mut self, timestamp_sec: f64) {
        if let Some(kf_ts) = self.inertial.last_keyframe_timestamp_sec {
            let floor = kf_ts.min(timestamp_sec);
            let floor = self
                .stillness
                .unjudged_from()
                .map_or(floor, |from| floor.min(from));
            self.prune_imu_before(floor);
        }
    }

    /// Tracks the frame, then attempts VIBA0 on accepted keyframes once the
    /// window is ready and a retry is due.
    fn inertial_init_step(
        &mut self,
        source: FrameSource<'_>,
        previous_image: Option<&Image<u8, 1>>,
        current_image: &Image<u8, 1>,
        images: &[&Image<u8, 1>],
        timestamp_sec: f64,
    ) -> Result<TrackingResult, ProcessError> {
        let mut result =
            self.tracking_step(source, previous_image, current_image, images, timestamp_sec)?;

        if result.status == TrackingStatus::KeyframeAccepted
            && let Some(start_idx) = self.inertial.schedule.start_kf_idx()
        {
            // Snapshot the fields needed after releasing the map lock.
            let kfs: Vec<usize> = self
                .map
                .lock()
                .unwrap()
                .keyframes()
                .iter()
                .filter(|kf| kf.frame.idx >= start_idx)
                .map(|kf| kf.frame.idx)
                .collect();
            let imu_time: f64 = self
                .map
                .lock()
                .unwrap()
                .imu_factors()
                .iter()
                .filter(|f| f.curr_kf_idx >= start_idx)
                .map(|f| f.preintegrated.dt)
                .sum();
            let gate_msg = format_imu_init_gate(
                start_idx,
                kfs.first().copied(),
                kfs.last().copied(),
                kfs.len(),
                self.inertial.initializer.config.min_keyframes,
                imu_time,
                self.inertial.initializer.config.min_time_sec,
            );
            self.dbg(gate_msg);
        }

        let due_for_retry = self.inertial.schedule.retry_due(timestamp_sec);
        let imu_init_ready = self.inertial.initializer.ready(
            &self.map.lock().unwrap(),
            self.inertial.schedule.start_kf_idx(),
        );

        if result.status == TrackingStatus::KeyframeAccepted && due_for_retry && imu_init_ready {
            let Some(start_idx) = self.inertial.schedule.start_kf_idx() else {
                return Ok(result);
            };
            self.inertial.schedule.record_attempt(timestamp_sec);
            let is_mono = !self
                .map
                .lock()
                .unwrap()
                .keyframes()
                .iter()
                .find(|kf| kf.frame.idx >= start_idx)
                .map(|kf| kf.frame.is_metric())
                .unwrap_or(false);
            let prior_a0 = viba0_accel_bias_prior(is_mono);
            // Drop the solve's map lock before applying its result with a new lock.
            let init_result = self.inertial.initializer.try_initialize(
                &self.map.lock().unwrap(),
                self.rig.camera_to_body(),
                self.inertial.bias,
                start_idx,
                1e2,
                prior_a0,
                false,
            );
            match init_result {
                Some(init) => {
                    let applied = self.apply_inertial_initialization(init, start_idx);
                    match applied {
                        Ok(applied) => {
                            self.resume_tracking_after_viba0(timestamp_sec, applied);
                            // Tracking reported this keyframe before alignment and local mapping.
                            result.pose_world_to_cam = self.state.pose_world_to_cam;
                        }
                        // Staying in ImuInit lets the retry throttle re-solve later.
                        Err(error) => {
                            debug_line!(self, "[imu_init] VIBA0 alignment refused: {error}");
                        }
                    }
                }
                None => {
                    self.dbg("[imu_init] VIBA0 rejected: solve failed or invalid scale".into());
                }
            }
        }

        Ok(result)
    }

    /// Applies an inertial initialization to the map and resumes tracking from
    /// the aligned state; a refused alignment changes nothing.
    fn apply_inertial_initialization(
        &mut self,
        init: ImuInitResult,
        start_kf_idx: usize,
    ) -> Result<AppliedInitialization, InertialAlignmentError> {
        let anchor_before = self.loss_anchor_pose();
        let applied = self.inertial.apply_initialization(
            &mut self.map.lock().unwrap(),
            init,
            start_kf_idx,
        )?;
        if let (Some(before), Some(after)) = (anchor_before, self.loss_anchor_pose()) {
            self.state
                .correct_pose_before_loss(before, after, applied.scale);
        }
        self.state.adopt_inertial_initialization(applied.aligned);
        if let Some(session) = self.session.as_mut() {
            session.note_alignment();
        }
        self.refresh_track_positions();
        Ok(applied)
    }

    /// The live pose of the keyframe the last tracked pose of a loss was
    /// tracked against.
    fn loss_anchor_pose(&self) -> Option<Pose3d> {
        let map = self.map.lock().ok()?;
        map.get_keyframe(self.state.loss_anchor_kf?)
            .map(|kf| kf.frame.pose_world_to_cam)
    }

    fn resume_tracking_after_viba0(&mut self, timestamp_sec: f64, applied: AppliedInitialization) {
        // Mirrors ORB-SLAM3: IMU is marked initialized (and tracking resumes)
        // immediately after VIBA0 succeeds — VIBA1/VIBA2 refine
        // bg/ba/scale/gravity further in the background (see
        // try_insert_keyframe), they don't gate resuming tracking.
        self.state.mode = SystemMode::Tracking;
        self.state.imu_init_timestamp_sec = Some(timestamp_sec);
        if !self.local_mapping.submit(self.keyframe_job(true, 0)) {
            self.dbg("[local_mapping] worker is unavailable".into());
        }
        self.apply_local_mapping_results();
        let AppliedInitialization {
            scale,
            gravity_world: gravity,
            gyro_bias: bg,
            ..
        } = applied;
        debug_line!(
            self,
            "[imu_init] VIBA0 accepted: scale={scale:.4} gravity=({:.3},{:.3},{:.3}) \
             gyro_bias=({:.4},{:.4},{:.4})",
            gravity.x,
            gravity.y,
            gravity.z,
            bg.x,
            bg.y,
            bg.z
        );
    }

    /// Local BA updates keyframe state asynchronously, so the cached IMU
    /// state is refreshed from the reference keyframe. With
    /// `relocalization.while_lost` the reference can be a relocalization
    /// candidate older than the last keyframe, whose velocity and bias can be
    /// minutes old: the coasted velocity then stays, with the last keyframe's
    /// bias (ORB-SLAM3's `mpLastKeyFrame`). So it does until the next
    /// keyframe after a relocalization, whose turned velocity the reference's
    /// stored one, from before the jump, would undo. An anchor reference
    /// coasts too: its state is the prediction it was inserted at.
    fn refresh_reference_inertial_state(&mut self) {
        let Some(kf_idx) = self.state.current_keyframe_idx else {
            return;
        };
        let map = self.map.lock().unwrap();
        let anchor = map.get_keyframe(kf_idx).is_some_and(|kf| kf.anchor);
        if !anchor && !self.reference_coasts(kf_idx) {
            // ORB-SLAM3 predicts from `mpLastKeyFrame` whatever its reference.
            let state_idx = match self.state.last_keyframe_idx {
                Some(last) if self.tracking_config.local_map == LocalMapRules::OrbSlam3 => last,
                _ => kf_idx,
            };
            let Some(kf) = map.get_keyframe(state_idx) else {
                return;
            };
            // The propagation integrates with `inertial.bias`: the keyframe's.
            self.inertial.bias = kf.imu_bias;
            self.state.velocity_world = self
                .propagated_frame_velocity(kf, state_idx)
                .unwrap_or(kf.velocity_world);
            return;
        }
        if map.get_keyframe(kf_idx).is_none() {
            return;
        }
        if let Some(last) = self
            .state
            .last_keyframe_idx
            .and_then(|ki| map.get_keyframe(ki))
        {
            self.inertial.bias = last.imu_bias;
        }
    }

    /// Under [`FrameVelocity::PropagatedFromKeyframe`], the velocity at the
    /// previous frame: the reference keyframe's propagated over
    /// `[t_kf, t_prev]` (ORB-SLAM3 `Tracking.cc:1746-1758`). `None` keeps the
    /// keyframe's: the knob off, a pose-inertial mode, no initialized IMU, or
    /// a reference that is not the last keyframe, whose samples are pruned.
    fn propagated_frame_velocity(&self, kf: &Keyframe, kf_idx: usize) -> Option<Vec3F64> {
        if self.tracking_config.frame_velocity != FrameVelocity::PropagatedFromKeyframe
            || self.tracking_config.pose_inertial != PoseInertial::Off
            || !self.state.imu_initialized
            || Some(kf_idx) != self.state.last_keyframe_idx
        {
            return None;
        }
        let t_kf = self.inertial.last_keyframe_timestamp_sec?;
        let t_prev = self.state.last_frame_timestamp_sec;
        if t_prev <= t_kf {
            return None;
        }
        let (preintegrated, _) =
            self.inertial
                .preintegrate_window(self.rig.imu_noise(), t_kf, t_prev);
        (preintegrated.dt > 0.0).then(|| {
            propagate_keyframe_velocity(
                kf.frame.pose_world_to_cam,
                kf.velocity_world,
                self.inertial.gravity_world,
                &preintegrated,
                self.rig.camera_to_body(),
            )
        })
    }

    /// Whether a write-back of the reference `kf_idx` leaves the velocity
    /// and bias alone: a relocalization candidate, or ORB-SLAM3's most-voted
    /// reference, older than the last keyframe, whose state is not the one
    /// tracking predicts from.
    fn reference_decoupled(&self, kf_idx: usize) -> bool {
        self.reference_coasts(kf_idx)
            || (self.tracking_config.local_map == LocalMapRules::OrbSlam3
                && Some(kf_idx) != self.state.last_keyframe_idx)
    }

    /// Whether the reference `kf_idx` leaves the velocity to the coast and
    /// takes only the last keyframe's bias
    /// ([`Self::refresh_reference_inertial_state`]): a relocalization jump,
    /// or a relocalization candidate older than the last keyframe.
    fn reference_coasts(&self, kf_idx: usize) -> bool {
        self.state.relocalization_jump.is_some()
            || (self.relocalization.while_lost && Some(kf_idx) != self.state.last_keyframe_idx)
    }

    fn tracking_step(
        &mut self,
        source: FrameSource<'_>,
        previous_image: Option<&Image<u8, 1>>,
        current_image: &Image<u8, 1>,
        images: &[&Image<u8, 1>],
        timestamp_sec: f64,
    ) -> Result<TrackingResult, ProcessError> {
        let frame_idx = source.idx();
        let pose_before = self.state.pose_world_to_cam;
        let prev_timestamp = self.state.last_frame_timestamp_sec;
        // Restored when a deferred extraction fails, with the rest of the
        // frame's state (see `track_frame`).
        let rollback = self.rollback_point();

        self.refresh_reference_inertial_state();
        self.advance_stillness(timestamp_sec);

        let (candidate_pose, predicted_velocity) =
            self.predict_frame_pose(pose_before, prev_timestamp, timestamp_sec);
        self.update_imu_trust(
            frame_idx,
            timestamp_sec,
            &candidate_pose,
            predicted_velocity.is_some(),
        );
        // A ray seen in the previous camera, in the current one: R_cur_prev
        // over this frame only.
        self.gyro_rotation = (self.flow.gyro_guess == GyroGuess::RotatedRay
            && predicted_velocity.is_some())
        .then(|| candidate_pose.rotation * pose_before.rotation.transpose());

        let currently_lost_for = self
            .state
            .lost_since_sec
            .map_or(0.0, |t0| timestamp_sec - t0);
        let trusted_prediction = self.imu_confident(timestamp_sec);
        let gate = self.pose_gate_reference(
            predicted_velocity.filter(|_| trusted_prediction),
            timestamp_sec - prev_timestamp,
            currently_lost_for,
        );
        let search = self.predicted_flow_search(trusted_prediction, predicted_velocity.is_some());
        let mut survivors = self.flow(previous_image, images, &candidate_pose, search);
        let estimation = Estimation {
            candidate_pose,
            pose_before,
            lost_for_sec: currently_lost_for,
            trusted_prediction,
        };
        let deferred = matches!(source, FrameSource::Deferred(_));
        let flow_only = if deferred {
            self.track_flow_only(
                frame_idx,
                current_image,
                survivors.as_deref(),
                &estimation,
                timestamp_sec,
            )
        } else {
            FlowOnly::Unavailable
        };
        let flow_due = matches!(flow_only, FlowOnly::KeyframeDue(_));
        let (tracked, result, unsettled) = match flow_only {
            FlowOnly::Tracked(estimate, flow_frame) => (
                TrackedFrame::Flow(source),
                Ok(estimate),
                Unsettled::Flow(flow_frame),
            ),
            outcome => {
                let frame = match self.resolve(source) {
                    Ok(frame) => frame,
                    Err(error) => {
                        self.roll_back(rollback);
                        return Err(error);
                    }
                };
                if deferred {
                    self.count_flow_decision(&outcome);
                }
                let candidate_pose = match outcome {
                    FlowOnly::KeyframeDue(pose) => pose,
                    _ => candidate_pose,
                };
                let (result, handed_back) = {
                    let map = self.map.lock().unwrap();
                    self.tracker.estimate(
                        FrameInput {
                            frame: &frame,
                            candidate_pose,
                            pose_before,
                            current_keyframe_idx: self.state.current_keyframe_idx,
                            lost_for_sec: currently_lost_for,
                            trusted_prediction,
                        },
                        survivors.take(),
                        &map,
                        &self.camera,
                    )
                };
                (
                    TrackedFrame::Orb(frame),
                    result,
                    Unsettled::Orb(handed_back),
                )
            }
        };
        // A lock-free flow frame's matches index the flow seeds, which the
        // gate cannot read from the stand-in frame's keypoints.
        let gate = gate.filter(|_| !matches!(&unsettled, Unsettled::Flow(f) if f.seed_pixels));
        let result = result.and_then(|estimate| {
            self.check_tracked_frame(
                &tracked,
                estimate,
                gate.as_ref(),
                prev_timestamp,
                timestamp_sec,
            )
        });
        // A refused flow frame coasts, which needs its ORB frame: extracted
        // before the tracks move, so a failed extraction changes nothing.
        let tracked = match (tracked, &result) {
            (TrackedFrame::Flow(source), Err(_)) => match self.resolve(source) {
                Ok(frame) => TrackedFrame::Orb(frame),
                Err(error) => {
                    self.roll_back(rollback);
                    return Err(error);
                }
            },
            (tracked, _) => tracked,
        };
        self.settle_tracks(frame_idx, &tracked, &result, unsettled, survivors.take());
        self.tracker.spawn_refills();
        self.flow_counters.flow_due_orb_rejected += u64::from(flow_due && result.is_err());

        let (mut status, (matches, withheld), tracked_inliers, reject_reason) = match result {
            Ok(estimate) => {
                self.state.pose_world_to_cam = estimate.pose;
                // ORB-SLAM3 tracks against the most-voted keyframe
                // (`Tracking.cc:3602-3606`); `None` under the default rules.
                if let Some(kf_idx) = estimate.most_voted_keyframe {
                    self.state.current_keyframe_idx = Some(kf_idx);
                }

                // When IMU-initialized, velocity_world was already updated by IMU
                // preintegration (predict_pose_imu → pred_vel) before PnP ran; don't
                // overwrite it with a visual finite-difference, since at 30 fps the
                // inter-frame displacement is noise-dominated during low-translation
                // segments, which would collapse velocity to zero and permanently
                // freeze the IMU pose prediction.
                if !self.state.imu_initialized {
                    self.state.velocity = Some(Pose3d::between(&pose_before, &estimate.pose));
                }

                (
                    TrackingStatus::Tracked,
                    (estimate.matches, estimate.withheld),
                    estimate.inliers,
                    None,
                )
            }
            Err(reason) => {
                // Carry the predicted pose forward instead of freezing at
                // pose_before. state.velocity_world was already advanced by
                // predict_pose_imu above regardless of visual outcome, so
                // anchoring the next frame's prediction on a stale position
                // would desync position/rotation from velocity: every
                // subsequent frame's candidate pose would drift further from
                // reality, making the projection search miss again and
                // compounding a single bad frame into a full tracking loss.
                self.state.pose_world_to_cam = candidate_pose;
                // `trusted` is settled in the lost branch, once the runaway
                // check has seen this pose.
                self.last_skip = Some(SkipKind::Coasting {
                    inertial: predicted_velocity.is_some(),
                    trusted: false,
                });
                (
                    TrackingStatus::Skipped,
                    (Vec::new(), Vec::new()),
                    0,
                    Some(reason),
                )
            }
        };
        if self.debug {
            let msg = match reject_reason {
                Some(reason) => format!("[track] frame={} reject: {:?}", frame_idx, reason),
                None => format!(
                    "[track] frame={} ok: matches={} inliers={}",
                    frame_idx,
                    matches.len(),
                    tracked_inliers,
                ),
            };
            self.debug_messages.push(msg);
        }

        // A flow-tracked frame counts no visibility, as ORB-SLAM3 counts none
        // on a frame without a projection search, and its keyframe verdict was
        // given in `track_flow_only`.
        if status == TrackingStatus::Tracked
            && let TrackedFrame::Orb(frame) = &tracked
        {
            self.count_visibility(frame, &matches, &candidate_pose);
            // A flow frame found due is inserted on its first verdict.
            let pose = self.state.pose_world_to_cam;
            let tracked = TrackedMatches {
                linked: &matches,
                withheld: &withheld,
            };
            let inserted = if flow_due {
                self.insert_tracked_keyframe(
                    frame,
                    timestamp_sec,
                    tracked_inliers,
                    tracked,
                    KeyframeRole::Tracked,
                )
            } else {
                self.try_insert_keyframe(frame, &pose, timestamp_sec, tracked_inliers, tracked)
            };
            if inserted {
                status = TrackingStatus::KeyframeAccepted;
            }
        }

        self.record_frame_pose(prev_timestamp, timestamp_sec);
        if status == TrackingStatus::Skipped {
            // Only a tracked flow frame is left unextracted, so a rejected
            // frame has its ORB frame already; this extracts only if a later
            // check rejects a flow-tracked pose.
            let frame = self.orb_frame(tracked)?;
            if let Some(result) =
                self.recover_or_coast(&mut status, frame, pose_before, timestamp_sec)
            {
                return Ok(result);
            }
        } else {
            self.state.mark_tracked();
        }
        self.state.last_frame_timestamp_sec = timestamp_sec;
        self.prune_imu_after_frame(timestamp_sec);
        Ok(self.frame_result(status))
    }

    /// The motion model's pose at `timestamp_sec` from `pose_before` at
    /// `prev_timestamp`, advancing the world velocity when the IMU predicted;
    /// that velocity is returned with it.
    fn predict_frame_pose(
        &mut self,
        pose_before: Pose3d,
        prev_timestamp: f64,
        timestamp_sec: f64,
    ) -> (Pose3d, Option<Vec3F64>) {
        // Preintegration is prepared here: the system owns bias and the sample
        // buffer. The motion model chooses between it and the visual model.
        let preintegrated = (self.state.imu_initialized && prev_timestamp > 0.0).then(|| {
            self.inertial
                .preintegrate_window(self.rig.imu_noise(), prev_timestamp, timestamp_sec)
                .0
        });
        let (candidate_pose, predicted_velocity) = predict_pose(
            pose_before,
            self.state.velocity,
            self.state.velocity_world,
            preintegrated
                .as_ref()
                .map(|preintegrated| InertialPrediction {
                    preintegrated,
                    camera_to_body: self.rig.camera_to_body(),
                    gravity_world: self.inertial.gravity_world,
                }),
        );
        if let Some(velocity_world) = predicted_velocity {
            self.state.velocity_world = velocity_world; // propagate for next frame
        }
        (candidate_pose, predicted_velocity)
    }

    /// Settles the tracks once the frame's pose is accepted or refused: an ORB
    /// frame reconciles them with its matches or carries the flow survivors;
    /// a flow-tracked frame advances them onto its estimate, or carries the
    /// survivors as a rejected ORB frame does.
    fn settle_tracks(
        &mut self,
        frame_idx: usize,
        tracked: &TrackedFrame<'_>,
        result: &Result<Estimate, MapProjectionRejectReason>,
        unsettled: Unsettled,
        survivors: Option<Vec<FlowSurvivor>>,
    ) {
        match (unsettled, tracked) {
            (Unsettled::Orb(handed_back), TrackedFrame::Orb(frame)) => {
                let map = self.map.lock().unwrap();
                self.tracker.settle(result, handed_back, frame, &map);
            }
            (Unsettled::Flow(flow_frame), _) => match result {
                Ok(estimate) => {
                    self.tracker
                        .accept_flow_only(estimate, survivors.as_deref().unwrap_or_default());
                    let pixels = if flow_frame.seed_pixels {
                        &self.tracker.flow_seeds().pixels
                    } else {
                        &self.tracker.flow_stand_in().features.keypoints_xy
                    };
                    self.frontend.observe_flow(pixels);
                    self.count_flow_frame(
                        frame_idx,
                        flow_frame.n_seeded,
                        estimate,
                        flow_frame.secondary,
                        flow_frame.analytic,
                    );
                    self.tracker.recycle_survivors(survivors);
                }
                Err(_) => {
                    self.flow_counters.flow_refused += 1;
                    self.tracker.settle_refused_flow(survivors);
                }
            },
            (Unsettled::Orb(_), TrackedFrame::Flow(_)) => {}
        }
    }

    /// [`Self::judge_pose_innovation`] on the visual pose, the one `S`
    /// describes, then [`Self::refine_pose_inertial`], on the frame `tracked`
    /// holds: its ORB frame, or the tracker's stand-in for a flow-tracked
    /// one. The scale is fed and the solve's state written only for a pose
    /// both accept.
    fn check_tracked_frame(
        &mut self,
        tracked: &TrackedFrame<'_>,
        mut estimate: Estimate,
        gate: Option<&GateReference>,
        prev_timestamp: f64,
        timestamp_sec: f64,
    ) -> Result<Estimate, MapProjectionRejectReason> {
        let judged = gate.is_some() && self.pose_gate.innovation().is_some();
        if self.pose_inertial_mode() == PoseInertial::Off && !judged {
            return Ok(estimate);
        }
        let stand_in;
        let frame = match tracked {
            TrackedFrame::Orb(frame) => frame,
            TrackedFrame::Flow(_) => {
                stand_in = self.tracker.flow_stand_in().clone();
                &stand_in
            }
        };
        let accepted_nis = self.judge_pose_innovation(frame, &estimate, gate, timestamp_sec)?;
        let commit =
            self.refine_pose_inertial(frame, &mut estimate, prev_timestamp, timestamp_sec)?;
        if let Some(nis) = accepted_nis {
            self.estimator.innovation_scale.push(nis);
        }
        self.apply_pose_inertial(commit);
        Ok(estimate)
    }

    /// Whether this frame's tracked pose is checked against the inertial
    /// prediction: only when the IMU produced one (`velocity`) and is
    /// trusted, and only when the gate judges it.
    fn pose_gate_reference(
        &self,
        velocity: Option<Vec3F64>,
        dt_sec: f64,
        lost_for_sec: f64,
    ) -> Option<GateReference> {
        (velocity.is_some() && self.pose_gate.innovation().is_some()).then(|| GateReference {
            lost: self
                .state
                .pose_before_loss
                .filter(|_| self.state.lost_since_sec.is_some())
                .map(|before_loss| (before_loss, lost_for_sec + dt_sec)),
        })
    }

    /// A rejected frame: relocalization, which sets `status` to tracked, the
    /// coast on the IMU with its keyframe while lost, or giving up, which
    /// returns the bootstrap result.
    fn recover_or_coast(
        &mut self,
        status: &mut TrackingStatus,
        frame: Frame,
        pose_before: Pose3d,
        timestamp_sec: f64,
    ) -> Option<TrackingResult> {
        self.recover_or_coast_with(status, frame, pose_before, timestamp_sec, Self::relocalize)
    }

    /// [`Self::recover_or_coast`] with `relocalize` in place of
    /// [`Self::relocalize`], so a test can relocalize without a vocabulary.
    fn recover_or_coast_with(
        &mut self,
        status: &mut TrackingStatus,
        frame: Frame,
        pose_before: Pose3d,
        timestamp_sec: f64,
        relocalize: impl FnOnce(&mut Self, &Frame, f64) -> bool,
    ) -> Option<TrackingResult> {
        self.coast_counters.lost_runs += u64::from(self.state.lost_since_sec.is_none());
        // With `while_lost` the gate judges the next frame against the
        // keyframe before the jump and can refuse it again: a relocalized frame
        // keeps the lost clock, which only a tracked frame ends, and a run past
        // its grace gives up instead of relocalizing once more.
        let while_lost = self.relocalization.while_lost;
        let expired = while_lost && {
            let lost_since = self.state.mark_lost(
                timestamp_sec,
                pose_before,
                self.state.last_frame_timestamp_sec,
            );
            let grace_sec = self
                .tracking_loss_grace
                .grace_period_sec(self.imu_confident(timestamp_sec));
            timestamp_sec - lost_since >= grace_sec
        };
        // With a settled IMU the system coasts instead (below): a relocalized
        // pose taken from an older part of a drifted map would jump away from
        // the inertial state, which ORB-SLAM3 also avoids in inertial mode.
        if !expired && self.relocalization_due(timestamp_sec) {
            let imu_trusted = self.imu_confident(timestamp_sec);
            if relocalize(self, &frame, timestamp_sec) {
                if imu_trusted {
                    self.counters.relocalizations_while_lost += 1;
                }
                if !while_lost {
                    self.state.mark_tracked();
                }
                *status = TrackingStatus::Tracked;
                return None;
            }
        }
        let lost_since = self.state.mark_lost(
            timestamp_sec,
            pose_before,
            self.state.last_frame_timestamp_sec,
        );
        let recently_lost_for = timestamp_sec - lost_since;

        let imu_confident = self.imu_confident(timestamp_sec);
        self.settle_coast_trust(imu_confident);
        let policy = &self.tracking_loss_grace;
        let grace_period_sec = policy.grace_period_sec(imu_confident);
        let map_established =
            self.map.lock().unwrap().keyframes().len() > policy.min_keyframes_for_grace;

        if !map_established || recently_lost_for >= grace_period_sec {
            debug_line!(
                self,
                "[lost] frame={} giving up after {:.2}s (map_established={}): resetting",
                frame.idx,
                recently_lost_for,
                map_established,
            );
            self.tracker.reset_tracks();
            self.coast_counters.give_ups += 1;
            let kept = self.give_up(&frame, recently_lost_for);
            if kept {
                // This frame's coast is already in the seed.
                self.state.last_frame_timestamp_sec = timestamp_sec;
            }
            let result = self.bootstrap_step(frame, timestamp_sec);
            // The re-coast in `bootstrap_step` spans no time, so it cannot
            // tell that the seed carried this frame's coast.
            if kept && !self.reseed_held && result.status == TrackingStatus::Skipped {
                self.last_skip = Some(SkipKind::Reseeding);
            }
            return Some(result);
        }
        let due = imu_confident && self.keyframe_due_while_lost(timestamp_sec);
        let withheld = self.withhold_lost_keyframe(frame.idx, timestamp_sec, due);
        let due = due && !withheld;
        if due && self.recovery.keep_inertial && self.runaway.runaway() {
            self.coast_counters.lost_keyframes_refused_runaway += 1;
            debug_line!(
                self,
                "[lost] frame={} runaway at {:.1} m/s: no keyframe at the coasted pose",
                frame.idx,
                self.runaway.speed_mps().unwrap_or(f64::NAN)
            );
        } else if due {
            match self.keyframes_while_lost {
                KeyframesWhileLost::Enabled => {
                    if self.insert_keyframe(&frame, timestamp_sec, 0, &[]) {
                        self.coast_counters.lost_keyframes += 1;
                        debug_line!(
                            self,
                            "[lost] frame={} keyframe inserted at the inertial prediction",
                            frame.idx
                        );
                    }
                }
                KeyframesWhileLost::Anchor => {
                    if self.insert_anchor(&frame, timestamp_sec) {
                        self.coast_counters.lost_anchors += 1;
                        debug_line!(
                            self,
                            "[anchor] frame={} inserted at the inertial prediction",
                            frame.idx
                        );
                    }
                }
            }
        }
        None
    }

    /// Adds this frame's pose over `[t0, t1]` to the runaway and tilt checks;
    /// only while the inertial state may be kept, the one reader of both.
    fn record_frame_pose(&mut self, t0: f64, t1: f64) {
        if !self.recovery.keep_inertial {
            return;
        }
        self.forget_recovery_history_of_a_moved_world();
        let pose = self.state.pose_world_to_cam;
        self.runaway.record(t1, pose.camera_centre());
        self.record_tilt(&pose, t0, t1);
    }

    /// Drops the runaway and tilt history once a loop or inertial correction
    /// moved the world it was recorded in: a moved centre reads as speed, and
    /// the force was rotated into the old world.
    fn forget_recovery_history_of_a_moved_world(&mut self) {
        let Some(epoch) = self.map.lock().ok().map(|map| map.world_epoch()) else {
            return;
        };
        if epoch != self.recovery_world_epoch {
            self.runaway.clear();
            self.tilt.clear();
            self.recovery_world_epoch = epoch;
        }
    }

    /// Adds the IMU window `[t0, t1]` of a frame at `pose_world_to_cam` to the
    /// tilt check; only while the inertial state may be kept.
    fn record_tilt(&mut self, pose_world_to_cam: &Pose3d, t0: f64, t1: f64) {
        if !(self.recovery.keep_inertial && self.state.imu_initialized && t0 > 0.0) {
            return;
        }
        let Some(stats) = self.inertial.window_stats(t0, t1) else {
            return;
        };
        let body = body_to_world(pose_world_to_cam, self.rig.camera_to_body());
        self.tilt
            .record(t1, &stats, self.inertial.bias.accel, &body.rotation);
    }

    /// Ends the map tracking was lost in. By default, and for a capture that
    /// is not metric or a map not inertially initialized, everything starts over
    /// ([`SystemState::reset`]). With `reseed.keep_inertial` the inertial
    /// state is kept, and the next map starts at the coasted pose when the
    /// coast `lost_for_sec` long is plausible (by its average and over the
    /// runaway window) and no bias was reset, with an IMU bridge from the
    /// last keyframe; otherwise at the last tracked position, at rest. Either
    /// way the seed takes the gyro's attitude, levelled when the measured
    /// specific force reads gravity alone and is tilted past
    /// [`divergence::MAX_TILT_DEG`]. Under
    /// [`SeedPlacement::Held`] the seed is always held. A give-up before VIBA2
    /// starts cold. Returns whether the inertial state was kept.
    fn give_up(&mut self, frame: &Frame, lost_for_sec: f64) -> bool {
        // A write-back of the old map must not anchor the new one's first frame.
        self.estimator.anchor_next_frame = false;
        let held = self.recovery.seed == SeedPlacement::Held;
        // The capture decides whether the map is metric: a give-up frame without
        // keypoints has no depth and reads monocular.
        let metric_capture = self.stereo_baseline_m.is_some() || self.multi_camera;
        let keep = self.recovery.keep_inertial && self.state.imu_initialized && metric_capture;
        // Gravity is kept only once VIBA2 has refined it (ORB-SLAM3
        // `Tracking.cc:2149` resets before it): a kept seed spends VIBA2.
        let refused = keep && self.inertial.schedule.recently_initialized();
        if refused {
            self.reseed_counters.reseeds_refused_before_viba2 += 1;
        } else if !keep {
            self.reseed_counters.reseeds_cold += 1;
        }
        if !keep || refused {
            self.runaway.clear();
            self.reset_tracking();
            return false;
        }
        self.forget_recovery_history_of_a_moved_world();
        let coasted = self.state.pose_world_to_cam;
        let before = self.state.pose_before_loss.unwrap_or(coasted);
        let give_up_sec = self.state.lost_since_sec.unwrap_or(0.0) + lost_for_sec;
        // The last tracked pose is a frame older than the loss.
        let coast_sec = self
            .state
            .pose_before_loss_sec
            .map_or(lost_for_sec, |before_sec| give_up_sec - before_sec);
        // A coast integrated with a bias the reset throws away is no seed, and
        // a bridge preintegrated at the zeroed bias would contradict it.
        let bias_reset = self.reset_bias_outside_the_envelope();
        let plausible = !held
            && bias_reset.is_empty()
            && !self.runaway.runaway()
            && recovery::coast_is_plausible(
                &before,
                &coasted,
                coast_sec,
                self.recovery.max_coast_speed_mps,
            );
        if !plausible {
            self.runaway.clear();
        }
        // The attitude is the gyro's in both cases: only the translation of
        // an implausible coast is untrusted.
        let (mut seed, mut velocity_world, mut anchor) = if plausible {
            let anchor = self
                .state
                .last_keyframe_idx
                .zip(self.inertial.last_keyframe_timestamp_sec)
                .map(|(kf_idx, timestamp_sec)| BridgeAnchor {
                    kf_idx,
                    timestamp_sec,
                });
            (coasted, self.state.velocity_world, anchor)
        } else {
            (recovery::held_at(&coasted, &before), Vec3F64::ZERO, None)
        };
        let gravity_world = self.inertial.gravity_world;
        let measured_up = self.tilt.measured_up();
        let tilt = measured_up.map_or(f64::NAN, |up| divergence::tilt_deg(up, gravity_world));
        // A sustained acceleration turns the mean force too, but lengthens it.
        let relevel = tilt > divergence::MAX_TILT_DEG
            && self
                .tilt
                .mean_force()
                .is_some_and(|force| divergence::reads_gravity(force, gravity_world));
        if let Some(up) = measured_up.filter(|_| relevel) {
            seed = divergence::leveled(&seed, up, gravity_world);
            velocity_world = Vec3F64::ZERO;
            anchor = None;
            self.tilt.clear();
        }
        let travelled = (coasted.camera_centre() - before.camera_centre()).length();
        debug_line!(
            self,
            "[recover] frame={} inertial state kept; seed at the {} pose (coast {travelled:.2} m \
             in {lost_for_sec:.2} s), bridge from {:?} tilt={tilt:.1}{}{bias_reset}",
            frame.idx,
            if plausible { "coasted" } else { "last tracked" },
            anchor.map(|anchor| anchor.kf_idx),
            if relevel { " levelled" } else { "" },
        );
        let counters = &mut self.reseed_counters;
        counters.reseeds_kept += 1;
        counters.reseeds_held += u64::from(!plausible);
        counters.reseed_tilt_relevels += u64::from(relevel);
        counters.reseeds_bias_reset += u64::from(!bias_reset.is_empty());
        self.reseed_held = !plausible;
        self.reseed_tracked_sec = give_up_sec - coast_sec;
        self.reseed_level_rad = if relevel { tilt.to_radians() } else { 0.0 };
        self.reseed_coast_from_sec = anchor.map_or(give_up_sec, |anchor| anchor.timestamp_sec);
        // No refinement re-aligns the world after a re-seed.
        self.inertial.schedule.close();
        self.map.lock().unwrap().note_reset();
        if let Some(wheel) = &mut self.wheel {
            wheel.reset_map();
        }
        self.state
            .reset_after_loss_keeping_inertial(seed, velocity_world, anchor);
        true
    }

    /// Ends the open wheel interval at keyframe `idx` and starts the next; a
    /// factor joins it to `previous` when the interval started there.
    fn chain_wheel_keyframe(&mut self, previous: Option<usize>, idx: usize, timestamp_sec: f64) {
        if let Some(wheel) = &mut self.wheel {
            let interval = wheel.keyframe(previous, idx, timestamp_sec);
            debug_line!(self, "[wheel] frame={idx} {interval:?}");
        }
    }

    /// [`SystemState::reset`], counted on the map: local mapping starts the
    /// online calibration of the next map from the factory value.
    fn reset_tracking(&mut self) {
        self.map.lock().unwrap().note_reset();
        if let Some(wheel) = &mut self.wheel {
            wheel.reset_map();
        }
        self.state.reset();
        self.estimator.anchor_next_frame = false;
    }

    /// Zeroes a bias a re-seed should not carry into the next map; returns
    /// what it zeroed, for the debug line.
    fn reset_bias_outside_the_envelope(&mut self) -> String {
        let limits = self.rig.imu_bias_limits();
        let bias = &mut self.inertial.bias;
        let mut reset = String::new();
        if bias.accel.length() > limits.accel {
            reset.push_str(&format!(" bias reset ba={:.3}", bias.accel.length()));
            bias.accel = Vec3F64::ZERO;
        }
        if bias.gyro.length() > limits.gyro {
            reset.push_str(&format!(" bias reset bg={:.3}", bias.gyro.length()));
            bias.gyro = Vec3F64::ZERO;
        }
        reset
    }

    /// Carries the pose over a frame of a stalled re-seed on the kept inertial
    /// state, so the map starts where the camera is. A runaway, or a stall
    /// past [`recovery::MAX_BRIDGE_SEC`], holds the translation at rest
    /// instead and drops the bridge; the attitude keeps following the gyro
    /// either way. Returns whether the pose was carried on an inertial
    /// prediction.
    fn coast_while_reseeding(&mut self, frame_idx: usize, timestamp_sec: f64) -> bool {
        self.forget_recovery_history_of_a_moved_world();
        let pose_before = self.state.pose_world_to_cam;
        let prev_timestamp = self.state.last_frame_timestamp_sec;
        let (coasted, inertial) =
            self.predict_frame_pose(pose_before, prev_timestamp, timestamp_sec);
        self.record_tilt(&coasted, prev_timestamp, timestamp_sec);
        self.state.last_frame_timestamp_sec = timestamp_sec;
        if !self.reseed_held {
            self.runaway.record(timestamp_sec, coasted.camera_centre());
            let starved = timestamp_sec - self.reseed_coast_from_sec > recovery::MAX_BRIDGE_SEC;
            if !self.runaway.runaway() && !starved {
                self.state.pose_world_to_cam = coasted;
                return inertial.is_some();
            }
            self.dbg(if starved {
                format!(
                    "[recover] frame={frame_idx} re-seed starved past {:.1}s: translation held",
                    recovery::MAX_BRIDGE_SEC
                )
            } else {
                format!(
                    "[recover] frame={frame_idx} runaway at {:.1} m/s while re-seeding: held at rest",
                    self.runaway.speed_mps().unwrap_or(f64::NAN)
                )
            });
            self.runaway.clear();
            self.reseed_held = true;
            self.reseed_counters.reseeds_held += 1;
            self.state.bridge_anchor = None;
        }
        self.state.velocity_world = Vec3F64::ZERO;
        self.state.pose_world_to_cam = recovery::held_at(&coasted, &pose_before);
        false
    }

    /// The pending bridge anchor, dropped once the gap outgrows
    /// [`recovery::MAX_BRIDGE_SEC`]: preintegration over a longer coast says
    /// nothing.
    fn live_bridge_anchor(&mut self, timestamp_sec: f64) -> Option<BridgeAnchor> {
        if self
            .state
            .bridge_anchor
            .is_some_and(|anchor| timestamp_sec - anchor.timestamp_sec > recovery::MAX_BRIDGE_SEC)
        {
            self.state.bridge_anchor = None;
        }
        self.state.bridge_anchor
    }

    /// Publishes the IMU edge from the last keyframe before a give-up to the
    /// next map's first, with the covariance inflated for the coast, and
    /// returns the pose-graph gap at its position and rotation sigmas.
    fn publish_bridge(
        &mut self,
        anchor: BridgeAnchor,
        kf_idx: usize,
        timestamp_sec: f64,
    ) -> Option<KeyframeGap> {
        let noise =
            recovery::inflated_noise(self.rig.imu_noise(), recovery::BRIDGE_COVARIANCE_SCALE);
        let edge = self.inertial.keyframe_edge(
            noise,
            anchor.kf_idx,
            kf_idx,
            anchor.timestamp_sec,
            timestamp_sec,
        )?;
        let gap_sec = timestamp_sec - anchor.timestamp_sec;
        let (accel_bias_sigma, gyro_bias_sigma) = self
            .recovery
            .bridge_bias
            .sigmas(&self.rig.imu_noise(), gap_sec);
        let gap = bridge_gap(
            &edge.preintegrated.covariance,
            gap_sec,
            accel_bias_sigma,
            gyro_bias_sigma,
        );
        let published = self.map.lock().unwrap().apply_insertion(MapInsertion {
            imu_factors: vec![edge],
            ..Default::default()
        });
        let message = match &published {
            Ok(_) => format!(
                "[recover] frame={kf_idx} bridged from kf={} over {:.2}s",
                anchor.kf_idx,
                timestamp_sec - anchor.timestamp_sec
            ),
            Err(error) => format!("[recover] frame={kf_idx} bridge rejected: {error}"),
        };
        self.dbg(message);
        published.ok().map(|_| gap)
    }

    /// A re-seed without a bridge (held, levelled or starved) is placed only to
    /// within the coast speed over the time since the last keyframe, or for a
    /// held one since its pose was last tracked (a coast keyframe is later),
    /// and turned to within the gyro's white noise and largest kept bias over
    /// it, or the levelling angle when larger.
    fn unbridged_reseed_gap(&self, timestamp_sec: f64) -> KeyframeGap {
        let since_sec = if self.reseed_held {
            Some(self.reseed_tracked_sec)
        } else {
            self.inertial.last_keyframe_timestamp_sec
        };
        let gap_sec = since_sec.map_or(0.0, |t| (timestamp_sec - t).max(0.0));
        let gyro_noise = self.rig.imu_noise().gyro_noise;
        KeyframeGap::Reseeded {
            sigma_m: self.recovery.max_coast_speed_mps * gap_sec,
            sigma_rad: (gyro_noise * gap_sec.sqrt() + self.rig.imu_bias_limits().gyro * gap_sec)
                .max(self.reseed_level_rad),
        }
    }

    fn note_graph_gap(&mut self, kf_idx: usize, gap: KeyframeGap) {
        if let Some(loop_closer) = self.loop_closer.as_mut() {
            loop_closer.note_keyframe_gap(kf_idx, gap);
        }
    }

    /// Visibility bookkeeping over the local map only (mirrors ORB-SLAM3,
    /// which counts mnVisible on local-map points): full-map scans here would
    /// grow with trajectory length.
    fn count_visibility(&self, frame: &Frame, matches: &[(usize, usize)], candidate_pose: &Pose3d) {
        let mut map_guard = self.map.lock().unwrap();
        let current_kf = self
            .state
            .current_keyframe_idx
            .and_then(|ki| map_guard.get_keyframe(ki));
        let local_indices = select_local_map_points(
            &map_guard,
            matches,
            current_kf,
            self.tracker.local_map_config(),
        )
        .points;
        let visible = crate::tracking::local_map::landmarks_in_frame_frustum(
            &map_guard,
            &local_indices,
            &self.camera,
            candidate_pose,
            frame,
        );
        map_guard.update_observation_counts(&visible, matches);
    }

    /// Tracks a deferred frame from its flow survivors alone when they carry
    /// it and no keyframe is due; ORB then never runs for this frame.
    fn track_flow_only(
        &mut self,
        idx: usize,
        current_image: &Image<u8, 1>,
        survivors: Option<&[FlowSurvivor]>,
        estimation: &Estimation,
        timestamp_sec: f64,
    ) -> FlowOnly {
        let (Some(min_tracks), Some(survivors)) = (self.klt_min_tracks, survivors) else {
            return FlowOnly::Unavailable;
        };
        if let FlowPose::AnalyticGn { max_iter } = self.flow.pose
            && let Some(outcome) = self.track_flow_analytic(
                idx,
                current_image,
                survivors,
                estimation,
                timestamp_sec,
                (min_tracks, max_iter),
            )
        {
            return outcome;
        }
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(seeded) = self.tracker.flow_frame(
            idx,
            survivors,
            &map,
            current_image.size(),
            min_tracks,
            &self.camera,
        ) else {
            return FlowOnly::Unavailable;
        };
        let n_seeded = seeded.len();
        let result = self.tracker.estimate_flow_only(
            flow_input(
                self.tracker.flow_stand_in(),
                estimation,
                self.state.current_keyframe_idx,
            ),
            seeded,
            &map,
            &self.camera,
            &mut self.tracking_timings,
        );
        let secondary = match &result {
            Ok(estimate) if self.debug && self.tracker.flow_stand_in().is_rig() => {
                let threshold_px = self
                    .tracker
                    .map_projection_config()
                    .pnp
                    .final_reproj_threshold_px;
                secondary_inliers(
                    self.tracker.flow_stand_in(),
                    &estimate.matches,
                    &map,
                    &estimate.pose,
                    threshold_px,
                )
            }
            _ => 0,
        };
        drop(map);
        let Ok(estimate) = result else {
            if self.debug {
                debug_line!(self, "[klt-first] frame={idx} refused seeded={n_seeded}");
            }
            return FlowOnly::Refused;
        };

        let evidence = self.flow_keyframe_evidence(
            self.tracker.flow_stand_in(),
            &estimate.pose,
            estimate.inliers,
            &estimate.matches,
        );
        let image = self.image_still_vote(self.tracker.flow_stand_in(), &estimate.matches);
        if self.keyframe_due(&evidence, image, timestamp_sec) {
            if self.debug {
                debug_line!(
                    self,
                    "[klt-first] frame={idx} keyframe due seeded={n_seeded} inliers={}",
                    estimate.inliers
                );
            }
            return FlowOnly::KeyframeDue(estimate.pose);
        }
        FlowOnly::Tracked(
            estimate,
            FlowFrame {
                n_seeded,
                secondary,
                analytic: false,
                seed_pixels: false,
            },
        )
    }

    /// [`Self::track_flow_only`] by the analytic flow pose
    /// (`FlowPose::AnalyticGn`); `None` when it falls back to RANSAC PnP. On
    /// `WindowedU8` the seeds are built from the tracks' stored positions,
    /// without the map lock.
    fn track_flow_analytic(
        &mut self,
        idx: usize,
        current_image: &Image<u8, 1>,
        survivors: &[FlowSurvivor],
        estimation: &Estimation,
        timestamp_sec: f64,
        (min_tracks, max_iter): (usize, usize),
    ) -> Option<FlowOnly> {
        let windowed = self.rig_flow.is_some();
        let seeded = match self.rig_flow.as_ref() {
            Some(rig_flow) => self
                .tracker
                .analytic_seeds(AnalyticSeedSource::Windowed(rig_flow), min_tracks)
                .is_some(),
            None => {
                let map = self
                    .map
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                self.tracker
                    .flow_frame(
                        idx,
                        survivors,
                        &map,
                        current_image.size(),
                        min_tracks,
                        &self.camera,
                    )
                    .and_then(|seeded| {
                        self.tracker.analytic_seeds(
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
            return Some(FlowOnly::Unavailable);
        }
        let n_seeded = self.tracker.flow_seeds().len();
        let started = Instant::now();
        let solved = self.tracker.estimate_flow_analytic(
            &estimation.candidate_pose,
            estimation.trusted_prediction,
            &self.camera,
            max_iter,
        );
        self.tracking_timings.flow_pose += started.elapsed();
        let (estimate, secondary) = match solved? {
            Ok(solved) => solved,
            Err(_) => {
                if self.debug {
                    debug_line!(self, "[klt-first] frame={idx} refused seeded={n_seeded}");
                }
                return Some(FlowOnly::Refused);
            }
        };
        // The matches of a windowed frame index the seeds, not a frame's
        // features, so its image does not vote: only a quiet IMU vouches,
        // inside a run the image already vouched for.
        let (evidence, image) = if windowed {
            (self.seeds_keyframe_evidence(idx, &estimate), None)
        } else {
            let stand_in = self.tracker.flow_stand_in();
            (
                self.flow_keyframe_evidence(
                    stand_in,
                    &estimate.pose,
                    estimate.inliers,
                    &estimate.matches,
                ),
                self.image_still_vote(stand_in, &estimate.matches),
            )
        };
        if self.keyframe_due(&evidence, image, timestamp_sec) {
            if self.debug {
                debug_line!(
                    self,
                    "[klt-first] frame={idx} keyframe due seeded={n_seeded} inliers={}",
                    estimate.inliers
                );
            }
            return Some(FlowOnly::KeyframeDue(estimate.pose));
        }
        let flow_frame = FlowFrame {
            n_seeded,
            secondary,
            analytic: true,
            seed_pixels: windowed,
        };
        Some(FlowOnly::Tracked(estimate, flow_frame))
    }

    /// Counts a frame tracked from flow alone.
    fn count_flow_frame(
        &mut self,
        idx: usize,
        n_seeded: usize,
        estimate: &Estimate,
        secondary: usize,
        analytic: bool,
    ) {
        self.flow_counters.flow_frames += 1;
        self.flow_counters.flow_seeds += n_seeded as u64;
        self.flow_counters.flow_inliers += estimate.inliers as u64;
        if self.debug && (self.flow.rig == FlowCameras::AllCameras || self.rig_flow.is_some()) {
            debug_line!(
                self,
                "[klt-first] frame={idx} tracked seeded={n_seeded} inliers={} secondary={secondary} analytic={}",
                estimate.inliers,
                u8::from(analytic),
            );
        }
    }

    /// Counts what a deferred frame's flow-only attempt gave; `flow_frames`
    /// counts the tracked ones where they are accepted.
    fn count_flow_decision(&mut self, flow_only: &FlowOnly) {
        let counter = match flow_only {
            FlowOnly::Unavailable => &mut self.flow_counters.flow_unavailable,
            FlowOnly::Refused => &mut self.flow_counters.flow_refused,
            FlowOnly::KeyframeDue(_) => &mut self.flow_counters.flow_keyframe_due,
            FlowOnly::Tracked(..) => return,
        };
        *counter += 1;
    }

    /// The `(max_level, max_iter)` of `flow.prediction` when this frame's
    /// pose comes from a trusted inertial prediction; a trusted IMU whose
    /// window held no samples falls back to the visual model, too weak a
    /// start for the shallow search. A lost frame is a coast whose error
    /// grows with the coast, so it keeps the full pyramid.
    fn predicted_flow_search(
        &self,
        trusted_prediction: bool,
        inertial_prediction: bool,
    ) -> Option<(usize, usize)> {
        self.klt_prediction.filter(|_| {
            trusted_prediction && inertial_prediction && self.state.lost_since_sec.is_none()
        })
    }

    /// The optical-flow survivors of the current frame, searched from the
    /// predicted pose with `search` levels and iterations when given.
    fn flow(
        &mut self,
        previous_image: Option<&Image<u8, 1>>,
        images: &[&Image<u8, 1>],
        candidate_pose: &Pose3d,
        search: Option<(usize, usize)>,
    ) -> Option<Vec<FlowSurvivor>> {
        if self.rig_flow.is_some() {
            return self.flow_windowed(candidate_pose, search.is_some());
        }
        if self.tracker.flows_rig() {
            return self.flow_cameras(previous_image, images, candidate_pose, search);
        }
        let current_image = images.first()?;
        let Some((max_level, max_iter)) = search else {
            return self.tracker.flow(
                previous_image,
                current_image,
                None,
                &mut self.tracking_timings,
            );
        };
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let guess = FlowGuess {
            map: &map,
            pose: candidate_pose,
            camera: &self.camera,
            max_level,
            max_iter,
            gyro_rotation: self.gyro_rotation,
        };
        self.tracker.flow(
            previous_image,
            current_image,
            Some(guess),
            &mut self.tracking_timings,
        )
    }

    /// [`Self::flow`] of every rig camera on the full-pyramid kernels, each
    /// from its own previous image.
    fn flow_cameras(
        &mut self,
        previous_image: Option<&Image<u8, 1>>,
        images: &[&Image<u8, 1>],
        candidate_pose: &Pose3d,
        prediction: Option<(usize, usize)>,
    ) -> Option<Vec<FlowSurvivor>> {
        let mut previous: Vec<&Image<u8, 1>> = Vec::with_capacity(images.len());
        previous.extend(previous_image);
        previous.extend(self.previous_secondary.iter());
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let guess = prediction.map(|(max_level, max_iter)| FlowGuess {
            map: &map,
            pose: candidate_pose,
            camera: &self.camera,
            max_level,
            max_iter,
            gyro_rotation: self.gyro_rotation,
        });
        self.tracker
            .flow_cameras(&previous, images, guess, &mut self.tracking_timings)
    }

    /// [`Self::flow`] on the `WindowedU8` shards, from the predicted pose
    /// when `predicted` (the shallow predicted search applies).
    fn flow_windowed(
        &mut self,
        candidate_pose: &Pose3d,
        predicted: bool,
    ) -> Option<Vec<FlowSurvivor>> {
        let rig_flow = self.rig_flow.as_mut()?;
        let frame_idx = self.next_frame_idx - 1;
        let input = FlowStepInput {
            frame_idx: frame_idx as u64,
            pose_world_to_primary: predicted.then_some(*candidate_pose),
            primary_rotation: self.gyro_rotation,
        };
        // Without tracks no step runs, and the output is the last frame's.
        let stepped = !self.tracker.tracks().is_empty();
        let survivors = self
            .tracker
            .flow_windowed(rig_flow, &input, &mut self.tracking_timings);
        if self.debug && stepped {
            let output = rig_flow.output();
            let counts = output.counts;
            for (shard, tracks) in output
                .shard_tracks
                .iter()
                .take(rig_flow.threads())
                .enumerate()
            {
                self.debug_messages.push(format!(
                    "[flow] frame={frame_idx} shard={shard} tracks={tracks}"
                ));
            }
            self.debug_messages.push(format!(
                "[flow] frame={frame_idx} tried={} fb_rejects={} retries={} template_rebuilds={} refill={}",
                counts.tracks_tried,
                counts.fb_rejects,
                counts.retries,
                counts.template_rebuilds,
                output.spawned.len(),
            ));
        }
        survivors
    }

    /// What the keyframe policy is shown for `frame`: the parallax is taken
    /// against the last keyframe at `pose`, the pose the frame was tracked
    /// at, not at the frame's own (pre-tracking) pose.
    fn keyframe_evidence(
        &self,
        frame: &Frame,
        pose: &Pose3d,
        tracked_inliers: usize,
        matches: &[(usize, usize)],
    ) -> KeyframeEvidence {
        let map = self.map.lock().unwrap();
        let n_ref_map_points = self
            .state
            .current_keyframe_idx
            .and_then(|ki| map.get_keyframe(ki))
            .map(|kf| kf.num_associated_points())
            .unwrap_or(0);
        // Measured only when the policy reads it: it walks every match.
        let median_parallax_px = self
            .keyframe_policy
            .min_parallax_px
            .zip(self.state.last_keyframe_idx)
            .and_then(|(_, last)| {
                median_parallax_px(&map, last, frame, pose, matches, &self.camera)
            });
        drop(map);
        let evidence = KeyframeEvidence {
            curr_idx: frame.idx,
            last_keyframe_idx: self.state.last_keyframe_idx,
            tracked_inliers,
            n_ref_map_points,
            median_parallax_px,
            ..KeyframeEvidence::default()
        };
        self.with_orb_slam3_evidence(evidence, frame, Some(matches))
    }

    /// [`Self::keyframe_evidence`] for a flow frame: its inliers can only be
    /// landmarks its tracks follow, so they are compared with the tracks that
    /// followed one after the last ORB frame, not with the reference
    /// keyframe's landmarks.
    fn flow_keyframe_evidence(
        &self,
        frame: &Frame,
        pose: &Pose3d,
        tracked_inliers: usize,
        matches: &[(usize, usize)],
    ) -> KeyframeEvidence {
        KeyframeEvidence {
            n_ref_map_points: self.tracker.followed_baseline(),
            ..self.keyframe_evidence(frame, pose, tracked_inliers, matches)
        }
    }

    /// [`Self::flow_keyframe_evidence`] of an analytic `WindowedU8` flow
    /// frame, whose matches are `(map point, seed)` of the tracker's seeds.
    fn seeds_keyframe_evidence(&self, idx: usize, estimate: &Estimate) -> KeyframeEvidence {
        let seeds = self.tracker.flow_seeds();
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let primary_xy = |seed: usize| {
            let pixel = *seeds.undistorted.get(seed)?;
            (seeds.cameras.get(seed) == Some(&0) && pixel[0].is_finite() && pixel[1].is_finite())
                .then_some(pixel)
        };
        let median_parallax_px = self
            .keyframe_policy
            .min_parallax_px
            .zip(self.state.last_keyframe_idx)
            .and_then(|(_, last)| {
                median_parallax_px_with(
                    &map,
                    last,
                    &estimate.pose,
                    &estimate.matches,
                    &self.camera,
                    primary_xy,
                )
            });
        drop(map);
        let evidence = KeyframeEvidence {
            curr_idx: idx,
            last_keyframe_idx: self.state.last_keyframe_idx,
            tracked_inliers: estimate.inliers,
            n_ref_map_points: self.tracker.followed_baseline(),
            median_parallax_px,
            ..KeyframeEvidence::default()
        };
        self.with_orb_slam3_evidence(evidence, self.tracker.flow_stand_in(), None)
    }

    /// The policy's decision, or `max_interval_sec` elapsed since the last
    /// keyframe's timestamp; with `keyframes.stillness` set, judged by the
    /// still-device detector, `image` the frame's image vote.
    fn keyframe_due(
        &mut self,
        evidence: &KeyframeEvidence,
        image: Option<NoiseDisplacement>,
        timestamp_sec: f64,
    ) -> bool {
        let interval_elapsed = evidence
            .last_keyframe_idx
            .zip(self.inertial.last_keyframe_timestamp_sec)
            .is_some_and(|(last_idx, last_ts)| {
                self.keyframe_policy.interval_elapsed(
                    evidence.curr_idx.saturating_sub(last_idx),
                    timestamp_sec - last_ts,
                )
            });
        let evidence = &KeyframeEvidence {
            secs_since_last_kf: self
                .inertial
                .last_keyframe_timestamp_sec
                .map(|t| timestamp_sec - t),
            ..*evidence
        };
        let mut asks = self.keyframe_policy.asks(evidence);
        asks.bound |= interval_elapsed;
        if self.keyframe_policy.stillness.observes() {
            self.still_gated_decision(asks, evidence.curr_idx, image, timestamp_sec)
        } else {
            asks.any()
        }
    }

    /// Whether the IMU prediction is trusted enough to coast on.
    fn imu_confident(&self, timestamp_sec: f64) -> bool {
        self.imu_trust(timestamp_sec).trusted
    }

    /// The local-mapping job for the newest keyframe, tracked with
    /// `tracked_inliers` PnP inliers.
    fn keyframe_job(&self, imu_initialized: bool, tracked_inliers: usize) -> KeyframeJob {
        KeyframeJob {
            imu_initialized,
            imu_t_bc: self.rig.camera_to_body(),
            gravity_world: self.inertial.gravity_world,
            local_ba: LocalBaParams {
                newest_marginal: self.wants_newest_marginal(),
                ..self.local_ba
            },
            tracked_inliers,
            wheel_factors: self.wheel.as_ref().map_or_else(Vec::new, |wheel| {
                let window = self.local_ba.large().active_keyframes;
                wheel.recent_factors(self.local_ba.active_keyframes.max(window) + 1)
            }),
        }
    }

    /// Whether local BA reports the newest keyframe's marginal: the covariance
    /// trust and the innovation gate read it.
    fn wants_newest_marginal(&self) -> bool {
        matches!(
            self.tracking_config.imu_trust,
            ImuTrustMode::Covariance { .. }
        ) || (self.rig.imu.is_some() && self.pose_gate.innovation().is_some())
    }

    /// How far the inertial prediction at `timestamp_sec` can be trusted.
    fn imu_trust(&self, timestamp_sec: f64) -> ImuTrust {
        match self.tracking_config.imu_trust {
            ImuTrustMode::TimeSinceInit => ImuTrust::by_time(self.trusted_by_time(timestamp_sec)),
            ImuTrustMode::Covariance { search_sigmas } => {
                self.cached_covariance_trust(timestamp_sec, search_sigmas)
            }
        }
    }

    /// Whether the IMU has been initialized for `min_imu_confidence_sec`.
    fn trusted_by_time(&self, timestamp_sec: f64) -> bool {
        let min_confidence_sec = self.tracking_loss_grace.min_imu_confidence_sec;
        self.state.imu_initialized
            && self
                .state
                .imu_init_timestamp_sec
                .is_some_and(|t0| timestamp_sec - t0 >= min_confidence_sec)
    }

    /// Whether a lost frame tries relocalization: while the IMU is not
    /// trusted, or on every lost frame with `relocalization.while_lost`.
    fn relocalization_due(&self, timestamp_sec: f64) -> bool {
        !self.imu_confident(timestamp_sec) || self.relocalization.while_lost
    }

    /// Recovers the pose against the map from place-recognition candidates
    /// and resumes tracking from it. Needs the loop closer's vocabulary and
    /// keyframe database.
    fn relocalize(&mut self, frame: &Frame, timestamp_sec: f64) -> bool {
        self.relocalize_with(frame, timestamp_sec, false)
    }

    /// [`Self::relocalize`]; `lost` after a give-up, when a pose in an older
    /// segment of the map is adopted whatever the jump.
    fn relocalize_with(&mut self, frame: &Frame, timestamp_sec: f64, lost: bool) -> bool {
        const MAX_CANDIDATES: usize = 5;
        let Some(loop_closer) = self.loop_closer.as_ref() else {
            return false;
        };
        self.relocalization_counters.relocalization_attempts += 1;
        // A pose far from where the motion model put the camera belongs to a
        // part of the map that has drifted from here; adopting it would
        // teleport the trajectory.
        let predicted_position = self.state.pose_world_to_cam.camera_centre();
        let max_jump_m = self.relocalization.max_jump_m;
        let mut refused = Vec::new();
        // The own window would hold out the older segment a candidate comes
        // from; it is put back when nothing is found.
        self.tracker.set_window_start(None);
        let segments = &self.segments;
        let found = {
            let map = self.map.lock().unwrap();
            let candidates = loop_closer.relocalization_candidates(
                &frame.features.descriptors,
                &map,
                MAX_CANDIDATES,
            );
            self.relocalization_counters.relocalization_candidates += candidates.len() as u64;
            self.tracker
                .relocalize(frame, &candidates, &map, &self.camera, |found| {
                    let jump = (found.estimate.pose.camera_centre() - predicted_position).length();
                    let adopted = recovery::relocalization_adopted(
                        segments,
                        found.keyframe_idx,
                        jump,
                        max_jump_m,
                        lost,
                    );
                    if !adopted {
                        refused.push((found.keyframe_idx, jump));
                    }
                    adopted
                })
        };
        self.relocalization_counters.relocalization_refused_jump += refused.len() as u64;
        for (keyframe_idx, jump) in refused {
            debug_line!(
                self,
                "[reloc] frame={} refused kf={keyframe_idx} jump={jump:.2}m",
                frame.idx
            );
        }
        let Some(found) = found else {
            self.set_own_window(self.own_window);
            return false;
        };
        debug_line!(
            self,
            "[reloc] frame={} against kf={} inliers={}",
            frame.idx,
            found.keyframe_idx,
            found.estimate.inliers
        );
        self.adopt_relocalized_pose(found.estimate.pose, found.keyframe_idx, timestamp_sec, lost);
        self.estimator.last_relocalization_frame = Some(frame.idx);
        true
    }

    /// Resumes tracking at `pose`, relocalized against `keyframe_idx` at
    /// `timestamp_sec`. The world did not move, but the jump to `pose` is no
    /// speed. `lost` after a give-up: the next keyframe joins `keyframe_idx`.
    fn adopt_relocalized_pose(
        &mut self,
        pose: Pose3d,
        keyframe_idx: usize,
        timestamp_sec: f64,
        lost: bool,
    ) {
        self.relocalization_counters.relocalizations_adopted += 1;
        // A relocalized segment tracks against the map it was found in.
        self.set_own_window(None);
        // While lost the inertial state is kept, so the camera keeps its
        // camera-frame velocity across the jump.
        if self.relocalization.while_lost || lost {
            self.state.velocity_world = recovery::velocity_across_jump(
                &self.state.pose_world_to_cam,
                &pose,
                self.state.velocity_world,
            );
            let turn_rad = SO3F64::from_matrix(
                &(pose.rotation * self.state.pose_world_to_cam.rotation.transpose()),
            )
            .log()
            .length();
            let jump = if lost {
                let jump_m =
                    (pose.camera_centre() - self.state.pose_world_to_cam.camera_centre()).length();
                KeyframeGap::Relocalized {
                    found_kf: keyframe_idx,
                    sigma_m: jump_m.max(self.relocalization.max_jump_m),
                    sigma_rad: turn_rad,
                }
            } else {
                KeyframeGap::Reseeded {
                    sigma_m: self.relocalization.max_jump_m,
                    sigma_rad: turn_rad,
                }
            };
            self.state.relocalization_jump = Some(match (self.state.relocalization_jump, jump) {
                (None, _) => jump,
                // The pose is now measured against `keyframe_idx`, not the
                // kept relocalization's keyframe.
                (
                    Some(KeyframeGap::Relocalized {
                        sigma_m, sigma_rad, ..
                    }),
                    KeyframeGap::Reseeded {
                        sigma_m: m,
                        sigma_rad: r,
                    },
                ) => KeyframeGap::Relocalized {
                    found_kf: keyframe_idx,
                    sigma_m: sigma_m.max(m),
                    sigma_rad: sigma_rad.max(r),
                },
                (Some(kept), _) => kept.followed_by(jump),
            });
        }
        self.runaway.clear();
        // The force was rotated by the attitude before the jump.
        if self.recovery.keep_inertial {
            self.tilt.clear();
        }
        self.state.pose_world_to_cam = pose;
        self.state.current_keyframe_idx = Some(keyframe_idx);
        self.state.velocity = None;
        self.estimator.last_relocalization_sec = Some(timestamp_sec);
        self.estimator.frame_prior = None;
        self.estimator.anchor_next_frame = false;
    }

    /// Whether to extend the map from this frame while coasting on the IMU:
    /// the policy says the last keyframe is old enough. A stereo keyframe
    /// creates landmarks from its depth; a monocular one through triangulation
    /// against its neighbours at the inertial poses.
    fn keyframe_due_while_lost(&self, timestamp_sec: f64) -> bool {
        [
            self.inertial.last_keyframe_timestamp_sec,
            self.state.last_anchor_timestamp_sec,
        ]
        .into_iter()
        .flatten()
        .reduce(f64::max)
        .is_some_and(|t| self.tracking_loss_grace.keyframe_due(timestamp_sec - t))
    }

    fn try_insert_keyframe(
        &mut self,
        frame: &Frame,
        pose: &Pose3d,
        timestamp_sec: f64,
        tracked_inliers: usize,
        tracked: TrackedMatches<'_>,
    ) -> bool {
        let evidence = self.keyframe_evidence(frame, pose, tracked_inliers, tracked.linked);
        let image = self.image_still_vote(frame, tracked.linked);
        if !self.keyframe_due(&evidence, image, timestamp_sec) {
            return false;
        }
        self.insert_tracked_keyframe(
            frame,
            timestamp_sec,
            tracked_inliers,
            tracked,
            KeyframeRole::Tracked,
        )
    }

    /// Publishes `frame` as a keyframe at the current tracking pose and runs
    /// the mapping work it earns; `tracked_inliers` is the frame's PnP
    /// inliers, 0 when not tracked.
    fn insert_keyframe(
        &mut self,
        frame: &Frame,
        timestamp_sec: f64,
        tracked_inliers: usize,
        matches: &[(usize, usize)],
    ) -> bool {
        let tracked = TrackedMatches {
            linked: matches,
            withheld: &[],
        };
        self.insert_tracked_keyframe(
            frame,
            timestamp_sec,
            tracked_inliers,
            tracked,
            KeyframeRole::Tracked,
        )
    }

    /// Publishes `frame` as an anchor at the current (coasted) pose
    /// ([`KeyframesWhileLost::Anchor`]): it earns growth only.
    fn insert_anchor(&mut self, frame: &Frame, timestamp_sec: f64) -> bool {
        let tracked = TrackedMatches {
            linked: &[],
            withheld: &[],
        };
        self.insert_tracked_keyframe(frame, timestamp_sec, 0, tracked, KeyframeRole::Anchor)
    }

    /// [`Self::insert_keyframe`], with withheld matches whose features the
    /// keyframe claims without linking them; an anchor earns growth only.
    fn insert_tracked_keyframe(
        &mut self,
        frame: &Frame,
        timestamp_sec: f64,
        tracked_inliers: usize,
        tracked: TrackedMatches<'_>,
        role: KeyframeRole,
    ) -> bool {
        // Guard: reference KF must exist before we can triangulate.
        if let Some(ki) = self.state.current_keyframe_idx {
            let map = self.map.lock().unwrap();
            if map.get_keyframe(ki).is_none() {
                return false;
            }
        } else {
            return false;
        }

        let mut curr_kf = Keyframe::from_frame(Frame {
            pose_world_to_cam: self.state.pose_world_to_cam,
            ..frame.clone()
        });
        let anchor = role == KeyframeRole::Anchor;
        curr_kf.anchor = anchor;
        // Seed the new keyframe with the IMU-propagated velocity and current bias
        // estimate so that VI-BA starts from a reasonable linearisation point rather
        // than zero, which would produce huge residuals on the newest IMU edge.
        if self.state.imu_initialized {
            curr_kf.velocity_world = self.state.velocity_world;
            curr_kf.imu_bias = self.inertial.bias;
        }
        let imu_initialized = self.state.imu_initialized;
        let is_stereo = curr_kf.frame.is_stereo();

        // Neighbours are captured BEFORE publication: growing against a list
        // that already contains the current keyframe would triangulate it
        // against itself and drop the oldest real neighbour. Selection policy
        // belongs to mapping.
        let growth_plan = {
            let map = self.map.lock().unwrap();
            match self.own_window {
                Some(window) => keyframe_mapping::prepare_seeded_window_growth(
                    &map,
                    frame.idx,
                    self.growth_neighbours,
                    window.start_kf,
                ),
                None => keyframe_mapping::prepare_keyframe_growth(
                    &map,
                    frame.idx,
                    self.growth_neighbours,
                ),
            }
        };

        // An edge across a relocalization jump would hold the jump rigid: this
        // keyframe starts the next edge instead. An anchor gets none.
        let chained_from = self
            .state
            .relocalization_jump
            .is_none()
            .then_some(self.state.last_keyframe_idx)
            .flatten();
        let imu_edge = match (
            self.state.last_keyframe_idx,
            self.inertial.last_keyframe_timestamp_sec,
        ) {
            _ if anchor || self.state.relocalization_jump.is_some() => None,
            (Some(prev_kf_idx), Some(prev_ts)) => self.inertial.keyframe_edge(
                self.rig.imu_noise(),
                prev_kf_idx,
                frame.idx,
                prev_ts,
                timestamp_sec,
            ),
            _ => None,
        };
        let KeyframeInsertion {
            insertion,
            close_points: n_close,
        } = keyframe_mapping::keyframe_insertion(
            curr_kf,
            tracked,
            self.stereo_close_depth,
            &self.camera,
            imu_edge,
        );

        let published = self.map.lock().unwrap().apply_insertion(insertion);
        if let Err(error) = published {
            // Nothing was written, so no tracker or IMU reference may advance to
            // a keyframe the map does not hold.
            debug_line!(
                self,
                "[kf] frame={} publication rejected: {error}",
                frame.idx
            );
            return false;
        }
        // An anchor leaves the wheel interval open, as it leaves the IMU edge
        // to the next tracked keyframe.
        if !anchor {
            self.chain_wheel_keyframe(chained_from, frame.idx, timestamp_sec);
        }
        if self.stereo_close_depth.is_some() && is_stereo {
            debug_line!(
                self,
                "[kf_stereo] frame={} close_points={}",
                frame.idx,
                n_close
            );
        }

        self.state.current_keyframe_idx = Some(frame.idx);
        self.count_own_window_keyframe();
        if anchor {
            // The IMU chain, its sample buffer, the next keyframe's edge and a
            // pending relocalization jump stay with the last tracked keyframe.
            self.state.last_anchor_timestamp_sec = Some(timestamp_sec);
            self.grow_keyframe(frame.idx, growth_plan);
            self.refresh_track_positions();
            return true;
        }
        self.inertial.last_keyframe_timestamp_sec = Some(timestamp_sec);
        if let Some(gap) = self.state.relocalization_jump.take() {
            if let Some(session) = self.session.as_mut() {
                session.break_chain(frame.idx);
            }
            // The rejoin is recorded here, not at the relocalized frame: a loss
            // before this keyframe leaves the just-lost segment the latest.
            if let KeyframeGap::Relocalized { found_kf, .. } = gap {
                let found = self.segments.of(found_kf);
                if found != self.segments.latest() {
                    self.segments.resume(frame.idx, found);
                }
                if let Some(session) = self.session.as_mut() {
                    session.rejoin(frame.idx, found_kf);
                }
            }
            self.note_graph_gap(frame.idx, gap);
        }

        self.state.last_keyframe_idx = Some(frame.idx);
        if self.flow.adopt_landmarks
            && let Some(rig_flow) = self.rig_flow.as_mut()
            && let Err(error) = rig_flow.keep_keyframe()
            && self.debug
        {
            debug_line!(
                self,
                "[flow] frame={} keyframe frames not kept: {error}",
                frame.idx
            );
        }

        // Optional mapping work the accepted keyframe earns: grow against the
        // captured neighbours, then forward SearchInNeighbors / Fuse, before
        // local BA so BA sees the extra constraints. Mapping owns the sequence
        // and its lock boundaries; the messages stay here.
        self.grow_keyframe(frame.idx, growth_plan);

        // Refinement can rotate/scale the world and update gravity. Do it before
        // constructing the BA request so the job and its future snapshot agree.
        if imu_initialized {
            self.refine_inertial_init(timestamp_sec);
        }

        if !self
            .local_mapping
            .submit(self.keyframe_job(imu_initialized, tracked_inliers))
        {
            self.dbg("[local_mapping] worker is unavailable".into());
        }
        // Synchronous mode has a completed correction available immediately;
        // asynchronous mode will deliver it at a later frame boundary.
        self.apply_local_mapping_results();

        self.register_place_recognition(frame.idx);
        // Growth, fusion and an inertial refinement moved landmarks; an
        // asynchronous result refreshes when it arrives.
        self.refresh_track_positions();

        true
    }

    /// Grows keyframe `frame_idx` under `plan`: queued to the mapping worker
    /// under [`KeyframeGrowth::Mapping`], else, or when the queue is full or
    /// the worker has stopped, here.
    fn grow_keyframe(&mut self, frame_idx: usize, mut plan: KeyframeGrowthPlan) {
        if self.keyframe_growth == KeyframeGrowth::Mapping {
            let job = GrowthJob {
                plan,
                match_config: self.two_view_init_config.match_config,
                triangulation_config: self.two_view_init_config.triangulation_config.clone(),
                min_baseline_ratio: self.growth_min_baseline_ratio,
            };
            let submission = self.local_mapping.submit_growth(job);
            self.growth_queue.record(&submission);
            plan = match submission {
                GrowthSubmission::Accepted { .. } => {
                    // Synchronous mapping has grown it already, in the inline order.
                    self.apply_growth_results();
                    return;
                }
                GrowthSubmission::Full(job) => job.plan,
                GrowthSubmission::Stopped(job) => {
                    // A fault, not solver chatter: always reported. Queued
                    // growth would never come back and adoption would wait
                    // for it for the rest of the run.
                    eprintln!(
                        "kornia-slam: local-mapping worker stopped; keyframe growth runs on the tracking thread"
                    );
                    self.keyframe_growth = KeyframeGrowth::Tracking;
                    job.plan
                }
            };
            self.growth_done_through = self.growth_done_through.max(Some(frame_idx));
        }
        let growth = keyframe_mapping::grow_keyframe(
            &self.map,
            plan,
            &self.camera,
            &self.two_view_init_config.match_config,
            &self.two_view_init_config.triangulation_config,
            self.growth_min_baseline_ratio,
        );
        self.report_growth(frame_idx, &growth);
    }

    /// Waits for the queued keyframe growth and reports it.
    fn flush_growth(&mut self) {
        if self.keyframe_growth == KeyframeGrowth::Mapping {
            self.local_mapping.wait_for_growth();
            self.apply_growth_results();
        }
    }

    /// Reports the queued growth that has finished. Growth moves no landmark,
    /// so the tracks' positions stay valid.
    fn apply_growth_results(&mut self) {
        if self.keyframe_growth == KeyframeGrowth::Tracking {
            return;
        }
        for outcome in self.local_mapping.drain_growth() {
            self.growth_queue
                .note_lag(self.next_frame_idx.saturating_sub(outcome.keyframe_idx + 1));
            self.growth_done_through = self.growth_done_through.max(Some(outcome.keyframe_idx));
            self.report_growth(outcome.keyframe_idx, &outcome.result);
        }
    }

    fn report_growth(&mut self, frame_idx: usize, growth: &KeyframeGrowthResult) {
        if !self.debug {
            return;
        }
        for failure in &growth.pair_failures {
            debug_line!(
                self,
                "[kf] frame={frame_idx} pair growth against {} rejected: {}",
                failure.neighbor_keyframe_idx,
                failure.error
            );
        }
        debug_line!(
            self,
            "[kf] frame={frame_idx} grown={} from {} neighbor kfs",
            growth.landmarks_added,
            growth.neighbor_count
        );
        debug_line!(
            self,
            "[fuse] frame={frame_idx} fused={}",
            growth.observations_added
        );
        for error in &growth.fusion_failures {
            debug_line!(self, "[fuse] frame={frame_idx} link refused: {error}");
        }
    }

    /// VIBA1/VIBA2: progressive re-solves with relaxed priors over the same
    /// (now-growing) window VIBA0 used, mirroring LocalMapping.cc:200-228.
    /// Tracking already runs on VIBA0's result, so a rejection here only means
    /// that stage never runs, not a tracking failure.
    fn refine_inertial_init(&mut self, timestamp_sec: f64) {
        let (Some(start_idx), Some(refinement)) = (
            self.inertial.schedule.start_kf_idx(),
            self.inertial.schedule.due_refinement(timestamp_sec),
        ) else {
            return;
        };
        let stage = refinement.name();

        // Drop the solve's map lock before applying its result with a new lock.
        let init_result = self.inertial.initializer.try_initialize(
            &self.map.lock().unwrap(),
            self.rig.camera_to_body(),
            self.inertial.bias,
            start_idx,
            refinement.prior_g(),
            refinement.prior_a(),
            true,
        );
        match init_result {
            Some(init) => {
                let applied = self.apply_inertial_initialization(init, start_idx);
                match applied {
                    Ok(AppliedInitialization {
                        scale,
                        gyro_bias: bg,
                        ..
                    }) => {
                        self.inertial.schedule.accept(refinement);
                        debug_line!(
                            self,
                            "[imu_init] {stage} accepted: scale_correction={scale:.4} gyro_bias=({:.4},{:.4},{:.4})",
                            bg.x,
                            bg.y,
                            bg.z
                        );
                    }
                    Err(error) => {
                        debug_line!(self, "[imu_init] {stage} alignment refused: {error}");
                    }
                }
            }
            None => {
                debug_line!(
                    self,
                    "[imu_init] {stage} rejected: solve failed or invalid scale"
                );
            }
        }

        self.inertial.schedule.complete(refinement);
    }

    /// Offers a freshly inserted keyframe to loop closing, when enabled, and
    /// applies whatever the closer reports back.
    fn loop_closing_context(&self) -> LoopClosingContext {
        LoopClosingContext {
            pose_world_to_cam: self.state.pose_world_to_cam,
            velocity_world: self.state.velocity_world,
            current_keyframe_idx: self.state.current_keyframe_idx,
            loss_anchor_kf: self.state.loss_anchor_kf,
            imu_initialized: self.state.imu_initialized,
            gravity_world: self.inertial.gravity_world,
        }
    }

    fn register_place_recognition(&mut self, kf_idx: usize) {
        let context = self.loop_closing_context();
        let Some(loop_closer) = self.loop_closer.as_mut() else {
            return;
        };
        let started = Instant::now();
        let outcome = {
            let mut map = self.map.lock().unwrap();
            loop_closer.on_keyframe(&mut map, &self.camera, kf_idx, context)
        };
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        if let Some(message) = &outcome.debug_message {
            self.dbg(message.clone());
        }
        if !outcome.events.is_empty() || outcome.queued {
            debug_line!(
                self,
                "[loop-time] kf={kf_idx} on_keyframe_ms={elapsed_ms:.1} {}",
                format_loop_timing(&outcome)
            );
        }
        self.adopt_loop_outcome(outcome);
    }

    /// Writes back a background loop solve that has finished, at the frame
    /// boundary, and submits the loops accepted meanwhile. Runs after local
    /// mapping's results, under the publication gate.
    fn apply_loop_closing_results(&mut self) {
        let context = self.loop_closing_context();
        let Some(loop_closer) = self
            .loop_closer
            .as_mut()
            .filter(|closer| closer.runs_in_background())
        else {
            return;
        };
        let outcome = {
            let mut map = self.map.lock().unwrap();
            loop_closer.on_frame(&mut map, &self.camera, context)
        };
        if let Some(latency) = outcome.written_back {
            debug_line!(
                self,
                "[loop-apply] frame={} applied={} latency_ms={:.1} {}",
                self.next_frame_idx.saturating_sub(1),
                outcome.pgo_applied,
                latency.as_secs_f64() * 1000.0,
                format_loop_timing(&outcome)
            );
        }
        self.adopt_loop_outcome(outcome);
    }

    /// Takes a loop closer's report into the tracking state: the corrected
    /// pose and velocity, a fresh start for optical flow and local BA after a
    /// correction, and the events.
    fn adopt_loop_outcome(&mut self, outcome: LoopClosingOutcome) {
        for message in outcome.gate_messages {
            self.dbg(message);
        }
        for &(before, after) in &outcome.loss_anchor_corrections {
            self.state.correct_pose_before_loss(before, after, 1.0);
        }
        if let Some((corrected_tracking_pose, corrected_velocity)) = outcome.tracking_correction {
            // The corrected centre is no speed, whether or not the epoch moved with it.
            self.runaway.clear();
            self.state.pose_world_to_cam = corrected_tracking_pose;
            self.state.velocity_world = corrected_velocity;
            self.refresh_track_positions();
        }
        if outcome.pgo_applied {
            self.tracker.reset_tracks();
            if self.state.imu_initialized {
                if !self.local_mapping.submit(self.keyframe_job(true, 0)) {
                    self.dbg("[local_mapping] worker is unavailable after PGO".into());
                }
                self.apply_local_mapping_results();
            }
        }
        self.loop_closure_events.extend(outcome.events);
    }
}

/// A bridged re-seed's gap over `gap_sec`: the one-sigma bounds of the
/// preintegrated position and rotation blocks (navigation order rot, vel, pos),
/// largest axis. Each adds what the covariance leaves out: the position, the
/// anchor velocity error over the gap and half the accel bias error over its
/// square; the rotation, the gyro bias error over the gap.
fn bridge_gap(
    covariance: &Mat9F64,
    gap_sec: f64,
    accel_bias_sigma: f64,
    gyro_bias_sigma: f64,
) -> KeyframeGap {
    let sigma = |base: usize| {
        covariance
            .fixed_view::<3, 3>(base, base)
            .into_owned()
            .symmetric_eigenvalues()
            .max()
            .max(0.0)
            .sqrt()
    };
    let anchor_m =
        recovery::BRIDGE_VELOCITY_SIGMA_MPS * gap_sec + 0.5 * accel_bias_sigma * gap_sec * gap_sec;
    KeyframeGap::Reseeded {
        sigma_m: sigma(6) + anchor_m,
        sigma_rad: sigma(0) + gyro_bias_sigma * gap_sec,
    }
}

/// The `[loop-time]` and `[loop-apply]` fields of one loop-closure outcome.
fn format_loop_timing(outcome: &LoopClosingOutcome) -> String {
    let t: &LoopTiming = &outcome.timing;
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    format!(
        "graph_edges={} iterations={} capped={} detect_ms={:.1} verify_ms={:.1} solve_ms={:.1} \
         writeback_ms={:.1} fuse_ms={:.1} fuse_capture_ms={:.1} fuse_plan_ms={:.1} \
         fusion_ops={} fusion_stale={}",
        t.graph_edges,
        t.iterations,
        outcome.pgo_capped,
        ms(t.detect),
        ms(t.verify),
        ms(t.solve),
        ms(t.writeback),
        ms(t.fuse),
        ms(t.fuse_capture),
        ms(t.fuse_plan),
        t.fusion_ops,
        t.fusion_stale,
    )
}

/// Low-match two-view rejections a monocular bootstrap reference survives.
const MAX_LOW_MATCH_REJECTIONS: usize = 10;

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

/// The `WindowedU8` flow knobs of `settings`; without a prediction search LK
/// runs kornia-imgproc's default pyramid, as the full-pyramid kernels do.
fn rig_flow_settings(settings: &SystemSettings) -> RigFlowSettings {
    let flow = settings.flow;
    let default = kornia_imgproc::optical_flow_pyr_lk::PyrLKParams::default();
    let unpredicted = (default.max_level, default.max_iter);
    RigFlowSettings {
        threads: flow.threads,
        window: flow.window,
        predicted: settings.klt_prediction.unwrap_or(unpredicted),
        unpredicted,
        epsilon: default.epsilon,
        retry: flow.retry,
        forward_backward: flow.forward_backward,
        refill: flow.refill,
        gyro_guess: flow.gyro_guess,
        refill_cameras: RefillCameras::RoundRobin,
    }
}

/// The cameras flow tracks: every rig camera under `cameras: AllCameras`,
/// the primary otherwise.
fn rig_flow_cameras(
    rig: &SensorRig,
    frontend: &OrbFrontend,
    cameras: FlowCameras,
) -> Vec<RigFlowCamera> {
    match (cameras, frontend.rig_geometry()) {
        (FlowCameras::AllCameras, Some(geometry)) => geometry
            .views()
            .enumerate()
            .map(|(camera, view)| RigFlowCamera {
                camera: view.pinhole.clone(),
                camera_from_primary: (camera > 0).then_some(*view.camera_from_primary),
            })
            .collect(),
        _ => vec![RigFlowCamera {
            camera: rig.primary().pinhole(),
            camera_from_primary: None,
        }],
    }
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

fn format_imu_init_gate(
    start_idx: usize,
    first_idx: Option<usize>,
    last_idx: Option<usize>,
    keyframes: usize,
    min_keyframes: usize,
    imu_time: f64,
    min_time_sec: f64,
) -> String {
    format!(
        "[imu_init_gate] start_idx={start_idx} first_idx={first_idx:?} last_idx={last_idx:?} kfs={keyframes}/{min_keyframes} imu_time={imu_time:.2}/{min_time_sec:.1}s"
    )
}

#[cfg(test)]
mod tests;
