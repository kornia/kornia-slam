//! Declarative system configuration: the sensors the system consumes and the
//! pipeline it runs on them.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::inertial::still::RUN_CHUNK_SEC;
use crate::inertial::trust::ImuTrustMode;
use crate::initialization::two_view::TwoViewInitConfig;
use crate::loop_closure::{LoopClosingConfig, LoopGraphInformation, LoopGraphSettings};
use crate::mapping::ba::marginalization::BoundaryPrior;
use crate::mapping::ba::online_calibration::OnlineCalibrationConfig;
use crate::mapping::ba::outlier_erase::OutlierErase;
use crate::mapping::ba::stereo_depth_sigma::StereoDepthSigma;
use crate::mapping::ba::visual_information::VisualInformation;
use crate::mapping::ba::{LargeWindow, LocalBaParams};
use crate::mapping::map::LocalBaMerge;
use crate::mapping::{GrowthNeighbours, KeyframeGrowth, LocalMappingMode};
use crate::odometry::{OdometryImuNoise, VioPipeline};
pub use crate::tracking::flow_config::{ForwardBackward, GyroGuess, KltRetry, TrackRefill};
use crate::tracking::optical_flow::LkKernel;
use crate::tracking::pose_estimation::map_projection::{KeyframeObservations, MapProjectionConfig};
use crate::tracking::pose_gate::PoseGate;
use crate::tracking::relocalization::RelocalizationSolver;
use crate::tracking::{
    KeyframePolicy, KeyframeRules, KeyframesWhileLost, LocalMapRules, TrackingLossRecoveryPolicy,
};

use super::recovery::{BridgeBias, RecoveryConfig};
use super::stillness::{HEARTBEAT_SETTLED_SEC, HEARTBEAT_UNSETTLED_SEC};

/// Schema version of [`SystemConfig`] this crate reads and writes.
pub const SYSTEM_CONFIG_VERSION: u32 = 1;

/// Declarative definition of a SLAM system: the sensors it consumes and the
/// pipeline stages, optional branches and settings it runs.
///
/// This is the complete configuration of a [`SlamSystem`](crate::SlamSystem).
/// Settings that follow from the sensor rig, such as the loop-correction IMU
/// gate, are derived when the system is built.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct SystemConfig {
    pub version: u32,
    #[cfg_attr(feature = "serde", serde(default))]
    pub sensors: SensorSelection,
    #[cfg_attr(feature = "serde", serde(default))]
    pub pipeline: PipelineDefinition,
}

impl Default for SystemConfig {
    fn default() -> Self {
        Self {
            version: SYSTEM_CONFIG_VERSION,
            sensors: SensorSelection::default(),
            pipeline: PipelineDefinition::default(),
        }
    }
}

/// Sensors the pipeline consumes. The source supplies their data and calibration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct SensorSelection {
    pub cameras: CameraSelection,
    pub imu: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CameraSelection {
    #[default]
    Mono,
    /// A rectified pair; the right image only adds depth to left-image features.
    Stereo,
    /// Every camera of the source's multi-camera rig, each tracked with its
    /// own model and extrinsic (ORB-SLAM3's non-rectified stereo).
    Rig,
}

/// Graph family and its stage settings.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
// Built once per run; boxing `OrbSlam` would change every caller that
// constructs or matches it.
#[allow(clippy::large_enum_variant)]
pub enum PipelineDefinition {
    OrbSlam(OrbSlamPipeline),
    /// Sliding-window odometry on a rectified stereo pair, with the IMU when
    /// `sensors.imu` selects it, run by
    /// [`VioSystem`](crate::odometry::VioSystem): no map and no loop closing.
    Vio(VioPipeline),
}

impl PipelineDefinition {
    /// The OrbSlam settings, `None` for another pipeline.
    pub fn orb(&self) -> Option<&OrbSlamPipeline> {
        match self {
            Self::OrbSlam(orb) => Some(orb),
            Self::Vio(_) => None,
        }
    }

    /// The OrbSlam settings to edit, `None` for another pipeline.
    pub fn orb_mut(&mut self) -> Option<&mut OrbSlamPipeline> {
        match self {
            Self::OrbSlam(orb) => Some(orb),
            Self::Vio(_) => None,
        }
    }
}

impl Default for PipelineDefinition {
    fn default() -> Self {
        Self::OrbSlam(OrbSlamPipeline::default())
    }
}

/// Feature-based ORB path over a persistent map. Tracking and local mapping
/// are always present; loop closing is optional.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct OrbSlamPipeline {
    pub frontend: FrontendConfig,
    pub flow: FlowConfig,
    pub keyframes: KeyframePolicy,
    pub mapping: MappingConfig,
    pub loop_closing: LoopClosingMode,
    pub tracking_loss: TrackingLossConfig,
    pub tracking: TrackingConfig,
    /// Algorithm tuning, set from Rust only: configuration files always use the
    /// defaults.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub tuning: OrbTuning,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontendConfig {
    Orb(OrbFrontendConfig),
}

impl Default for FrontendConfig {
    fn default() -> Self {
        Self::Orb(OrbFrontendConfig::default())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct OrbFrontendConfig {
    /// Keypoints extracted per image, within [`OrbFrontendConfig::N_KEYPOINTS_RANGE`].
    pub n_keypoints: usize,
    /// Stereo keypoints closer than this are back-projected directly into map
    /// points at each keyframe. Unused without stereo cameras.
    pub stereo_close_depth: StereoCloseDepth,
}

/// Optical flow. It runs on every frame and seeds ORB with its survivors;
/// `first` decides whether it also replaces ORB between keyframes, so the
/// other knobs act with `first: Off` too.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct FlowConfig {
    pub first: KltFirst,
    /// The search when the inertial prediction is trusted.
    pub prediction: KltPrediction,
    pub gyro_guess: GyroGuess,
    pub cameras: FlowCameras,
    /// Tracks start from the landmarks each new keyframe creates.
    pub adopt_landmarks: bool,
    pub kernel: FlowKernel,
}

/// LK window side of kornia-imgproc's f32 kernel, and the default of the
/// fixed-point ones (OpenCV's and VINS-Fusion's).
pub const KLT_WINDOW: usize = 21;

/// The pyramidal LK implementation flow runs on, with the knobs only it reads.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FlowKernel {
    /// kornia-imgproc's f32 LK, window [`KLT_WINDOW`].
    #[default]
    F32,
    /// OpenCV's scheme: u8 pyramid, i16 Scharr, Q14 fixed-point windows.
    FixedPointU8(FixedPointFlow),
    /// Window-only fixed-point LK on cached per-track templates.
    WindowedU8(WindowedFlow),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct FixedPointFlow {
    /// LK window side, odd.
    pub window: usize,
}

impl Default for FixedPointFlow {
    fn default() -> Self {
        Self { window: KLT_WINDOW }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct WindowedFlow {
    /// LK window side, odd.
    pub window: usize,
    /// Threads the flow step runs on, the tracking thread included: 1, the
    /// rig's camera count, or one more.
    pub threads: usize,
    /// A second, coarser search for the tracks that failed at the first.
    pub retry: KltRetry,
    pub forward_backward: ForwardBackward,
    pub refill: TrackRefill,
}

impl Default for WindowedFlow {
    fn default() -> Self {
        Self {
            window: KLT_WINDOW,
            threads: 1,
            retry: KltRetry::default(),
            forward_backward: ForwardBackward::default(),
            refill: TrackRefill::default(),
        }
    }
}

impl FlowKernel {
    /// The runtime kernel.
    pub fn lk(self) -> LkKernel {
        match self {
            Self::F32 => LkKernel::F32,
            Self::FixedPointU8(_) => LkKernel::FixedPointU8,
            Self::WindowedU8(_) => LkKernel::WindowedU8,
        }
    }

    pub fn window(self) -> usize {
        match self {
            Self::F32 => KLT_WINDOW,
            Self::FixedPointU8(kernel) => kernel.window,
            Self::WindowedU8(kernel) => kernel.window,
        }
    }

    /// The `WindowedU8` knobs, `None` on the other kernels.
    pub fn windowed(self) -> Option<WindowedFlow> {
        match self {
            Self::WindowedU8(kernel) => Some(kernel),
            Self::F32 | Self::FixedPointU8(_) => None,
        }
    }

    /// What every kernel but `WindowedU8` runs with.
    fn windowed_or_off(self) -> WindowedFlow {
        self.windowed().unwrap_or(WindowedFlow {
            window: self.window(),
            ..WindowedFlow::default()
        })
    }

    pub fn threads(self) -> usize {
        self.windowed_or_off().threads
    }

    pub fn retry(self) -> KltRetry {
        self.windowed_or_off().retry
    }

    pub fn forward_backward(self) -> ForwardBackward {
        self.windowed_or_off().forward_backward
    }

    pub fn refill(self) -> TrackRefill {
        self.windowed_or_off().refill
    }
}

/// Most flow threads a frontend runs, the tracking thread included.
pub const MAX_FLOW_THREADS: usize = 4;

/// Largest LK window side: three times OpenCV's and VINS-Fusion's 21. The
/// fixed-point pyramid pads every level by the window, so an unbounded one
/// allocates without bound.
pub const MAX_KLT_WINDOW: usize = 63;

/// Which rig cameras optical flow tracks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FlowCameras {
    /// The primary camera; a multi-camera rig extracts ORB on every frame.
    #[default]
    PrimaryOnly,
    /// Every rig camera, so a flow-only rig frame keeps each camera's rays;
    /// needs `sensors.cameras: Rig`.
    AllCameras,
}

/// Pose of a frame tracked from flow alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FlowPose {
    /// Epipolar filter, then RANSAC PnP.
    #[default]
    RansacPnp,
    /// Gauss-Newton from the prediction, no RANSAC; RANSAC PnP below
    /// `min_inliers`. On `WindowedU8` it reads the tracks' stored landmark
    /// positions, not the map.
    AnalyticGn { max_iter: usize },
}

impl OrbFrontendConfig {
    /// Accepted keypoint budgets. Large fisheye images need about 3000 to bootstrap.
    pub const N_KEYPOINTS_RANGE: std::ops::RangeInclusive<usize> = 100..=10_000;
}

impl Default for OrbFrontendConfig {
    fn default() -> Self {
        Self {
            n_keypoints: 1000,
            stereo_close_depth: StereoCloseDepth::default(),
        }
    }
}

/// Optical-flow-first tracking: a frame is tracked from its flow survivors
/// alone, without ORB, unless a keyframe is due, the flow-only pose is
/// refused, or fewer than `min_tracks` survivors carry a map point.
/// A multi-camera rig extracts ORB on every frame unless `cameras` is
/// `AllCameras`; a raw fisheye primary does regardless.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KltFirst {
    /// ORB on every frame.
    #[default]
    Off,
    Enabled(FlowOnlyFrames),
}

/// When a frame is tracked from flow alone, and how it gets its pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct FlowOnlyFrames {
    pub min_tracks: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub pose: FlowPose,
}

impl KltFirst {
    /// The survivor floor, or `None` when off.
    pub fn min_tracks(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::Enabled(frames) => Some(frames.min_tracks),
        }
    }

    /// The flow-only pose; `RansacPnp` when off, where no frame reads it.
    pub fn pose(self) -> FlowPose {
        match self {
            Self::Off => FlowPose::default(),
            Self::Enabled(frames) => frames.pose,
        }
    }
}

/// Optical flow from a trusted inertial prediction: each track starts at
/// its map point projected at the predicted pose, and LK searches pyramid
/// levels `0..=max_level` with `max_iter` iterations each instead of the
/// full pyramid. Raw fisheye primaries keep the full search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KltPrediction {
    #[default]
    Disabled,
    Enabled {
        max_level: usize,
        max_iter: usize,
    },
}

impl KltPrediction {
    /// `(max_level, max_iter)`, or `None` when disabled.
    pub fn search(self) -> Option<(usize, usize)> {
        match self {
            Self::Disabled => None,
            Self::Enabled {
                max_level,
                max_iter,
            } => Some((max_level, max_iter)),
        }
    }
}

/// Near/far depth threshold for stereo keypoints (ORB-SLAM3's `ThDepth`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StereoCloseDepth {
    /// A multiple of the stereo baseline; ORB-SLAM3 uses about 35 for EuRoC.
    Baselines(f64),
    Metres(f64),
    /// No direct back-projection; stereo points only enter by triangulation.
    Disabled,
}

impl Default for StereoCloseDepth {
    fn default() -> Self {
        Self::Baselines(35.0)
    }
}

impl StereoCloseDepth {
    /// Threshold in metres for a rig with the given stereo baseline.
    pub fn metres(self, baseline_m: f64) -> Option<f64> {
        match self {
            Self::Baselines(baselines) => Some(baselines * baseline_m),
            Self::Metres(metres) => Some(metres),
            Self::Disabled => None,
        }
    }
}

/// What the system does while tracking is lost.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct TrackingLossConfig {
    /// How long tracking coasts before the map is reset.
    pub grace: TrackingLossRecoveryPolicy,
    /// What a keyframe inserted while coasting is to the map.
    pub keyframes_while_lost: KeyframesWhileLost,
    /// How the map is re-seeded after a give-up.
    pub reseed: RecoveryConfig,
    /// Whether a tracked pose that disagrees with the inertial prediction is
    /// rejected; a reject coasts, as any other.
    pub pose_gate: PoseGate,
    pub relocalization: LostRelocalization,
}

/// When relocalization runs while tracking is lost, and how.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct LostRelocalization {
    /// Relocalize on every lost frame, also while the IMU is trusted;
    /// otherwise only while it is not. Needs loop closing's vocabulary.
    pub while_lost: bool,
    pub solver: RelocalizationSolver,
    /// Farthest a relocalized pose may lie from the coasted one, metres.
    pub max_jump_m: f64,
}

impl Default for LostRelocalization {
    fn default() -> Self {
        Self {
            while_lost: false,
            solver: RelocalizationSolver::PrimaryEpnp,
            max_jump_m: 0.5,
        }
    }
}

/// Per-frame tracking estimators. The defaults are the behaviour before these
/// settings existed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct TrackingConfig {
    pub pose_inertial: PoseInertial,
    /// How far the inertial prediction is trusted.
    pub imu_trust: ImuTrustMode,
    /// The inlier count a pose-inertial solve must keep for its frame to track.
    pub pose_inertial_min_inliers: PoseInertialMinInliers,
    /// How tracking picks its local keyframes and reference.
    pub local_map: LocalMapRules,
    /// The velocity a frame's prediction starts from.
    pub frame_velocity: FrameVelocity,
    /// What follows a local-BA write-back under `pose_inertial: Off`.
    pub snapback_fix: SnapbackFix,
}

/// What follows a local-BA write-back that moved the reference keyframe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SnapbackFix {
    /// Nothing: the next frame is tracked as any other.
    #[default]
    Off,
    /// On the first frame after a write-back, a `LastKeyframe` pose-inertial
    /// solve anchored at the corrected keyframe (`Tracking.cc:2982-2991`).
    /// Needs an IMU and `pose_inertial: Off`.
    AnchorNextFrame,
}

/// The velocity a frame's prediction starts from when the reference is the
/// last keyframe. Read only with [`PoseInertial::Off`]; the pose-inertial
/// modes carry their own frame state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrameVelocity {
    /// The keyframe's velocity, at the keyframe's timestamp, every frame.
    #[default]
    KeyframeVelocity,
    /// The keyframe's velocity propagated on the IMU over `[t_kf, t_prev]`
    /// with the keyframe's bias, so a one-frame prediction from the previous
    /// frame starts at that frame's velocity (ORB-SLAM3 `Tracking.cc:1746-1758`).
    /// Needs an IMU.
    PropagatedFromKeyframe,
}

/// A pose-inertial solve per frame (the idea of PR #195, credit Astik):
/// ORB-SLAM3's `PoseInertialOptimizationLast{Frame,KeyFrame}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PoseInertial {
    /// Visual-only PnP; the IMU only seeds it.
    #[default]
    Off,
    /// `PoseInertialOptimizationLastKeyFrame` on every frame: the last
    /// keyframe held fixed.
    LastKeyframe,
    /// ORB-SLAM3's choice per frame: `...LastFrame` under the previous frame's
    /// 15×15 prior; `...LastKeyFrame` on the first frame after the map changed
    /// (`Tracking.cc:2970-2992`).
    OrbSlam3,
}

/// Inlier bar after the pose-inertial solve. Read only with a
/// [`PoseInertial`] mode other than `Off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PoseInertialMinInliers {
    /// The visual PnP bar, `pnp.min_inliers`.
    #[default]
    Visual,
    /// The bar with a trusted inertial prediction, `min_inliers_with_prediction`:
    /// ORB-SLAM3 `TrackLocalMap` fails an IMU-stereo frame below 15 after the
    /// pose-inertial solve.
    WithPrediction,
}

/// Local mapping (keyframe insertion, culling and local BA / VI-BA).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MappingConfig {
    /// `Synchronous` maps on the tracking thread before each frame returns,
    /// which makes runs replay identically.
    pub execution: LocalMappingMode,
    pub local_ba: LocalBaConfig,
    /// Which keyframes a new keyframe triangulates and fuses against.
    pub growth_neighbours: GrowthNeighbours,
    /// The thread keyframe growth and forward fusion run on.
    pub keyframe_growth: KeyframeGrowth,
    /// Smallest baseline, as a fraction of a camera's median scene depth in
    /// the new keyframe, from which a keyframe pair grows map points in that
    /// camera; `0.0` is off.
    pub growth_min_baseline_ratio: f64,
    /// Which tracked matches a new keyframe links; `AllMatches` by default.
    pub keyframe_observations: KeyframeObservations,
}

/// The local BA / VI-BA window and its solve. The defaults are the
/// behaviour before these settings existed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct LocalBaConfig {
    /// Newest keyframes optimized; older ones enter as fixed context.
    /// ORB-SLAM3's `LocalInertialBA` uses 10. At most
    /// [`MAX_ACTIVE_KEYFRAMES`].
    pub active_keyframes: usize,
    /// Levenberg-Marquardt iteration cap of one VI-BA solve. ORB-SLAM3's
    /// `LocalInertialBA` runs 10.
    pub max_iterations: usize,
    /// Levenberg-Marquardt damping a VI-BA solve starts from. Basalt starts
    /// every solve at 1e-4 (`vio_config.cpp:78`).
    pub initial_lambda: f64,
    /// Reprojection weight by keypoint octave; VI-BA only.
    pub visual_information: VisualInformation,
    /// Stereo depth weight in VI-BA and its outlier erase: `Fixed`
    /// `max(0.05·z, 0.02 m)`, or `Disparity { sigma_px }` for
    /// `z²·σ_d/(f·b)`; needs a rectified stereo pair, else it acts as `Fixed`.
    pub stereo_depth_sigma: StereoDepthSigma,
    /// After an accepted VI-BA merge, unlink the window observations whose
    /// residual at the solution fails ORB-SLAM3's 95 % χ² test, whitened by
    /// the keypoint's octave sigma under either `visual_information`. Needs
    /// an IMU; a visual-only solve erases nothing.
    pub outlier_erase: OutlierErase,
    /// `Marginal` carries the inertial chain past the window in a marginal
    /// prior on its oldest active keyframe, instead of ORB-SLAM3's 1e-2-scaled
    /// boundary edge. Needs an IMU.
    pub boundary: BoundaryPrior,
    /// ORB-SLAM3's larger VI-BA window for a keyframe tracked with more than
    /// `min_tracked_inliers` PnP inliers; needs an IMU. Its `active_keyframes` is at most
    /// [`MAX_ACTIVE_KEYFRAMES`] and not below the window's own.
    pub large_window: LargeWindow,
    /// Calibration states VI-BA estimates online, each off when `None`: the
    /// cameras' rotation offsets and focal scales, the gyro intrinsics.
    /// Needs an IMU. The estimate stays inside the local VI-BA: tracking, IMU
    /// initialization, full inertial BA and loop-closure BA keep the factory
    /// calibration, while the map is written back under the estimate.
    pub online_calibration: OnlineCalibrationConfig,
    /// Whether a merge also corrects the keyframes inserted during the solve.
    pub merge: LocalBaMerge,
}

/// Cap of `mapping.local_ba.active_keyframes`: the reduced system is
/// `15 · active` square, 18 MB of `f64` at 100.
pub const MAX_ACTIVE_KEYFRAMES: usize = 100;

impl Default for LocalBaConfig {
    fn default() -> Self {
        let params = LocalBaParams::default();
        Self {
            active_keyframes: params.active_keyframes,
            max_iterations: params.max_iterations,
            initial_lambda: params.initial_lambda,
            visual_information: params.visual_information,
            stereo_depth_sigma: params.stereo_depth_sigma,
            outlier_erase: params.outlier_erase,
            boundary: params.boundary,
            large_window: params.large_window,
            online_calibration: params.online_calibration,
            merge: params.merge,
        }
    }
}

/// Loop closing: place recognition over every keyframe, and verification,
/// fusion and pose-graph correction of accepted loops.
///
/// `vocabulary` is a `.bin` from `convert_orbvoc` or a DBoW2 `ORBvoc.txt`,
/// selected by extension. A relative path in a file is resolved against that
/// file's directory.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub enum LoopClosingMode {
    /// No vocabulary is loaded and no recognition or correction work runs.
    #[default]
    Disabled,
    /// Needs metric input: stereo cameras or the IMU. With the IMU selected,
    /// corrections wait for inertial initialization.
    Enabled {
        vocabulary: PathBuf,
        /// The pose graph accepted loops solve; the default is the `w * I` solve.
        #[cfg_attr(feature = "serde", serde(default))]
        graph: LoopGraphSettings,
        #[cfg_attr(feature = "serde", serde(default))]
        execution: LoopClosingExecution,
    },
}

/// Where an accepted loop's pose-graph solve runs and when it is written back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LoopClosingExecution {
    /// `Synchronous` with synchronous local mapping, else `Asynchronous`.
    FollowMapping,
    /// Solved and written back inside the keyframe that accepted the loop. The default: the
    /// background modes are opt-in.
    #[default]
    Synchronous,
    /// Solved inline, written back through the asynchronous path `frames` frames later (at
    /// least one): reproducible runs of the background path. It differs from `Synchronous` in
    /// three ways: the camera follows the correction most of its local landmarks take, not its
    /// reference keyframe's; fusion is planned on the copy of the loop neighbourhoods taken at
    /// submit and each operation is checked against the live map at writeback; and keyframes
    /// created during the solve are not fused.
    AsynchronousReplay { frames: usize },
    /// Solved on a background thread and written back at the first frame
    /// boundary after it ends.
    Asynchronous,
}

impl LoopClosingExecution {
    /// The execution `FollowMapping` stands for under `mapping`.
    pub fn resolve(self, mapping: LocalMappingMode) -> Self {
        match (self, mapping) {
            (Self::FollowMapping, LocalMappingMode::Synchronous) => Self::Synchronous,
            (Self::FollowMapping, LocalMappingMode::Asynchronous) => Self::Asynchronous,
            (execution, _) => execution,
        }
    }
}

impl LoopClosingMode {
    pub fn vocabulary(&self) -> Option<&Path> {
        match self {
            Self::Disabled => None,
            Self::Enabled { vocabulary, .. } => Some(vocabulary),
        }
    }

    pub fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled { .. })
    }

    pub fn graph(&self) -> Option<LoopGraphSettings> {
        match self {
            Self::Disabled => None,
            Self::Enabled { graph, .. } => Some(*graph),
        }
    }
}

impl SystemConfig {
    /// Resolves relative resource paths, such as the vocabulary, against
    /// `base_dir`, usually the directory of the file the configuration came
    /// from. Absolute paths are kept.
    pub fn resolve_paths(&mut self, base_dir: &Path) {
        if let Some(orb) = self.pipeline.orb_mut()
            && let LoopClosingMode::Enabled { vocabulary, .. } = &mut orb.loop_closing
            && vocabulary.is_relative()
        {
            *vocabulary = base_dir.join(&*vocabulary);
        }
    }
}

/// Algorithm thresholds of the ORB pipeline that configuration files do not expose.
#[derive(Debug, Clone, Default)]
pub struct OrbTuning {
    /// Monocular two-view map initialization, and the matching and
    /// triangulation settings that keyframe growth shares with it.
    pub initialization: TwoViewInitConfig,
    pub map_projection: MapProjectionConfig,
    /// Used when loop closing is enabled.
    pub loop_correction: LoopClosingConfig,
}

/// One line per enabled stage with its resolved settings.
impl fmt::Display for SystemConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let orb = match &self.pipeline {
            PipelineDefinition::OrbSlam(orb) => orb,
            PipelineDefinition::Vio(vio) => return write_vio(f, self, vio),
        };
        let FrontendConfig::Orb(frontend) = orb.frontend;
        writeln!(f, "OrbSlam pipeline (config version {})", self.version)?;
        writeln!(f, "  frontend: ORB, {} keypoints", frontend.n_keypoints)?;
        write_flow(f, &orb.flow, self.sensors.cameras)?;
        if self.sensors.cameras == CameraSelection::Stereo {
            match frontend.stereo_close_depth {
                StereoCloseDepth::Baselines(n) => writeln!(
                    f,
                    "  stereo depth: rectified pair, close within {n} baselines"
                )?,
                StereoCloseDepth::Metres(m) => {
                    writeln!(f, "  stereo depth: rectified pair, close within {m} m")?
                }
                StereoCloseDepth::Disabled => writeln!(f, "  stereo depth: rectified pair")?,
            }
        }
        if self.sensors.cameras == CameraSelection::Rig {
            writeln!(f, "  cameras: multi-camera rig")?;
        }
        if self.sensors.imu {
            writeln!(f, "  IMU integration")?;
        }
        writeln!(f, "  tracking")?;
        let k = &orb.keyframes;
        write!(f, "  keyframes: every {}..=", k.min_frames_between)?;
        if k.max_frames_between == usize::MAX {
            write!(f, "unbounded")?;
        } else {
            write!(f, "{}", k.max_frames_between)?;
        }
        write!(f, " frames, ref ratio {}", k.ref_ratio)?;
        if let Some(px) = k.min_parallax_px {
            write!(f, ", parallax {px} px")?;
        }
        match k.max_interval_sec {
            // A still frame defers it to the heartbeat.
            Some(secs) if k.stillness.gates() => writeln!(f, ", a time ask after {secs} s")?,
            Some(secs) => writeln!(f, ", at most {secs} s apart")?,
            None => writeln!(f)?,
        }
        if k.rules != KeyframeRules::Kornia {
            writeln!(f, "  keyframe rules: {:?}", k.rules)?;
        }
        if orb.tracking.local_map != LocalMapRules::Kornia {
            writeln!(f, "  local map: {:?}", orb.tracking.local_map)?;
        }
        if orb.tracking.frame_velocity != FrameVelocity::KeyframeVelocity {
            writeln!(f, "  frame velocity: {:?}", orb.tracking.frame_velocity)?;
        }
        if orb.tracking.snapback_fix != SnapbackFix::Off {
            writeln!(f, "  snapback fix: {:?}", orb.tracking.snapback_fix)?;
        }
        if k.stillness.observes() {
            writeln!(
                f,
                "  stillness: {:?} (99.9 %, {} s IMU chunks, heartbeat {} s settled, {} s before)",
                k.stillness, RUN_CHUNK_SEC, HEARTBEAT_SETTLED_SEC, HEARTBEAT_UNSETTLED_SEC
            )?;
        }
        let grace = &orb.tracking_loss.grace;
        if *grace != TrackingLossRecoveryPolicy::default() {
            writeln!(
                f,
                "  tracking loss: grace {} s with the IMU, {} s without, after {} keyframes; \
                 IMU trusted after {} s; a keyframe every {} s while lost",
                grace.timeout_imu_sec,
                grace.timeout_visual_sec,
                grace.min_keyframes_for_grace,
                grace.min_imu_confidence_sec,
                grace.keyframe_interval_while_lost_sec,
            )?;
        }
        if orb.tracking_loss.keyframes_while_lost != KeyframesWhileLost::default() {
            writeln!(
                f,
                "  keyframes while lost: {:?}",
                orb.tracking_loss.keyframes_while_lost
            )?;
        }
        let reseed = &orb.tracking_loss.reseed;
        if *reseed != RecoveryConfig::default() {
            writeln!(
                f,
                "  re-seed: inertial state {}, seed {:?}, {} stereo points ({} cold){}{}{}{}",
                if reseed.keep_inertial {
                    "kept"
                } else {
                    "reset"
                },
                reseed.seed,
                reseed.min_seed_points,
                reseed.min_cold_start_points,
                if reseed.relocalize_when_lost {
                    ", relocalizes when lost"
                } else {
                    ""
                },
                if reseed.own_window_keyframes > 0 {
                    format!(", own window {} keyframes", reseed.own_window_keyframes)
                } else {
                    String::new()
                },
                if reseed.max_coast_speed_mps != RecoveryConfig::default().max_coast_speed_mps {
                    format!(", coast at most {} m/s", reseed.max_coast_speed_mps)
                } else {
                    String::new()
                },
                if reseed.bridge_bias != BridgeBias::default() {
                    format!(", bridge bias {:?}", reseed.bridge_bias)
                } else {
                    String::new()
                },
            )?;
        }
        if orb.tracking_loss.pose_gate != PoseGate::default() {
            match orb.tracking_loss.pose_gate {
                PoseGate::Innovation(gate) => {
                    writeln!(f, "  pose gate: innovation at 99.9 %, {:?}", gate.mode)?
                }
                PoseGate::Disabled => writeln!(f, "  pose gate: disabled")?,
            }
        }
        let relocalization = &orb.tracking_loss.relocalization;
        if *relocalization != LostRelocalization::default() {
            writeln!(
                f,
                "  relocalization: {}, {:?}, at most {} m from the coasted pose",
                if relocalization.while_lost {
                    "on every lost frame"
                } else {
                    "while the IMU is not trusted"
                },
                relocalization.solver,
                relocalization.max_jump_m,
            )?;
        }
        let execution = match orb.mapping.execution {
            LocalMappingMode::Synchronous => "synchronous",
            LocalMappingMode::Asynchronous => "asynchronous",
        };
        writeln!(f, "  local mapping: {execution}")?;
        if orb.mapping.keyframe_growth != KeyframeGrowth::default() {
            writeln!(f, "  keyframe growth: {:?}", orb.mapping.keyframe_growth)?;
        }
        if orb.mapping.growth_neighbours != GrowthNeighbours::default() {
            writeln!(
                f,
                "  growth neighbours: {:?}",
                orb.mapping.growth_neighbours
            )?;
        }
        if orb.mapping.growth_min_baseline_ratio > 0.0 {
            writeln!(
                f,
                "  growth: pairs under baseline/depth {} skipped",
                orb.mapping.growth_min_baseline_ratio
            )?;
        }
        if orb.mapping.keyframe_observations != KeyframeObservations::AllMatches {
            writeln!(
                f,
                "  keyframe observations: {:?}",
                orb.mapping.keyframe_observations
            )?;
        }
        let ba = &orb.mapping.local_ba;
        if *ba != LocalBaConfig::default() {
            writeln!(
                f,
                "  local BA: {} active keyframes, {} iterations from lambda {}, visual information {:?}",
                ba.active_keyframes, ba.max_iterations, ba.initial_lambda, ba.visual_information,
            )?;
        }
        if ba.stereo_depth_sigma != StereoDepthSigma::default() {
            writeln!(
                f,
                "  local BA stereo depth sigma: {:?}",
                ba.stereo_depth_sigma
            )?;
        }
        if ba.outlier_erase != OutlierErase::default() {
            writeln!(f, "  local BA outlier erase: {:?}", ba.outlier_erase)?;
        }
        if ba.boundary != BoundaryPrior::default() {
            writeln!(f, "  local BA boundary: {:?}", ba.boundary)?;
        }
        if ba.large_window != LargeWindow::default() {
            writeln!(f, "  local BA large window: {:?}", ba.large_window)?;
        }
        if ba.merge != LocalBaMerge::default() {
            writeln!(f, "  local BA merge: {:?}", ba.merge)?;
        }
        if ba.online_calibration.is_enabled() {
            writeln!(
                f,
                "  local BA online calibration: {:?}",
                ba.online_calibration
            )?;
        }
        if let LoopClosingMode::Enabled {
            vocabulary,
            graph,
            execution,
        } = &orb.loop_closing
        {
            let information = match graph.information {
                LoopGraphInformation::ScalarWeights => "w*I",
                LoopGraphInformation::Drift { .. } => "drift",
            };
            write!(
                f,
                "  loop closing: {} (pose graph: {information})",
                vocabulary.display()
            )?;
            match execution {
                LoopClosingExecution::FollowMapping => writeln!(f, ", following mapping")?,
                LoopClosingExecution::Synchronous => writeln!(f)?,
                LoopClosingExecution::AsynchronousReplay { frames } => {
                    writeln!(f, ", asynchronous replay after {frames} frames")?
                }
                LoopClosingExecution::Asynchronous => writeln!(f, ", asynchronous")?,
            }
        }
        Ok(())
    }
}

/// The Vio pipeline's header: its version and its one stage.
fn write_vio(f: &mut fmt::Formatter<'_>, config: &SystemConfig, vio: &VioPipeline) -> fmt::Result {
    writeln!(f, "Vio pipeline (config version {})", config.version)?;
    let jacobians = vio.visual_jacobians;
    if !config.sensors.imu {
        return writeln!(
            f,
            "  sliding window: rectified stereo pair, no IMU, visual Jacobians {jacobians:?}"
        );
    }
    write!(
        f,
        "  sliding window: rectified stereo pair and IMU, visual Jacobians {jacobians:?}, IMU noise "
    )?;
    match vio.imu_noise {
        OdometryImuNoise::Rig => writeln!(f, "from the rig"),
        OdometryImuNoise::Explicit(n) => writeln!(
            f,
            "gyro {} accel {} gyro walk {} accel walk {}",
            n.gyro_noise, n.accel_noise, n.gyro_bias_noise, n.accel_bias_noise
        ),
    }
}

/// The kernel and `first` lines, then one line per other flow knob that is
/// not at its default.
fn write_flow(
    f: &mut fmt::Formatter<'_>,
    flow: &FlowConfig,
    cameras: CameraSelection,
) -> fmt::Result {
    match flow.kernel.lk() {
        LkKernel::F32 => {}
        LkKernel::FixedPointU8 => writeln!(f, "  klt kernel: fixed-point u8")?,
        LkKernel::WindowedU8 => writeln!(f, "  klt kernel: window-only fixed-point u8")?,
    }
    match flow.first.min_tracks() {
        Some(_) if cameras == CameraSelection::Rig && flow.cameras != FlowCameras::AllCameras => {
            writeln!(f, "  klt-first: inactive on a rig, ORB on every frame")?;
        }
        Some(min_tracks) => writeln!(
            f,
            "  klt-first: ORB when a keyframe is due, the flow pose is refused or fewer than {min_tracks} tracks survive"
        )?,
        None => {}
    }
    if let Some((max_level, max_iter)) = flow.prediction.search() {
        writeln!(
            f,
            "  klt prediction: levels 0..={max_level}, {max_iter} iterations when trusted"
        )?;
    }
    write_flow_knobs(f, flow)
}

fn write_flow_knobs(f: &mut fmt::Formatter<'_>, flow: &FlowConfig) -> fmt::Result {
    let default = WindowedFlow::default();
    let kernel = flow.kernel;
    if kernel.threads() != default.threads {
        writeln!(f, "  flow threads: {}", kernel.threads())?;
    }
    if flow.cameras != FlowCameras::default() {
        writeln!(f, "  klt rig: {:?}", flow.cameras)?;
    }
    if kernel.window() != default.window {
        writeln!(f, "  klt window: {}", kernel.window())?;
    }
    if kernel.retry() != default.retry {
        writeln!(f, "  klt retry: {:?}", kernel.retry())?;
    }
    if kernel.forward_backward() != default.forward_backward {
        writeln!(f, "  forward-backward: {:?}", kernel.forward_backward())?;
    }
    if kernel.refill() != default.refill {
        writeln!(f, "  track refill: {:?}", kernel.refill())?;
    }
    if flow.adopt_landmarks {
        writeln!(f, "  flow adopts new landmarks")?;
    }
    if flow.gyro_guess != GyroGuess::default() {
        writeln!(f, "  gyro guess: {:?}", flow.gyro_guess)?;
    }
    if flow.first.pose() != FlowPose::default() {
        writeln!(f, "  flow pose: {:?}", flow.first.pose())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
