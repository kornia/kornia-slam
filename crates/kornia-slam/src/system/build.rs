use kornia_imgproc::features::OrbDetector;
use kornia_sensors::SensorRig;
use kornia_sensors::wheel::WheelError;

use super::config::{
    CameraSelection, FlowCameras, FlowConfig, FlowPose, ForwardBackward, FrontendConfig, GyroGuess,
    KltRetry, LocalBaConfig, LoopClosingExecution, LoopClosingMode, LostRelocalization,
    OrbSlamPipeline, SensorSelection, SystemConfig, TrackRefill, TrackingConfig,
};
use super::validation::ConfigError;
use crate::initialization::two_view::TwoViewInitConfig;
use crate::loop_closure::place_recognition::{VocabularyLoadError, load_vocabulary};
use crate::loop_closure::{LoopCloser, LoopClosingConfig, LoopSolver};
use crate::mapping::ba::LocalBaParams;
use crate::mapping::{GrowthNeighbours, KeyframeGrowth, LocalMappingMode};
use crate::odometry::OdometryError;
use crate::tracking::flow_pool::FlowPoolError;
use crate::tracking::optical_flow::LkKernel;
use crate::tracking::pose_estimation::map_projection::MapProjectionConfig;
use crate::tracking::pose_gate::PoseGate;

use super::recovery::RecoveryConfig;
use crate::tracking::{KeyframePolicy, KeyframesWhileLost, TrackingLossRecoveryPolicy};

/// A [`SlamSystem`](crate::SlamSystem) or
/// [`VioSystem`](crate::odometry::VioSystem) that cannot be built from its
/// configuration and rig.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Vocabulary(#[from] VocabularyLoadError),
    #[error("could not start the loop-closing worker: {0}")]
    LoopWorker(#[from] std::io::Error),
    #[error(transparent)]
    FlowPool(#[from] FlowPoolError),
    #[error(transparent)]
    Odometry(#[from] OdometryError),
    #[error("wheels: {0}")]
    Wheel(#[from] WheelError),
}

/// Settings a [`SlamSystem`](crate::SlamSystem) is assembled from, resolved
/// from a system configuration against the selected rig.
pub(crate) struct SystemSettings {
    pub two_view_init: TwoViewInitConfig,
    pub map_projection: MapProjectionConfig,
    pub keyframe_policy: KeyframePolicy,
    pub tracking_loss_grace: TrackingLossRecoveryPolicy,
    pub keyframes_while_lost: KeyframesWhileLost,
    pub recovery: RecoveryConfig,
    pub relocalization: LostRelocalization,
    pub tracking: TrackingConfig,
    pub pose_gate: PoseGate,
    pub local_mapping: LocalMappingMode,
    pub local_ba: LocalBaParams,
    pub growth_neighbours: GrowthNeighbours,
    pub keyframe_growth: KeyframeGrowth,
    pub growth_min_baseline_ratio: f64,
    /// Metric baseline of the rectified pair under [`CameraSelection::Stereo`];
    /// `None` for every other selection, whatever the rig could offer.
    pub stereo_baseline_m: Option<f64>,
    /// Every camera of the rig is tracked; `true` only under
    /// [`CameraSelection::Rig`].
    pub multi_camera: bool,
    /// Near/far depth threshold `mThDepth` (metres). When `Some`, each new
    /// keyframe back-projects its unassociated "close" (`z < threshold`) stereo
    /// keypoints directly into metric map points.
    pub stereo_close_depth_m: Option<f64>,
    /// Survivors with a map point a frame needs to be tracked by optical flow
    /// alone; `None` without `flow.first`, on a multi-camera rig unless flow
    /// tracks every camera (a primary-only flow frame would drop the other
    /// cameras), and on a raw fisheye primary, whose flow pixels are raw
    /// while its frame's keypoints are virtual-pinhole ones.
    pub klt_min_tracks: Option<usize>,
    pub klt_kernel: LkKernel,
    /// `(max_level, max_iter)` of the predicted flow search; `None` when
    /// disabled or on a raw fisheye primary, whose raw pixels the pinhole
    /// prediction cannot place.
    pub klt_prediction: Option<(usize, usize)>,
    pub flow: FlowSettings,
}

/// The optical-flow knobs the tracking path reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlowSettings {
    pub threads: usize,
    pub rig: FlowCameras,
    pub window: usize,
    pub retry: KltRetry,
    pub forward_backward: ForwardBackward,
    pub refill: TrackRefill,
    pub adopt_landmarks: bool,
    pub gyro_guess: GyroGuess,
    pub pose: FlowPose,
}

impl FlowSettings {
    fn new(flow: &FlowConfig) -> Self {
        Self {
            threads: flow.kernel.threads(),
            rig: flow.cameras,
            window: flow.kernel.window(),
            retry: flow.kernel.retry(),
            forward_backward: flow.kernel.forward_backward(),
            refill: flow.kernel.refill(),
            adopt_landmarks: flow.adopt_landmarks,
            gyro_guess: flow.gyro_guess,
            pose: flow.first.pose(),
        }
    }
}

impl SensorSelection {
    /// The source's rig restricted to the selected sensors.
    pub(crate) fn select_rig(&self, mut rig: SensorRig) -> Result<SensorRig, ConfigError> {
        self.validate_rig(&rig)?;
        if self.cameras == CameraSelection::Mono {
            rig = rig.truncated_to_primary();
        }
        if !self.imu {
            rig.imu = None;
        }
        Ok(rig)
    }
}

/// Distance between the primary rig camera and camera 1, the baseline of
/// their overlap triangulation.
fn rig_baseline_m(rig: &SensorRig) -> Option<f64> {
    rig.cameras()
        .get(1)
        .map(|camera| camera.primary_from_camera.translation.length())
}

impl LocalBaConfig {
    /// Solver parameters; `newest_marginal` is decided per keyframe.
    pub(crate) fn params(&self) -> LocalBaParams {
        LocalBaParams {
            active_keyframes: self.active_keyframes,
            max_iterations: self.max_iterations,
            initial_lambda: self.initial_lambda,
            newest_marginal: false,
            visual_information: self.visual_information,
            stereo_depth_sigma: self.stereo_depth_sigma,
            stereo_baseline_m: None,
            outlier_erase: self.outlier_erase,
            boundary: self.boundary,
            large_window: self.large_window,
            online_calibration: self.online_calibration,
            merge: self.merge,
        }
    }
}

/// An OrbSlam configuration: the selected sensors and the OrbSlam settings,
/// so no helper below can run on another pipeline.
#[derive(Clone, Copy)]
pub(crate) struct OrbConfig<'a> {
    pub sensors: SensorSelection,
    pub orb: &'a OrbSlamPipeline,
}

impl SystemConfig {
    /// The OrbSlam view of this configuration, `None` for another pipeline.
    pub(crate) fn orb_config(&self) -> Option<OrbConfig<'_>> {
        self.pipeline.orb().map(|orb| OrbConfig {
            sensors: self.sensors,
            orb,
        })
    }
}

impl OrbConfig<'_> {
    /// System settings for a rig returned by [`SensorSelection::select_rig`].
    ///
    /// Stereo close depth is resolved against the rig's baseline.
    pub(crate) fn settings(&self, rig: &SensorRig) -> SystemSettings {
        let orb = self.orb;
        let stereo_baseline_m = match self.sensors.cameras {
            CameraSelection::Stereo => rig.rectified_stereo_baseline_m(),
            CameraSelection::Mono | CameraSelection::Rig => None,
        };
        let multi_camera = self.sensors.cameras == CameraSelection::Rig;
        let close_depth_baseline_m = if multi_camera {
            rig_baseline_m(rig)
        } else {
            stereo_baseline_m
        };
        let FrontendConfig::Orb(frontend) = orb.frontend;
        let flow = &orb.flow;
        let tuning = &orb.tuning;
        SystemSettings {
            two_view_init: tuning.initialization.clone(),
            map_projection: MapProjectionConfig {
                keyframe_observations: orb.mapping.keyframe_observations,
                ..tuning.map_projection.clone()
            },
            keyframe_policy: orb.keyframes,
            tracking_loss_grace: orb.tracking_loss.grace,
            keyframes_while_lost: orb.tracking_loss.keyframes_while_lost,
            recovery: orb.tracking_loss.reseed,
            relocalization: orb.tracking_loss.relocalization,
            tracking: orb.tracking,
            pose_gate: orb.tracking_loss.pose_gate,
            local_mapping: orb.mapping.execution,
            local_ba: LocalBaParams {
                stereo_baseline_m,
                ..orb.mapping.local_ba.params()
            },
            growth_neighbours: orb.mapping.growth_neighbours,
            keyframe_growth: orb.mapping.keyframe_growth,
            growth_min_baseline_ratio: orb.mapping.growth_min_baseline_ratio,
            stereo_baseline_m,
            multi_camera,
            stereo_close_depth_m: close_depth_baseline_m
                .and_then(|baseline| frontend.stereo_close_depth.metres(baseline)),
            klt_min_tracks: flow.first.min_tracks().filter(|_| {
                (!multi_camera || flow.cameras == FlowCameras::AllCameras)
                    && !rig.primary().is_fisheye()
            }),
            klt_kernel: flow.kernel.lk(),
            klt_prediction: flow
                .prediction
                .search()
                .filter(|_| !rig.primary().is_fisheye()),
            flow: FlowSettings::new(flow),
        }
    }

    /// Checks `flow.kernel.threads` against a rig returned by
    /// [`SensorSelection::select_rig`].
    pub(crate) fn validate_flow_threads(&self, rig: &SensorRig) -> Result<(), ConfigError> {
        let cameras = match self.sensors.cameras {
            CameraSelection::Rig => rig.cameras().len(),
            CameraSelection::Mono | CameraSelection::Stereo => 1,
        };
        self.orb.flow.validate_threads(cameras)
    }

    /// Rejects `flow.first` with `cameras: AllCameras` on raw fisheye rig
    /// cameras: flowing them reads raw pixels as pinhole pixels. On the
    /// primary alone `first` stays inert on a raw primary.
    pub(crate) fn validate_raw_fisheye(&self, rig: &SensorRig) -> Result<(), ConfigError> {
        let flow = &self.orb.flow;
        let raw = rig.cameras().iter().any(|camera| camera.is_fisheye());
        let flowed = flow.cameras == FlowCameras::AllCameras;
        if raw && flowed && flow.first.min_tracks().is_some() {
            return Err(ConfigError::FlowKnobNeeds {
                knob: "first",
                needs: "pinhole rig images",
            });
        }
        Ok(())
    }

    /// Feature extractor settings for the configured frontend.
    pub(crate) fn orb_detector(&self) -> OrbDetector {
        let FrontendConfig::Orb(frontend) = self.orb.frontend;
        OrbDetector {
            n_keypoints: frontend.n_keypoints,
            ..OrbDetector::default()
        }
    }

    /// The loop closer, with its vocabulary loaded and its solver started, when
    /// loop closing is enabled. With the IMU selected, correction waits for
    /// inertial initialization.
    pub(crate) fn loop_closer(&self, rig: &SensorRig) -> Result<Option<LoopCloser>, BuildError> {
        let orb = self.orb;
        let LoopClosingMode::Enabled {
            vocabulary,
            graph,
            execution,
        } = &orb.loop_closing
        else {
            return Ok(None);
        };
        let solver = match execution.resolve(orb.mapping.execution) {
            LoopClosingExecution::AsynchronousReplay { frames } => LoopSolver::replay(frames),
            LoopClosingExecution::Asynchronous => LoopSolver::asynchronous()?,
            LoopClosingExecution::Synchronous | LoopClosingExecution::FollowMapping => {
                LoopSolver::Synchronous
            }
        };
        let config = LoopClosingConfig {
            graph: *graph,
            ..orb.tuning.loop_correction.clone()
        };
        let closer = LoopCloser::new(load_vocabulary(vocabulary)?, config, rig.imu.is_some());
        Ok(Some(closer.with_solver(solver)))
    }
}
