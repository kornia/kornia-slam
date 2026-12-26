use kornia_imgproc::features::OrbMatchConfig;
use kornia_sensors::SensorRig;
use kornia_sensors::imu::ImuNoise;

use super::config::{
    CameraSelection, FlowCameras, FlowConfig, FlowKernel, FlowPose, ForwardBackward, FrameVelocity,
    FrontendConfig, GyroGuess, KltFirst, KltRetry, LocalBaConfig, LoopClosingMode,
    LostRelocalization, MAX_ACTIVE_KEYFRAMES, MAX_FLOW_THREADS, MAX_KLT_WINDOW, OrbFrontendConfig,
    OrbSlamPipeline, OrbTuning, PipelineDefinition, PoseInertial, PoseInertialMinInliers,
    SYSTEM_CONFIG_VERSION, SensorSelection, SnapbackFix, StereoCloseDepth, SystemConfig,
    TrackRefill, TrackingConfig, TrackingLossConfig, WindowedFlow,
};
use super::recovery::{BridgeBias, RecoveryConfig, SeedPlacement};
use crate::inertial::trust::ImuTrustMode;
use crate::initialization::two_view::TwoViewInitConfig;
use crate::loop_closure::{
    LoopClosingConfig, LoopGraphInformation, LoopOdometryGate, LoopTemporalConsistency,
    OdometryRandomWalk,
};
use crate::mapping::ba::LargeWindow;
use crate::mapping::ba::marginalization::BoundaryPrior;
use crate::mapping::ba::online_calibration::OnlineCalibrationConfig;
use crate::mapping::ba::outlier_erase::OutlierErase;
use crate::mapping::ba::stereo_depth_sigma::StereoDepthSigma;
use crate::mapping::global_vi_ba::{
    CHUNK_TIE, CameraLens, ImuEdgeModel, LAMBDA_START, OfflineBaConfig, OfflineCalibrationConfig,
    RevisitEdgeConfig,
};
use crate::mapping::map::LocalBaMerge;
use crate::mapping::{GrowthNeighbours, KeyframeGrowth};
use crate::odometry::{OdometryImuNoise, VioPipeline};
use crate::tracking::pose_estimation::map_projection::ProjectionMatchConfig;
use crate::tracking::relocalization::RelocalizationSolver;
use crate::tracking::{KeyframePolicy, KeyframeRules, LocalMapRules};

/// A system configuration that cannot be built or does not fit its source.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ConfigError {
    #[error("unsupported system config version {found}; this build reads version {supported}")]
    UnsupportedVersion { found: u32, supported: u32 },
    #[error("ORB n_keypoints {value} is outside the supported range {min}..={max}")]
    KeypointsOutOfRange {
        value: usize,
        min: usize,
        max: usize,
    },
    #[error(
        "keyframe gaps must be positive with min_frames_between ({min}) <= max_frames_between ({max})"
    )]
    InvalidKeyframeGaps { min: usize, max: usize },
    #[error("keyframe ref_ratio {0} must be finite and in [0, 1]")]
    InvalidRefRatio(f64),
    #[error("{setting} is {value}, but must be {requirement}")]
    InvalidSetting {
        setting: String,
        value: f64,
        requirement: &'static str,
    },
    #[error(
        "an inertial system needs a keyframe bound: keyframes.max_frames_between is unbounded, \
         so set keyframes.max_interval_sec (ORB-SLAM3 forces one every 0.5 s)"
    )]
    UnboundedInertialKeyframes,
    #[error("loop closing vocabulary path is empty")]
    EmptyVocabularyPath,
    #[error("loop closing needs metric input: enable stereo cameras or the IMU")]
    LoopClosingWithoutMetricScale,
    #[error("configuration requests {0}, but the source does not provide it")]
    MissingSensor(&'static str),
    #[error("{0} needs the IMU: select sensors.imu")]
    InertialKnobWithoutImu(&'static str),
    #[error(
        "tracking_loss.reseed.seed Held places a re-seed that keeps the inertial state: \
         set tracking_loss.reseed.keep_inertial"
    )]
    HeldSeedWithoutKeptInertialState,
    #[error(
        "tracking_loss.reseed.relocalize_when_lost runs on the frames of a re-seed that keeps the \
         inertial state: set tracking_loss.reseed.keep_inertial"
    )]
    LostRelocalizationWithoutKeptInertialState,
    #[error(
        "tracking_loss.reseed.own_window_keyframes holds a re-seed that keeps the inertial \
         state: set tracking_loss.reseed.keep_inertial"
    )]
    OwnWindowWithoutKeptInertialState,
    #[error(
        "tracking_loss.reseed.bridge_bias sets the bridge of a re-seed that keeps the inertial \
         state: set tracking_loss.reseed.keep_inertial"
    )]
    BridgeBiasWithoutKeptInertialState,
    #[error(
        "mapping.local_ba.merge PropagateToNewer re-predicts velocities at the factory calibration: \
         it cannot run with mapping.local_ba.online_calibration"
    )]
    PropagatedMergeWithOnlineCalibration,
    #[error(
        "offline_ba.calibration.camera_lens is the lens of the focal state: set \
         offline_ba.calibration.camera_focal"
    )]
    CameraLensWithoutFocal,
    #[error(
        "tracking.pose_inertial_min_inliers WithPrediction has no effect with tracking.pose_inertial \
         Off: it is the bar after the pose-inertial solve"
    )]
    PoseInertialMinInliersWithoutSolve,
    #[error(
        "tracking.snapback_fix AnchorNextFrame is part of tracking.pose_inertial: set one of them"
    )]
    SnapbackFixWithPoseInertial,
    #[error(
        "tracking.frame_velocity PropagatedFromKeyframe has no effect with tracking.pose_inertial: \
         the pose-inertial solve carries its own velocity; set one of them"
    )]
    FrameVelocityWithPoseInertial,
    #[error(
        "tracking.pose_inertial needs descriptors on every frame it can reject, but with \
         flow.first Enabled with pose AnalyticGn on flow.kernel WindowedU8 a flow frame has \
         none (the pose gate does not judge these frames either): set flow.first's pose \
         RansacPnp or pose_inertial Off"
    )]
    PoseInertialWithLockFreeFlow,
    #[error(
        "tracking.snapback_fix AnchorNextFrame runs a pose-inertial solve, which needs descriptors \
         on every frame it can reject, but with flow.first Enabled with pose AnalyticGn on \
         flow.kernel WindowedU8 a flow frame has none: set flow.first's pose RansacPnp or \
         snapback_fix Off"
    )]
    SnapbackFixWithLockFreeFlow,
    #[error("flow.{knob} needs {needs}")]
    FlowKnobNeeds {
        knob: &'static str,
        needs: &'static str,
    },
    #[error("{0} needs loop closing's vocabulary: enable loop_closing")]
    RelocalizationWithoutVocabulary(&'static str),
    #[error("flow.kernel.threads {threads} needs 1, {cameras} or {} threads on this rig", cameras + 1)]
    FlowThreadsForRig { threads: usize, cameras: usize },
    #[error("pipeline {pipeline} needs {needs}")]
    PipelineNeeds {
        pipeline: &'static str,
        needs: &'static str,
    },
    #[error("SlamSystem runs the OrbSlam pipeline: build a Vio pipeline with VioSystem")]
    PipelineNotOrbSlam,
    #[error("VioSystem runs the Vio pipeline: build an OrbSlam pipeline with SlamSystem")]
    PipelineNotVio,
}

impl SystemConfig {
    /// Checks the definition on its own, before any source or resource is opened.
    pub fn validate(&self) -> Result<(), ConfigError> {
        Self::check_version(self.version)?;
        match &self.pipeline {
            PipelineDefinition::OrbSlam(orb) => orb.validate(&self.sensors),
            PipelineDefinition::Vio(vio) => validate_vio(vio, &self.sensors),
        }
    }

    /// Checks a schema version on its own, so a file written for another
    /// version can be reported as such before its fields are parsed.
    pub fn check_version(version: u32) -> Result<(), ConfigError> {
        if version == SYSTEM_CONFIG_VERSION {
            Ok(())
        } else {
            Err(ConfigError::UnsupportedVersion {
                found: version,
                supported: SYSTEM_CONFIG_VERSION,
            })
        }
    }
}

/// The sliding window tracks a rectified pair; the IMU noise needs the IMU.
fn validate_vio(vio: &VioPipeline, sensors: &SensorSelection) -> Result<(), ConfigError> {
    if sensors.cameras != CameraSelection::Stereo {
        return Err(ConfigError::PipelineNeeds {
            pipeline: "Vio",
            needs: "sensors.cameras: Stereo (a rectified pair)",
        });
    }
    if let OdometryImuNoise::Explicit(noise) = vio.imu_noise {
        if !sensors.imu {
            return Err(ConfigError::InertialKnobWithoutImu(
                "pipeline.Vio.imu_noise",
            ));
        }
        for (field, value) in [
            ("gyro_noise", noise.gyro_noise),
            ("accel_noise", noise.accel_noise),
            ("gyro_bias_noise", noise.gyro_bias_noise),
            ("accel_bias_noise", noise.accel_bias_noise),
        ] {
            check(format!("pipeline.Vio.imu_noise.{field}"), value, POSITIVE)?;
        }
    }
    Ok(())
}

impl OrbSlamPipeline {
    fn validate(&self, sensors: &SensorSelection) -> Result<(), ConfigError> {
        match &self.frontend {
            FrontendConfig::Orb(orb) => orb.validate()?,
        }
        self.flow.validate(sensors)?;
        // Growth on the worker can land after the next frame; only
        // WindowedU8 carries a landmark into a later frame.
        if self.flow.adopt_landmarks
            && self.mapping.keyframe_growth == KeyframeGrowth::Mapping
            && self.flow.kernel.windowed().is_none()
        {
            return Err(ConfigError::FlowKnobNeeds {
                knob: "adopt_landmarks",
                needs: "kernel WindowedU8 with mapping.keyframe_growth Mapping",
            });
        }
        validate_keyframes(&self.keyframes, sensors.imu)?;
        validate_local_ba(&self.mapping.local_ba)?;
        check(
            "mapping.growth_min_baseline_ratio",
            self.mapping.growth_min_baseline_ratio,
            NON_NEGATIVE,
        )?;
        if let GrowthNeighbours::OrbSlam3 { covisible } = self.mapping.growth_neighbours {
            check(
                "mapping.growth_neighbours.covisible",
                covisible as f64,
                AT_LEAST_ONE,
            )?;
        }
        if self.mapping.local_ba.outlier_erase.is_enabled() && !sensors.imu {
            return Err(ConfigError::InertialKnobWithoutImu(
                "mapping.local_ba.outlier_erase",
            ));
        }
        if self.mapping.local_ba.boundary != BoundaryPrior::ScaledEdge && !sensors.imu {
            return Err(ConfigError::InertialKnobWithoutImu(
                "mapping.local_ba.boundary",
            ));
        }
        if self.mapping.local_ba.large_window != LargeWindow::Off && !sensors.imu {
            return Err(ConfigError::InertialKnobWithoutImu(
                "mapping.local_ba.large_window",
            ));
        }
        if self.mapping.local_ba.online_calibration.is_enabled() && !sensors.imu {
            return Err(ConfigError::InertialKnobWithoutImu(
                "mapping.local_ba.online_calibration",
            ));
        }
        // Propagation follows IMU edges; a visual-only map has none to carry along.
        if self.mapping.local_ba.merge != LocalBaMerge::SnapshotOnly {
            if !sensors.imu {
                return Err(ConfigError::InertialKnobWithoutImu(
                    "mapping.local_ba.merge",
                ));
            }
            if self.mapping.local_ba.online_calibration.is_enabled() {
                return Err(ConfigError::PropagatedMergeWithOnlineCalibration);
            }
        }
        validate_loop_closing(&self.loop_closing, sensors)?;
        validate_tracking_loss(&self.tracking_loss)?;
        validate_lost_relocalization(&self.tracking_loss, &self.loop_closing)?;
        validate_recovery(&self.tracking_loss.reseed, sensors.imu)?;
        validate_estimator(&self.tracking, sensors.imu)?;
        validate_lock_free_flow(&self.flow, &self.tracking)?;
        validate_tuning(&self.tuning, self.loop_closing.is_enabled())
    }
}

fn validate_tuning(tuning: &OrbTuning, loop_closing: bool) -> Result<(), ConfigError> {
    validate_initialization(&tuning.initialization)?;
    validate_tracking(tuning)?;
    if loop_closing {
        validate_correction(&tuning.loop_correction)?;
    }
    Ok(())
}

impl OrbFrontendConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        let range = Self::N_KEYPOINTS_RANGE;
        if !range.contains(&self.n_keypoints) {
            return Err(ConfigError::KeypointsOutOfRange {
                value: self.n_keypoints,
                min: *range.start(),
                max: *range.end(),
            });
        }
        match self.stereo_close_depth {
            StereoCloseDepth::Baselines(value) | StereoCloseDepth::Metres(value) => {
                check("frontend.stereo_close_depth", value, POSITIVE)
            }
            StereoCloseDepth::Disabled => Ok(()),
        }
    }
}

impl FlowConfig {
    /// `kernel.threads` against a rig of `cameras` cameras: one shard per
    /// thread needs 1, one thread per camera, or one more.
    pub(crate) fn validate_threads(&self, cameras: usize) -> Result<(), ConfigError> {
        let threads = self.kernel.threads();
        if threads == 1 || threads == cameras || threads == cameras + 1 {
            Ok(())
        } else {
            Err(ConfigError::FlowThreadsForRig { threads, cameras })
        }
    }

    /// Ranges, and the knobs each one needs that its type cannot carry.
    fn validate(&self, sensors: &SensorSelection) -> Result<(), ConfigError> {
        let needs = |knob: &'static str, needs: &'static str| -> Result<(), ConfigError> {
            Err(ConfigError::FlowKnobNeeds { knob, needs })
        };
        if let KltFirst::Enabled(frames) = self.first {
            check("flow.first.min_tracks", frames.min_tracks as f64, POSITIVE)?;
            if let FlowPose::AnalyticGn { max_iter } = frames.pose {
                check("flow.first.pose.max_iter", max_iter as f64, AT_LEAST_ONE)?;
            }
        }
        if let Some((_, max_iter)) = self.prediction.search() {
            check("flow.prediction.max_iter", max_iter as f64, POSITIVE)?;
        }
        match self.kernel {
            FlowKernel::F32 => {}
            FlowKernel::FixedPointU8(kernel) => validate_window(kernel.window)?,
            FlowKernel::WindowedU8(kernel) => validate_windowed(&kernel)?,
        }
        let rig = sensors.cameras == CameraSelection::Rig;
        if self.kernel.threads() > 1 && (self.cameras != FlowCameras::AllCameras || !rig) {
            return needs("kernel.threads", "cameras AllCameras on a rig");
        }
        // Only a rig frontend has the other cameras' geometry; elsewhere the
        // knob would silently track the primary alone.
        if self.cameras == FlowCameras::AllCameras && !rig {
            return needs("cameras", "sensors.cameras Rig");
        }
        // The full-pyramid kernels start from a guess only on the predicted
        // search, so without one the gyro would never be read.
        if self.gyro_guess == GyroGuess::RotatedRay
            && self.kernel.windowed().is_none()
            && self.prediction.search().is_none()
        {
            return needs("gyro_guess", "prediction or kernel WindowedU8");
        }
        Ok(())
    }
}

fn validate_window(window: usize) -> Result<(), ConfigError> {
    check(
        "flow.kernel.window",
        window as f64,
        Requirement("odd and in 3..=MAX_KLT_WINDOW", |v| {
            (3.0..=MAX_KLT_WINDOW as f64).contains(&v) && v % 2.0 == 1.0
        }),
    )
}

fn validate_windowed(kernel: &WindowedFlow) -> Result<(), ConfigError> {
    let at = |field| format!("flow.kernel.{field}");
    validate_window(kernel.window)?;
    check(
        at("threads"),
        kernel.threads as f64,
        Requirement("in 1..=MAX_FLOW_THREADS", |v| {
            (1.0..=MAX_FLOW_THREADS as f64).contains(&v)
        }),
    )?;
    if let KltRetry::CoarseLevel { max_level } = kernel.retry {
        check(at("retry.max_level"), max_level as f64, AT_LEAST_ONE)?;
    }
    if let ForwardBackward::Enabled {
        max_round_trip_px,
        max_iter,
        every_n_frames,
    } = kernel.forward_backward
    {
        check(
            at("forward_backward.max_round_trip_px"),
            max_round_trip_px.into(),
            POSITIVE,
        )?;
        check(
            at("forward_backward.max_iter"),
            max_iter as f64,
            AT_LEAST_ONE,
        )?;
        check(
            at("forward_backward.every_n_frames"),
            every_n_frames as f64,
            AT_LEAST_ONE,
        )?;
    }
    if let TrackRefill::Enabled {
        per_camera,
        min_spacing_px,
        refill_below,
        ..
    } = kernel.refill
    {
        check(at("refill.per_camera"), per_camera as f64, AT_LEAST_ONE)?;
        check(at("refill.min_spacing_px"), min_spacing_px.into(), POSITIVE)?;
        check(
            at("refill.refill_below"),
            refill_below.into(),
            OPEN_UNIT_UPPER,
        )?;
    }
    Ok(())
}

fn validate_keyframes(policy: &KeyframePolicy, imu: bool) -> Result<(), ConfigError> {
    let (min, max) = (policy.min_frames_between, policy.max_frames_between);
    if min == 0 || min > max {
        return Err(ConfigError::InvalidKeyframeGaps { min, max });
    }
    if !(0.0..=1.0).contains(&policy.ref_ratio) {
        return Err(ConfigError::InvalidRefRatio(policy.ref_ratio));
    }
    if let Some(px) = policy.min_parallax_px {
        check("keyframes.min_parallax_px", px, POSITIVE)?;
    }
    if let Some(secs) = policy.max_interval_sec {
        check("keyframes.max_interval_sec", secs, POSITIVE)?;
    }
    if let KeyframeRules::OrbSlam3 { max_frames } = policy.rules {
        check(
            "keyframes.rules.max_frames",
            max_frames as f64,
            AT_LEAST_ONE,
        )?;
        // The rules are ORB-SLAM3's inertial branches: without an IMU the
        // 0.5 s bound `c3` would apply to a visual-only run.
        if !imu {
            return Err(ConfigError::InertialKnobWithoutImu("keyframes.rules"));
        }
    }
    // IMU samples are kept until the next keyframe: a parked rig with no
    // bound would buffer them, and grow the next IMU edge, without limit.
    // ORB-SLAM3's rules bound it themselves (0.5 s, 0.25 s before
    // initialization).
    if imu
        && policy.rules == KeyframeRules::Kornia
        && max == usize::MAX
        && policy.max_interval_sec.is_none()
    {
        return Err(ConfigError::UnboundedInertialKeyframes);
    }
    Ok(())
}

fn validate_local_ba(config: &LocalBaConfig) -> Result<(), ConfigError> {
    let at = |field| format!("mapping.local_ba.{field}");
    check(
        at("active_keyframes"),
        config.active_keyframes as f64,
        ACTIVE_KEYFRAMES,
    )?;
    check(
        at("max_iterations"),
        config.max_iterations as f64,
        AT_LEAST_ONE,
    )?;
    check(at("initial_lambda"), config.initial_lambda, POSITIVE)?;
    if let BoundaryPrior::Marginal(sigma) = config.boundary {
        // The pose pseudo-prior's information is sigma^-2: it must be finite
        // and positive too (1e-200 overflows it, 1e200 makes it 0).
        for value in [sigma.frozen_pose_sigma_m, sigma.frozen_pose_sigma_rad] {
            check(at("boundary"), value, POSITIVE)?;
            check(at("boundary"), value.powi(-2), POSITIVE)?;
        }
    }
    if let LargeWindow::Enabled {
        active_keyframes,
        max_iterations,
        initial_lambda,
        ..
    } = config.large_window
    {
        // The large reduced system is `15 · active` square, as the window's.
        let active = at("large_window.active_keyframes");
        check(active.clone(), active_keyframes as f64, ACTIVE_KEYFRAMES)?;
        if active_keyframes < config.active_keyframes {
            return Err(ConfigError::InvalidSetting {
                setting: active,
                value: active_keyframes as f64,
                requirement: "at least mapping.local_ba.active_keyframes",
            });
        }
        check(
            at("large_window.max_iterations"),
            max_iterations as f64,
            AT_LEAST_ONE,
        )?;
        check(at("large_window.initial_lambda"), initial_lambda, POSITIVE)?;
    }
    if let OutlierErase::ChiSquare(rule) = config.outlier_erase {
        check(at("outlier_erase"), rule.reprojection_chi2, POSITIVE)?;
        check(at("outlier_erase"), rule.stereo_chi2, POSITIVE)?;
        check(at("outlier_erase"), rule.close_factor, AT_LEAST_ONE)?;
        check(at("outlier_erase"), rule.close_range_m, NON_NEGATIVE)?;
    }
    validate_stereo_depth_sigma(at("stereo_depth_sigma"), config.stereo_depth_sigma)?;
    validate_online_calibration(&config.online_calibration)
}

/// `Disparity` needs a finite, positive pixel noise: anything else would
/// silently weight every depth row at the 0.02 m floor.
fn validate_stereo_depth_sigma(
    setting: String,
    model: StereoDepthSigma,
) -> Result<(), ConfigError> {
    match model {
        StereoDepthSigma::Fixed => Ok(()),
        StereoDepthSigma::Disparity { sigma_px } => check(setting, f64::from(sigma_px), POSITIVE),
    }
}

/// Every online calibration sigma: each is the divisor of a prior row, and
/// its information `sigma^-2` (rotation in radians) enters the solve, so that
/// must be finite and positive too (1e-200 overflows it, 1e200 makes it 0).
fn validate_online_calibration(config: &OnlineCalibrationConfig) -> Result<(), ConfigError> {
    let at = |field| format!("mapping.local_ba.online_calibration.{field}");
    let sigma = |field, value: f64, in_solve: f64| {
        check(at(field), value, POSITIVE)?;
        check(at(field), in_solve.powi(-2), POSITIVE)
    };
    if let Some(prior) = config.camera_rotation {
        let (step, value) = (prior.step_sigma_deg, prior.value_sigma_deg);
        sigma("camera_rotation.step_sigma_deg", step, step.to_radians())?;
        sigma("camera_rotation.value_sigma_deg", value, value.to_radians())?;
    }
    if let Some(prior) = config.camera_focal {
        sigma(
            "camera_focal.step_sigma",
            prior.step_sigma,
            prior.step_sigma,
        )?;
        sigma(
            "camera_focal.value_sigma",
            prior.value_sigma,
            prior.value_sigma,
        )?;
    }
    if let Some(prior) = config.gyro_intrinsics {
        sigma("gyro_intrinsics.sigma", prior.sigma, prior.sigma)?;
    }
    Ok(())
}

fn validate_initialization(config: &TwoViewInitConfig) -> Result<(), ConfigError> {
    let section = "tuning.initialization";
    validate_orb_match(section, "match_config", &config.match_config)?;
    let t = &config.triangulation_config;
    let at = |field| format!("{section}.triangulation_config.{field}");
    check(at("min_parallax_deg"), t.min_parallax_deg, NON_NEGATIVE)?;
    check(at("max_midpoint_gap"), t.max_midpoint_gap, POSITIVE)?;
    check(
        at("max_reprojection_error"),
        t.max_reprojection_error,
        POSITIVE,
    )?;
    check(
        at("cheirality_ambiguity_max"),
        t.cheirality_ambiguity_max,
        UNIT_INTERVAL,
    )
}

fn validate_tracking(tuning: &OrbTuning) -> Result<(), ConfigError> {
    let section = "tuning.map_projection";
    let at = |field| format!("{section}.{field}");
    let projection = &tuning.map_projection;
    validate_orb_match(section, "match_config", &projection.match_config)?;
    let pnp = &projection.pnp;
    check(
        at("pnp.prior_reproj_threshold_px"),
        pnp.prior_reproj_threshold_px,
        POSITIVE,
    )?;
    check(
        at("pnp.final_reproj_threshold_px"),
        pnp.final_reproj_threshold_px,
        POSITIVE,
    )?;
    check(
        at("pnp.robust_scale_sq"),
        pnp.robust_scale_sq.into(),
        POSITIVE,
    )?;
    validate_projection(at("projection"), &projection.projection)?;
    validate_projection(at("local_projection"), &projection.local_projection)?;
    check(
        at("lost_search_scale"),
        projection.lost_search_scale.into(),
        AT_LEAST_ONE,
    )?;
    check(
        at("search_widen_per_sec"),
        projection.search_widen_per_sec.into(),
        NON_NEGATIVE,
    )?;
    check(
        at("min_inliers_with_prediction"),
        projection.min_inliers_with_prediction as f64,
        AT_LEAST_ONE,
    )?;
    check(
        at("geometric_filter_threshold_px"),
        projection.geometric_filter_threshold_px,
        POSITIVE,
    )
}

/// The per-frame estimator settings that read the IMU need it.
fn validate_estimator(tracking: &TrackingConfig, imu: bool) -> Result<(), ConfigError> {
    if let ImuTrustMode::Covariance { search_sigmas } = tracking.imu_trust {
        check("tracking.imu_trust.search_sigmas", search_sigmas, POSITIVE)?;
    }
    if !imu {
        if tracking.pose_inertial != PoseInertial::Off {
            return Err(ConfigError::InertialKnobWithoutImu(
                "tracking.pose_inertial",
            ));
        }
        if tracking.imu_trust != ImuTrustMode::TimeSinceInit {
            return Err(ConfigError::InertialKnobWithoutImu("tracking.imu_trust"));
        }
        if tracking.frame_velocity != FrameVelocity::KeyframeVelocity {
            return Err(ConfigError::InertialKnobWithoutImu(
                "tracking.frame_velocity",
            ));
        }
        // The 20 temporal keyframes are ORB-SLAM3's for IMU sensors
        // (`Tracking.cc:3585`).
        if tracking.local_map != LocalMapRules::Kornia {
            return Err(ConfigError::InertialKnobWithoutImu("tracking.local_map"));
        }
        if tracking.snapback_fix != SnapbackFix::Off {
            return Err(ConfigError::InertialKnobWithoutImu("tracking.snapback_fix"));
        }
    }
    if tracking.snapback_fix != SnapbackFix::Off && tracking.pose_inertial != PoseInertial::Off {
        return Err(ConfigError::SnapbackFixWithPoseInertial);
    }
    if tracking.frame_velocity != FrameVelocity::KeyframeVelocity
        && tracking.pose_inertial != PoseInertial::Off
    {
        return Err(ConfigError::FrameVelocityWithPoseInertial);
    }
    if tracking.pose_inertial_min_inliers != PoseInertialMinInliers::Visual
        && tracking.pose_inertial == PoseInertial::Off
    {
        return Err(ConfigError::PoseInertialMinInliersWithoutSolve);
    }
    Ok(())
}

/// A flow frame built without the map has no descriptors, so it must not
/// reach the lost path, which a late pose-inertial reject sends it to. Its
/// matches index the flow seeds, so the pose gate does not judge it either.
fn validate_lock_free_flow(
    flow: &FlowConfig,
    tracking: &TrackingConfig,
) -> Result<(), ConfigError> {
    let lock_free = flow.kernel.windowed().is_some()
        && matches!(flow.first.pose(), FlowPose::AnalyticGn { .. })
        && flow.first != KltFirst::Off;
    if lock_free && tracking.pose_inertial != PoseInertial::Off {
        return Err(ConfigError::PoseInertialWithLockFreeFlow);
    }
    if lock_free && tracking.snapback_fix != SnapbackFix::Off {
        return Err(ConfigError::SnapbackFixWithLockFreeFlow);
    }
    Ok(())
}

/// A map is young for a few dozen keyframes (the default is 10); a count past
/// this would never grant the grace period.
const MAX_KEYFRAMES_FOR_GRACE: usize = 1000;

fn validate_tracking_loss(config: &TrackingLossConfig) -> Result<(), ConfigError> {
    let recovery = &config.grace;
    let at = |field| format!("tracking_loss.grace.{field}");
    check(
        at("min_keyframes_for_grace"),
        recovery.min_keyframes_for_grace as f64,
        Requirement("in 0..=1000", |v| v <= MAX_KEYFRAMES_FOR_GRACE as f64),
    )?;
    check(
        at("timeout_imu_sec"),
        recovery.timeout_imu_sec,
        NON_NEGATIVE,
    )?;
    check(
        at("timeout_visual_sec"),
        recovery.timeout_visual_sec,
        NON_NEGATIVE,
    )?;
    check(
        at("min_imu_confidence_sec"),
        recovery.min_imu_confidence_sec,
        NON_NEGATIVE,
    )?;
    check(
        at("keyframe_interval_while_lost_sec"),
        recovery.keyframe_interval_while_lost_sec,
        POSITIVE,
    )
}

/// Each relocalization knob is inert without the loop closer's vocabulary.
fn validate_lost_relocalization(
    tracking_loss: &TrackingLossConfig,
    loop_closing: &LoopClosingMode,
) -> Result<(), ConfigError> {
    let relocalization = &tracking_loss.relocalization;
    check(
        "tracking_loss.relocalization.max_jump_m",
        relocalization.max_jump_m,
        POSITIVE,
    )?;
    if loop_closing.is_enabled() {
        return Ok(());
    }
    let inert = if relocalization.while_lost {
        Some("tracking_loss.relocalization.while_lost")
    } else if relocalization.solver != RelocalizationSolver::PrimaryEpnp {
        Some("tracking_loss.relocalization.solver")
    } else if tracking_loss.reseed.relocalize_when_lost {
        Some("tracking_loss.reseed.relocalize_when_lost")
    } else if relocalization.max_jump_m != LostRelocalization::default().max_jump_m {
        Some("tracking_loss.relocalization.max_jump_m")
    } else {
        None
    };
    inert.map_or(Ok(()), |knob| {
        Err(ConfigError::RelocalizationWithoutVocabulary(knob))
    })
}

/// A kept inertial state needs the IMU, and the knobs of a kept re-seed need it kept.
fn validate_recovery(recovery: &RecoveryConfig, imu: bool) -> Result<(), ConfigError> {
    let held = recovery.seed == SeedPlacement::Held;
    if held && !imu {
        return Err(ConfigError::InertialKnobWithoutImu(
            "tracking_loss.reseed.seed",
        ));
    }
    if held && !recovery.keep_inertial {
        return Err(ConfigError::HeldSeedWithoutKeptInertialState);
    }
    if recovery.relocalize_when_lost && !recovery.keep_inertial {
        return Err(ConfigError::LostRelocalizationWithoutKeptInertialState);
    }
    if recovery.own_window_keyframes > 0 && !recovery.keep_inertial {
        return Err(ConfigError::OwnWindowWithoutKeptInertialState);
    }
    if recovery.bridge_bias != BridgeBias::Fixed && !recovery.keep_inertial {
        return Err(ConfigError::BridgeBiasWithoutKeptInertialState);
    }
    if recovery.keep_inertial && !imu {
        return Err(ConfigError::InertialKnobWithoutImu(
            "tracking_loss.reseed.keep_inertial",
        ));
    }
    let at = |field| format!("tracking_loss.reseed.{field}");
    check(
        at("min_seed_points"),
        recovery.min_seed_points as f64,
        AT_LEAST_ONE,
    )?;
    check(
        at("min_cold_start_points"),
        recovery.min_cold_start_points as f64,
        AT_LEAST_ONE,
    )?;
    check(
        at("own_window_keyframes"),
        recovery.own_window_keyframes as f64,
        OWN_WINDOW_KEYFRAMES,
    )?;
    check(
        at("max_coast_speed_mps"),
        recovery.max_coast_speed_mps,
        POSITIVE,
    )
}

fn validate_projection(section: String, config: &ProjectionMatchConfig) -> Result<(), ConfigError> {
    check(
        format!("{section}.min_depth"),
        config.min_depth,
        NON_NEGATIVE,
    )?;
    check(
        format!("{section}.search_radius"),
        config.search_radius.into(),
        POSITIVE,
    )
}

fn validate_orb_match(
    section: &str,
    field: &str,
    config: &OrbMatchConfig,
) -> Result<(), ConfigError> {
    let at = |name| format!("{section}.{field}.{name}");
    check(at("nn_ratio"), config.nn_ratio.into(), OPEN_UNIT_UPPER)?;
    if config.check_orientation {
        check(at("histo_length"), config.histo_length as f64, AT_LEAST_ONE)?;
    }
    Ok(())
}

fn validate_loop_closing(
    mode: &LoopClosingMode,
    sensors: &SensorSelection,
) -> Result<(), ConfigError> {
    if mode
        .vocabulary()
        .is_some_and(|path| path.as_os_str().is_empty())
    {
        return Err(ConfigError::EmptyVocabularyPath);
    }
    // Correcting a visual-only monocular map would apply scale-ambiguous
    // corrections.
    let metric = sensors.cameras != CameraSelection::Mono || sensors.imu;
    if mode.is_enabled() && !metric {
        return Err(ConfigError::LoopClosingWithoutMetricScale);
    }
    match mode.graph().map(|graph| graph.information) {
        Some(LoopGraphInformation::Drift {
            odometry,
            loop_sigma_m,
            loop_sigma_rad,
            loop_cauchy_scale,
        }) => {
            validate_drift_information(&odometry, [loop_sigma_m, loop_sigma_rad, loop_cauchy_scale])
        }
        Some(LoopGraphInformation::ScalarWeights) | None => Ok(()),
    }
}

fn validate_drift_information(
    odometry: &OdometryRandomWalk,
    [loop_sigma_m, loop_sigma_rad, loop_cauchy_scale]: [f64; 3],
) -> Result<(), ConfigError> {
    let at = |field| format!("pipeline.loop_closing.graph.information.{field}");
    check(
        at("odometry.translation_m2_per_m"),
        odometry.translation_m2_per_m,
        NON_NEGATIVE,
    )?;
    check(
        at("odometry.rotation_rad2_per_m"),
        odometry.rotation_rad2_per_m,
        NON_NEGATIVE,
    )?;
    check(at("odometry.floor_m"), odometry.floor_m, SOLVER_POSITIVE)?;
    check(
        at("odometry.floor_rad"),
        odometry.floor_rad,
        SOLVER_POSITIVE,
    )?;
    check(at("loop_sigma_m"), loop_sigma_m, SOLVER_POSITIVE)?;
    check(at("loop_sigma_rad"), loop_sigma_rad, SOLVER_POSITIVE)?;
    check(at("loop_cauchy_scale"), loop_cauchy_scale, SOLVER_POSITIVE)
}

fn validate_correction(config: &LoopClosingConfig) -> Result<(), ConfigError> {
    let section = "tuning.loop_correction";
    let at = |field| format!("{section}.{field}");
    let v = &config.verification;
    validate_orb_match(
        section,
        "verification.descriptor_match",
        &v.descriptor_match,
    )?;
    check(
        at("verification.min_inlier_ratio"),
        v.min_inlier_ratio.into(),
        UNIT_INTERVAL,
    )?;
    check(
        at("verification.max_reprojection_rmse_px"),
        v.max_reprojection_rmse_px.into(),
        POSITIVE,
    )?;
    check(
        at("verification.coverage_rows"),
        v.coverage_rows as f64,
        AT_LEAST_ONE,
    )?;
    check(
        at("verification.coverage_cols"),
        v.coverage_cols as f64,
        AT_LEAST_ONE,
    )?;
    let ransac = &v.pnp_ransac;
    check(
        at("verification.pnp_ransac.max_iterations"),
        ransac.max_iterations as f64,
        AT_LEAST_ONE,
    )?;
    check(
        at("verification.pnp_ransac.threshold"),
        ransac.threshold,
        POSITIVE,
    )?;
    check(
        at("verification.pnp_ransac.confidence"),
        ransac.confidence,
        OPEN_UNIT,
    )?;
    check(
        at("episode.min_consistent_edges"),
        config.episode.min_consistent_edges as f64,
        AT_LEAST_ONE,
    )?;
    if let LoopOdometryGate::Enabled { drift, k_sigma } = config.odometry_gate {
        check(at("odometry_gate.k_sigma"), k_sigma, POSITIVE)?;
        check(
            at("odometry_gate.drift.translation_per_m"),
            drift.translation_per_m,
            NON_NEGATIVE,
        )?;
        check(
            at("odometry_gate.drift.translation_floor_m"),
            drift.translation_floor_m,
            POSITIVE,
        )?;
        check(
            at("odometry_gate.drift.yaw_per_m_rad"),
            drift.yaw_per_m_rad,
            NON_NEGATIVE,
        )?;
        check(
            at("odometry_gate.drift.yaw_floor_rad"),
            drift.yaw_floor_rad,
            POSITIVE,
        )?;
    }
    if let LoopTemporalConsistency::Enabled {
        min_detections,
        max_translation_m,
        max_yaw_rad,
    } = config.temporal_consistency
    {
        check(
            at("temporal_consistency.min_detections"),
            min_detections as f64,
            AT_LEAST_ONE,
        )?;
        check(
            at("temporal_consistency.max_translation_m"),
            max_translation_m,
            POSITIVE,
        )?;
        check(
            at("temporal_consistency.max_yaw_rad"),
            max_yaw_rad,
            POSITIVE,
        )?;
    }
    let fusion = &config.fusion;
    check(
        at("fusion.search_radius_px"),
        fusion.search_radius_px.into(),
        POSITIVE,
    )?;
    check(
        at("fusion.max_reprojection_error_px"),
        fusion.max_reprojection_error_px,
        POSITIVE,
    )?;
    let pgo = &config.optimizer;
    check(
        at("optimizer.loop_edge_weight"),
        pgo.loop_edge_weight.into(),
        POSITIVE,
    )?;
    check(
        at("optimizer.max_iterations"),
        pgo.max_iterations as f64,
        AT_LEAST_ONE,
    )?;
    check(
        at("optimizer.cost_tolerance"),
        pgo.cost_tolerance.into(),
        NON_NEGATIVE,
    )?;
    check(
        at("optimizer.gradient_tolerance"),
        pgo.gradient_tolerance.into(),
        NON_NEGATIVE,
    )?;
    check(
        at("optimizer.initial_lambda"),
        pgo.initial_lambda.into(),
        POSITIVE,
    )
}

impl OfflineBaConfig {
    /// Checks the offline pass's settings on their own.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let at = |field| format!("offline_ba.{field}");
        check(
            at("relative_cost_tolerance"),
            self.relative_cost_tolerance,
            POSITIVE,
        )?;
        check(at("outlier_px"), self.outlier_px, POSITIVE)?;
        check(at("tight_outlier_px"), self.tight_outlier_px, POSITIVE)?;
        if self.tight_outlier_px > self.outlier_px {
            return Err(ConfigError::InvalidSetting {
                setting: at("tight_outlier_px"),
                value: self.tight_outlier_px,
                requirement: "<= offline_ba.outlier_px",
            });
        }
        check(
            at("tighten_from_iteration"),
            self.tighten_from_iteration as f64,
            AT_LEAST_ONE,
        )?;
        check(
            at("outlier_rounds"),
            self.outlier_rounds as f64,
            AT_LEAST_ONE,
        )?;
        if self.measured_noise_last_round && self.outlier_rounds < 2 {
            return Err(ConfigError::InvalidSetting {
                setting: at("outlier_rounds"),
                value: self.outlier_rounds as f64,
                requirement: ">= 2 with offline_ba.measured_noise_last_round",
            });
        }
        check(
            at("landmark_damping_floor"),
            self.landmark_damping_floor,
            OPEN_UNIT_UPPER,
        )?;
        if let Some(noise) = self.imu_noise {
            for (field, value) in [
                ("gyro_noise", noise.gyro_noise),
                ("accel_noise", noise.accel_noise),
                ("gyro_bias_noise", noise.gyro_bias_noise),
                ("accel_bias_noise", noise.accel_bias_noise),
            ] {
                check(format!("offline_ba.imu_noise.{field}"), value, POSITIVE)?;
            }
        }
        check(at("lambda_min"), self.lambda_min, POSITIVE)?;
        if self.lambda_min > LAMBDA_START {
            return Err(ConfigError::InvalidSetting {
                setting: at("lambda_min"),
                value: self.lambda_min,
                requirement: "<= the starting LM damping",
            });
        }
        check(at("threads"), self.threads as f64, SOLVE_THREADS)?;
        check(at("min_parallax_deg"), self.min_parallax_deg, NON_NEGATIVE)?;
        check(
            at("min_landmark_depth_m"),
            self.min_landmark_depth_m,
            NON_NEGATIVE,
        )?;
        if let Some(scale_px) = self.reprojection_cauchy_px {
            check(at("reprojection_cauchy_px"), scale_px, POSITIVE)?;
        }
        if let Some(model) = &self.imu_edge {
            validate_imu_edge(model, self.imu_noise.as_ref())?;
        }
        if let Some(weights) = &self.revisit_edges {
            validate_revisit_edges(weights)?;
        }
        validate_stereo_depth_sigma(at("stereo_depth_sigma"), self.stereo_depth_sigma)?;
        validate_offline_calibration(&self.calibration)
    }
}

/// Sigmas and the Cauchy scale finite and positive, each sigma's
/// information `1 / σ²` finite.
fn validate_revisit_edges(weights: &RevisitEdgeConfig) -> Result<(), ConfigError> {
    let at = |field| format!("offline_ba.revisit_edges.{field}");
    for (field, value, information) in [
        (
            "sigma_rot_deg",
            weights.sigma_rot_deg,
            weights.sigma_rot_deg.to_radians().powi(-2),
        ),
        (
            "sigma_trans_m",
            weights.sigma_trans_m,
            weights.sigma_trans_m.powi(-2),
        ),
    ] {
        check(at(field), value, POSITIVE)?;
        if !information.is_finite() {
            return Err(ConfigError::InvalidSetting {
                setting: at(field),
                value,
                requirement: "large enough that 1 / sigma^2 is finite",
            });
        }
    }
    check(at("cauchy_scale"), weights.cauchy_scale, POSITIVE)
}

/// Chunk length, walks and gravity finite and positive, each walk's
/// information at the in-chunk tie finite (with `noise`, the default walk's
/// too); each whitening `(a, b)` non-negative with `a + b > 0`. A chunk walk
/// needs a chunk length.
fn validate_imu_edge(model: &ImuEdgeModel, noise: Option<&ImuNoise>) -> Result<(), ConfigError> {
    let at = |field: &str| format!("offline_ba.imu_edge.{field}");
    let tie = |field: &str, walk: f64| {
        check(at(field), walk, POSITIVE)?;
        check(at(field), (CHUNK_TIE * walk).powi(-2), POSITIVE)
    };
    if let Some(chunk) = model.bias_chunk_sec {
        check(at("bias_chunk_sec"), chunk, POSITIVE)?;
        if let (None, Some(noise)) = (model.chunk_walk, noise) {
            tie("bias_chunk_sec", noise.gyro_bias_noise * chunk.sqrt())?;
            tie("bias_chunk_sec", noise.accel_bias_noise * chunk.sqrt())?;
        }
    }
    if let Some(walk) = model.chunk_walk {
        if model.bias_chunk_sec.is_none() {
            return Err(ConfigError::InvalidSetting {
                setting: at("chunk_walk"),
                value: walk.gyro,
                requirement: "set with offline_ba.imu_edge.bias_chunk_sec",
            });
        }
        tie("chunk_walk.gyro", walk.gyro)?;
        tie("chunk_walk.accel", walk.accel)?;
    }
    if let Some(w) = model.whitening {
        for (field, (a, b)) in [
            ("whitening.rotation", w.rotation),
            ("whitening.velocity", w.velocity),
            ("whitening.position", w.position),
        ] {
            check(at(field), a, NON_NEGATIVE)?;
            check(at(field), b, NON_NEGATIVE)?;
            check(at(field), a + b, POSITIVE)?;
        }
    }
    if let Some(magnitude) = model.gravity_magnitude {
        check(at("gravity_magnitude"), magnitude, POSITIVE)?;
    }
    Ok(())
}

/// As the online sigmas: each sigma and its information `sigma^-2`
/// (rotation in radians) finite and positive.
fn validate_offline_calibration(config: &OfflineCalibrationConfig) -> Result<(), ConfigError> {
    let at = |field| format!("offline_ba.calibration.{field}");
    check(
        at("time_slices"),
        config.time_slices as f64,
        Requirement("in 1..=64", |v| (1.0..=64.0).contains(&v)),
    )?;
    let sigma = |field, value: f64, in_solve: f64| {
        check(at(field), value, POSITIVE)?;
        check(at(field), in_solve.powi(-2), POSITIVE)
    };
    if let Some(prior) = config.camera_rotation {
        let (step, value) = (prior.step_sigma_deg, prior.value_sigma_deg);
        sigma("camera_rotation.step_sigma_deg", step, step.to_radians())?;
        sigma("camera_rotation.value_sigma_deg", value, value.to_radians())?;
    }
    if let Some(prior) = config.camera_focal {
        let (step, value) = (prior.step_sigma, prior.value_sigma);
        sigma("camera_focal.step_sigma", step, step)?;
        sigma("camera_focal.value_sigma", value, value)?;
    } else if config.camera_lens != CameraLens::Pinhole {
        return Err(ConfigError::CameraLensWithoutFocal);
    }
    if let Some(prior) = config.gyro_intrinsics {
        sigma("gyro_intrinsics.sigma", prior.sigma, prior.sigma)?;
    }
    Ok(())
}

/// A predicate on a finite value, with its description for error messages.
struct Requirement(&'static str, fn(f64) -> bool);

const POSITIVE: Requirement = Requirement("finite and > 0", |v| v > 0.0);
/// The pose-graph solver narrows sigmas and scales, and their reciprocals, to `f32`.
const SOLVER_POSITIVE: Requirement = Requirement(
    "finite and > 0, with a finite non-zero f32 value and reciprocal",
    |v| {
        let (value, reciprocal) = (v as f32, (1.0 / v) as f32);
        value > 0.0 && value.is_finite() && reciprocal > 0.0 && reciprocal.is_finite()
    },
);
const NON_NEGATIVE: Requirement = Requirement("finite and >= 0", |v| v >= 0.0);
const AT_LEAST_ONE: Requirement = Requirement("finite and >= 1", |v| v >= 1.0);
// One chunk of landmarks per thread; more than a machine's cores only adds
// partial systems to sum.
const SOLVE_THREADS: Requirement = Requirement("in [1, 64]", |v| (1.0..=64.0).contains(&v));
const ACTIVE_KEYFRAMES: Requirement = Requirement("in [1, 100]", |v| {
    (1.0..=MAX_ACTIVE_KEYFRAMES as f64).contains(&v)
});
// 1 would open no window: the seed already holds one keyframe.
const OWN_WINDOW_KEYFRAMES: Requirement = Requirement("0 or in [2, 100]", |v| {
    v == 0.0 || (2.0..=100.0).contains(&v)
});
const UNIT_INTERVAL: Requirement = Requirement("in [0, 1]", |v| (0.0..=1.0).contains(&v));
const OPEN_UNIT: Requirement = Requirement("in (0, 1)", |v| v > 0.0 && v < 1.0);
const OPEN_UNIT_UPPER: Requirement = Requirement("in (0, 1]", |v| v > 0.0 && v <= 1.0);

fn check(
    setting: impl Into<String>,
    value: f64,
    requirement: Requirement,
) -> Result<(), ConfigError> {
    let Requirement(description, holds) = requirement;
    if value.is_finite() && holds(value) {
        Ok(())
    } else {
        Err(ConfigError::InvalidSetting {
            setting: setting.into(),
            value,
            requirement: description,
        })
    }
}

/// Cameras a rig can have: an observation's camera index is a `u8`.
const MAX_RIG_CAMERAS: usize = u8::MAX as usize + 1;

impl SensorSelection {
    /// Checks that the source's rig provides every selected sensor.
    pub fn validate_rig(&self, rig: &SensorRig) -> Result<(), ConfigError> {
        if self.cameras == CameraSelection::Stereo && rig.rectified_stereo_baseline_m().is_none() {
            return Err(ConfigError::MissingSensor("stereo cameras"));
        }
        if self.cameras == CameraSelection::Rig && rig.cameras().len() < 2 {
            return Err(ConfigError::MissingSensor("a multi-camera rig"));
        }
        // An observation names its rig camera by a `u8`.
        if self.cameras == CameraSelection::Rig && rig.cameras().len() > MAX_RIG_CAMERAS {
            return Err(ConfigError::InvalidSetting {
                setting: "sensors.cameras".into(),
                value: rig.cameras().len() as f64,
                requirement: "a rig of at most 256 cameras",
            });
        }
        if self.imu && rig.imu.is_none() {
            return Err(ConfigError::MissingSensor("an IMU"));
        }
        Ok(())
    }
}
