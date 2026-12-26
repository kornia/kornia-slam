use std::path::PathBuf;

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_image::ImageSize;
use kornia_sensors::{RigCamera, SensorRig};

use super::*;
use crate::mapping::LocalMappingMode;
use crate::system::ConfigError;
#[cfg(feature = "serde")]
use crate::system::LoadError;
use crate::tracking::{
    KeyframeInsertionStrategy, KeyframePolicy, KeyframeRules, LocalMapRules, Stillness,
};

/// The OrbSlam build helpers as the tests call them, on configurations
/// known to be OrbSlam.
impl SystemConfig {
    fn orb_view(&self) -> crate::system::build::OrbConfig<'_> {
        let Some(orb) = self.orb_config() else {
            unreachable!()
        };
        orb
    }

    pub(crate) fn settings(&self, rig: &SensorRig) -> crate::system::build::SystemSettings {
        self.orb_view().settings(rig)
    }

    pub(crate) fn validate_raw_fisheye(&self, rig: &SensorRig) -> Result<(), ConfigError> {
        self.orb_view().validate_raw_fisheye(rig)
    }

    pub(crate) fn orb_detector(&self) -> kornia_imgproc::features::OrbDetector {
        self.orb_view().orb_detector()
    }
}

fn orb_mut(config: &mut SystemConfig) -> &mut OrbSlamPipeline {
    let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
        unreachable!()
    };
    orb
}

fn with_loop_closing(mode: LoopClosingMode, sensors: SensorSelection) -> SystemConfig {
    let mut config = SystemConfig {
        sensors,
        ..SystemConfig::default()
    };
    orb_mut(&mut config).loop_closing = mode;
    config
}

fn loop_closing() -> LoopClosingMode {
    LoopClosingMode::Enabled {
        vocabulary: PathBuf::from("ORBvoc.txt"),
        graph: LoopGraphSettings::default(),
        execution: LoopClosingExecution::default(),
    }
}

fn sensors(cameras: CameraSelection, imu: bool) -> SensorSelection {
    SensorSelection { cameras, imu }
}

fn camera() -> PinholeCamera {
    PinholeCamera {
        fx: 458.0,
        fy: 457.0,
        cx: 367.0,
        cy: 248.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

const SIZE: ImageSize = ImageSize {
    width: 752,
    height: 480,
};

fn rig() -> SensorRig {
    SensorRig::mono(camera(), SIZE)
}

fn stereo_rig() -> SensorRig {
    SensorRig::rectified_stereo(camera(), SIZE, 0.11)
}

#[test]
fn display_describes_the_pipeline() {
    let stereo = SystemConfig {
        sensors: sensors(CameraSelection::Stereo, false),
        ..SystemConfig::default()
    };
    let mut inertial_loop = with_loop_closing(loop_closing(), sensors(CameraSelection::Mono, true));
    orb_mut(&mut inertial_loop).mapping.execution = LocalMappingMode::Synchronous;
    let mut parallax = SystemConfig::default();
    let keyframes = &mut orb_mut(&mut parallax).keyframes;
    keyframes.max_frames_between = usize::MAX;
    keyframes.insertion = KeyframeInsertionStrategy::Parallax {
        min_parallax_px: 10.0,
    };
    for (config, expected) in [
        (
            SystemConfig::default(),
            "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  tracking
  keyframes: every 3..=8 frames, ref ratio 0.6
  local mapping: asynchronous
",
        ),
        (
            stereo,
            "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  stereo depth: rectified pair, close within 35 baselines
  tracking
  keyframes: every 3..=8 frames, ref ratio 0.6
  local mapping: asynchronous
",
        ),
        (
            inertial_loop,
            "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  IMU integration
  tracking
  keyframes: every 3..=8 frames, ref ratio 0.6
  local mapping: synchronous
  loop closing: ORBvoc.txt (pose graph: w*I)
",
        ),
        (
            parallax,
            "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  tracking
  keyframes: every 3..=unbounded frames, ref ratio 0.6, parallax 10 px
  local mapping: asynchronous
",
        ),
    ] {
        assert_eq!(config.to_string(), expected);
    }
}

#[test]
fn default_pipeline_is_orb_slam() {
    assert!(matches!(
        PipelineDefinition::default(),
        PipelineDefinition::OrbSlam(_)
    ));
    assert_eq!(
        SystemConfig::default().to_string(),
        "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  tracking
  keyframes: every 3..=8 frames, ref ratio 0.6
  local mapping: asynchronous
"
    );
}

fn vio(sensors: SensorSelection, vio: VioPipeline) -> SystemConfig {
    SystemConfig {
        sensors,
        pipeline: PipelineDefinition::Vio(vio),
        ..SystemConfig::default()
    }
}

#[test]
fn a_vio_pipeline_needs_a_rectified_pair_and_takes_an_optional_imu() {
    let stereo_imu = sensors(CameraSelection::Stereo, true);
    assert!(vio(stereo_imu, VioPipeline::default()).validate().is_ok());
    let stereo = sensors(CameraSelection::Stereo, false);
    assert!(vio(stereo, VioPipeline::default()).validate().is_ok());
    for cameras in [CameraSelection::Mono, CameraSelection::Rig] {
        for imu in [true, false] {
            assert!(matches!(
                vio(sensors(cameras, imu), VioPipeline::default()).validate(),
                Err(ConfigError::PipelineNeeds { .. })
            ));
        }
    }
    let explicit = VioPipeline {
        imu_noise: OdometryImuNoise::Explicit(kornia_sensors::imu::ImuNoise {
            gyro_noise: 0.0,
            accel_noise: 2.0e-3,
            gyro_bias_noise: 1.9e-5,
            accel_bias_noise: 3.0e-3,
        }),
        ..VioPipeline::default()
    };
    assert!(matches!(
        vio(stereo_imu, explicit).validate(),
        Err(ConfigError::InvalidSetting { .. })
    ));
    assert!(matches!(
        vio(stereo, explicit).validate(),
        Err(ConfigError::InertialKnobWithoutImu(_))
    ));
}

#[test]
fn a_vio_pipeline_names_itself_in_the_header() {
    let text = vio(
        sensors(CameraSelection::Stereo, true),
        VioPipeline::default(),
    )
    .to_string();
    assert_eq!(
        text,
        "Vio pipeline (config version 1)
  sliding window: rectified stereo pair and IMU, visual Jacobians FirstEstimate, IMU noise from the rig
"
    );
    let text = vio(
        sensors(CameraSelection::Stereo, false),
        VioPipeline::default(),
    )
    .to_string();
    assert_eq!(
        text,
        "Vio pipeline (config version 1)
  sliding window: rectified stereo pair, no IMU, visual Jacobians FirstEstimate
"
    );
}

/// Every window-only flow knob on, at the values the flow tests use.
fn windowed_kernel() -> WindowedFlow {
    WindowedFlow {
        window: 11,
        threads: 3,
        retry: KltRetry::CoarseLevel { max_level: 1 },
        forward_backward: ForwardBackward::Enabled {
            max_round_trip_px: 0.6,
            max_iter: 4,
            every_n_frames: 1,
        },
        refill: TrackRefill::Enabled {
            per_camera: 64,
            min_spacing_px: 23.0,
            refill_below: 0.8,
            border_px: 9,
        },
    }
}

/// Every flow knob on, at the values the flow tests use.
fn windowed_flow() -> FlowConfig {
    FlowConfig {
        first: KltFirst::Enabled(FlowOnlyFrames {
            min_tracks: 30,
            pose: FlowPose::AnalyticGn { max_iter: 3 },
        }),
        prediction: KltPrediction::Disabled,
        gyro_guess: GyroGuess::RotatedRay,
        cameras: FlowCameras::AllCameras,
        adopt_landmarks: true,
        kernel: FlowKernel::WindowedU8(windowed_kernel()),
    }
}

/// `first` with RANSAC PnP poses.
fn flow_first(min_tracks: usize) -> KltFirst {
    KltFirst::Enabled(FlowOnlyFrames {
        min_tracks,
        pose: FlowPose::RansacPnp,
    })
}

fn windowed(kernel: WindowedFlow) -> FlowConfig {
    FlowConfig {
        kernel: FlowKernel::WindowedU8(kernel),
        ..FlowConfig::default()
    }
}

/// A config whose flow is `flow` on `cameras`, with the IMU.
fn with_flow(flow: FlowConfig, cameras: CameraSelection) -> SystemConfig {
    let mut config = SystemConfig {
        sensors: sensors(cameras, true),
        ..SystemConfig::default()
    };
    orb_mut(&mut config).flow = flow;
    config
}

#[test]
fn the_window_only_flow_knobs_default_off() {
    let flow = FlowConfig::default();
    assert_eq!(flow.kernel, FlowKernel::F32);
    assert_eq!(flow.kernel.threads(), 1);
    assert_eq!(flow.cameras, FlowCameras::PrimaryOnly);
    assert_eq!(flow.kernel.window(), 21);
    assert_eq!(flow.kernel.retry(), KltRetry::Off);
    assert_eq!(flow.kernel.forward_backward(), ForwardBackward::Off);
    assert_eq!(flow.kernel.refill(), TrackRefill::Off);
    assert!(!flow.adopt_landmarks);
    assert_eq!(flow.gyro_guess, GyroGuess::Off);
    assert_eq!(flow.first.pose(), FlowPose::RansacPnp);
    assert_eq!(WindowedFlow::default().window, KLT_WINDOW);
    assert_eq!(FixedPointFlow::default().window, KLT_WINDOW);
    let preset = with_flow(windowed_flow(), CameraSelection::Rig);
    assert_eq!(preset.validate(), Ok(()));
    let header = preset.to_string();
    for line in [
        "  klt kernel: window-only fixed-point u8",
        "  flow threads: 3",
        "  klt rig: AllCameras",
        "  klt window: 11",
        "  flow adopts new landmarks",
        "  flow pose: AnalyticGn { max_iter: 3 }",
    ] {
        assert!(header.contains(line), "{line} in {header}");
    }
}

#[test]
fn flow_knob_ranges_are_checked() {
    let refill = |per_camera, min_spacing_px, refill_below| TrackRefill::Enabled {
        per_camera,
        min_spacing_px,
        refill_below,
        border_px: 9,
    };
    let round_trip = |max_round_trip_px, max_iter, every_n_frames| ForwardBackward::Enabled {
        max_round_trip_px,
        max_iter,
        every_n_frames,
    };
    let base = WindowedFlow::default();
    let kernel = |kernel: WindowedFlow| windowed(kernel);
    for (flow, setting) in [
        (
            kernel(WindowedFlow { threads: 0, ..base }),
            "flow.kernel.threads",
        ),
        (
            kernel(WindowedFlow {
                threads: MAX_FLOW_THREADS + 1,
                ..base
            }),
            "flow.kernel.threads",
        ),
        (
            kernel(WindowedFlow { window: 10, ..base }),
            "flow.kernel.window",
        ),
        (
            kernel(WindowedFlow { window: 1, ..base }),
            "flow.kernel.window",
        ),
        (
            kernel(WindowedFlow {
                retry: KltRetry::CoarseLevel { max_level: 0 },
                ..base
            }),
            "flow.kernel.retry.max_level",
        ),
        (
            kernel(WindowedFlow {
                forward_backward: round_trip(0.0, 4, 1),
                ..base
            }),
            "flow.kernel.forward_backward.max_round_trip_px",
        ),
        (
            kernel(WindowedFlow {
                forward_backward: round_trip(f32::NAN, 4, 1),
                ..base
            }),
            "flow.kernel.forward_backward.max_round_trip_px",
        ),
        (
            kernel(WindowedFlow {
                forward_backward: round_trip(0.6, 0, 1),
                ..base
            }),
            "flow.kernel.forward_backward.max_iter",
        ),
        (
            kernel(WindowedFlow {
                forward_backward: round_trip(0.6, 4, 0),
                ..base
            }),
            "flow.kernel.forward_backward.every_n_frames",
        ),
        (
            kernel(WindowedFlow {
                refill: refill(0, 23.0, 0.8),
                ..base
            }),
            "flow.kernel.refill.per_camera",
        ),
        (
            kernel(WindowedFlow {
                refill: refill(48, 0.0, 0.8),
                ..base
            }),
            "flow.kernel.refill.min_spacing_px",
        ),
        (
            kernel(WindowedFlow {
                refill: refill(48, 23.0, 0.0),
                ..base
            }),
            "flow.kernel.refill.refill_below",
        ),
        (
            kernel(WindowedFlow {
                refill: refill(48, 23.0, 1.5),
                ..base
            }),
            "flow.kernel.refill.refill_below",
        ),
        (
            FlowConfig {
                first: KltFirst::Enabled(FlowOnlyFrames {
                    min_tracks: 30,
                    pose: FlowPose::AnalyticGn { max_iter: 0 },
                }),
                ..FlowConfig::default()
            },
            "flow.first.pose.max_iter",
        ),
    ] {
        let config = with_flow(flow, CameraSelection::Rig);
        assert_eq!(invalid_setting(&config).as_deref(), Some(setting));
    }
}

/// The fixed-point pyramid pads every level by the window, so an odd window
/// past the bound must be refused before a system allocates by it; `2^53 + 1`
/// is odd and exact in f64.
#[test]
fn klt_window_is_bounded() {
    let kernels: [fn(usize) -> FlowKernel; 2] = [
        |window| FlowKernel::FixedPointU8(FixedPointFlow { window }),
        |window| {
            FlowKernel::WindowedU8(WindowedFlow {
                window,
                ..WindowedFlow::default()
            })
        },
    ];
    for kernel in kernels {
        let flow = |window| FlowConfig {
            kernel: kernel(window),
            ..FlowConfig::default()
        };
        let config = with_flow(flow(MAX_KLT_WINDOW), CameraSelection::Mono);
        assert_eq!(config.validate(), Ok(()));
        for window in [MAX_KLT_WINDOW + 2, (1 << 53) + 1] {
            let config = with_flow(flow(window), CameraSelection::Mono);
            assert_eq!(
                invalid_setting(&config).as_deref(),
                Some("flow.kernel.window")
            );
        }
    }
}

/// The rules the types cannot carry: they span the flow config and the
/// sensors, or two flow knobs.
#[test]
fn flow_knobs_are_refused_without_the_knobs_they_need() {
    let needs = |knob: &'static str, needs: &'static str| -> Result<(), ConfigError> {
        Err(ConfigError::FlowKnobNeeds { knob, needs })
    };
    let threaded = FlowConfig {
        cameras: FlowCameras::AllCameras,
        ..windowed(WindowedFlow {
            threads: 2,
            ..WindowedFlow::default()
        })
    };
    let on_rig = |flow| with_flow(flow, CameraSelection::Rig).validate();
    assert_eq!(on_rig(threaded), Ok(()));
    assert_eq!(
        on_rig(FlowConfig {
            cameras: FlowCameras::PrimaryOnly,
            ..threaded
        }),
        needs("kernel.threads", "cameras AllCameras on a rig")
    );
    assert_eq!(
        with_flow(threaded, CameraSelection::Mono).validate(),
        needs("kernel.threads", "cameras AllCameras on a rig")
    );
    // Off a rig the knob would track the primary alone, silently.
    let all_cameras = FlowConfig {
        cameras: FlowCameras::AllCameras,
        ..FlowConfig::default()
    };
    for cameras in [CameraSelection::Mono, CameraSelection::Stereo] {
        assert_eq!(
            with_flow(all_cameras, cameras).validate(),
            needs("cameras", "sensors.cameras Rig")
        );
    }
    assert_eq!(on_rig(all_cameras), Ok(()));
    // The full-pyramid kernels read the gyro on the predicted search only.
    let gyro = |kernel, prediction| FlowConfig {
        kernel,
        prediction,
        gyro_guess: GyroGuess::RotatedRay,
        ..FlowConfig::default()
    };
    let predicted = KltPrediction::Enabled {
        max_level: 1,
        max_iter: 10,
    };
    for kernel in [
        FlowKernel::F32,
        FlowKernel::FixedPointU8(FixedPointFlow::default()),
    ] {
        assert_eq!(
            on_rig(gyro(kernel, KltPrediction::Disabled)),
            needs("gyro_guess", "prediction or kernel WindowedU8")
        );
        assert_eq!(on_rig(gyro(kernel, predicted)), Ok(()));
    }
    assert_eq!(
        on_rig(gyro(
            FlowKernel::WindowedU8(WindowedFlow::default()),
            KltPrediction::Disabled
        )),
        Ok(())
    );
    assert_eq!(
        on_rig(FlowConfig {
            kernel: FlowKernel::FixedPointU8(FixedPointFlow { window: 11 }),
            ..FlowConfig::default()
        }),
        Ok(())
    );
}

#[test]
fn flow_threads_need_a_shard_layout_for_the_rig() {
    for (threads, cameras, ok) in [
        (1, 1, true),
        (1, 2, true),
        (2, 2, true),
        (3, 2, true),
        (4, 2, false),
        (2, 1, true),
        (3, 1, false),
    ] {
        let flow = windowed(WindowedFlow {
            threads,
            ..WindowedFlow::default()
        });
        let expected = if ok {
            Ok(())
        } else {
            Err(ConfigError::FlowThreadsForRig { threads, cameras })
        };
        assert_eq!(
            flow.validate_threads(cameras),
            expected,
            "{threads} threads, {cameras} cameras"
        );
    }
}

/// Every optical-flow knob defaults to the behaviour before it existed, and
/// the default configuration prints the same header as before.
#[test]
fn frontend_defaults_reproduce_main() {
    let flow = FlowConfig::default();
    assert_eq!(flow.kernel.lk(), LkKernel::default());
    assert_eq!(flow.kernel.lk(), LkKernel::F32);
    assert_eq!(flow.prediction, KltPrediction::Disabled);
    assert_eq!(flow.first, KltFirst::Off);
    assert_eq!(flow.first, KltFirst::default());
    assert_eq!(
        SystemConfig::default().to_string(),
        "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  tracking
  keyframes: every 3..=8 frames, ref ratio 0.6
  local mapping: asynchronous
"
    );

    let mut flow = SystemConfig::default();
    orb_mut(&mut flow).flow = FlowConfig {
        first: KltFirst::Enabled(FlowOnlyFrames {
            min_tracks: 80,
            pose: FlowPose::RansacPnp,
        }),
        kernel: FlowKernel::FixedPointU8(FixedPointFlow::default()),
        prediction: KltPrediction::Enabled {
            max_level: 1,
            max_iter: 10,
        },
        ..FlowConfig::default()
    };
    assert_eq!(
        flow.to_string(),
        "OrbSlam pipeline (config version 1)
  frontend: ORB, 1000 keypoints
  klt kernel: fixed-point u8
  klt-first: ORB when a keyframe is due, the flow pose is refused or fewer than 80 tracks survive
  klt prediction: levels 0..=1, 10 iterations when trusted
  tracking
  keyframes: every 3..=8 frames, ref ratio 0.6
  local mapping: asynchronous
"
    );
    flow.sensors = sensors(CameraSelection::Rig, false);
    assert!(
        flow.to_string()
            .contains("  klt-first: inactive on a rig, ORB on every frame\n"),
        "{flow}"
    );
    assert!(flow.validate().is_ok());
    orb_mut(&mut flow).flow.prediction = KltPrediction::Enabled {
        max_level: 1,
        max_iter: 0,
    };
    assert_eq!(
        invalid_setting(&flow).as_deref(),
        Some("flow.prediction.max_iter")
    );
    let settings = &mut orb_mut(&mut flow).flow;
    settings.prediction = KltPrediction::Disabled;
    settings.first = KltFirst::Enabled(FlowOnlyFrames {
        min_tracks: 0,
        pose: FlowPose::RansacPnp,
    });
    assert_eq!(
        invalid_setting(&flow).as_deref(),
        Some("flow.first.min_tracks")
    );
}

/// The settings the runtime reads from the default config are the flat
/// fields' defaults before the flow config was typed.
#[test]
fn flow_defaults_reproduce_the_flat_fields() {
    let rig = rig();
    let settings = SystemConfig::default().settings(&rig);
    assert_eq!(
        settings.flow,
        crate::system::build::FlowSettings {
            threads: 1,
            rig: FlowCameras::PrimaryOnly,
            window: 21,
            retry: KltRetry::Off,
            forward_backward: ForwardBackward::Off,
            refill: TrackRefill::Off,
            adopt_landmarks: false,
            gyro_guess: GyroGuess::Off,
            pose: FlowPose::RansacPnp,
        }
    );
    assert_eq!(settings.klt_kernel, LkKernel::F32);
    assert_eq!(settings.klt_min_tracks, None);
    assert_eq!(settings.klt_prediction, None);
}

/// Each typed knob reaches the field the flat one fed.
#[test]
fn each_flow_knob_reaches_its_runtime_field() {
    let rig = rig();
    let mut config = with_flow(windowed_flow(), CameraSelection::Mono);
    orb_mut(&mut config).flow.prediction = KltPrediction::Enabled {
        max_level: 1,
        max_iter: 10,
    };
    let settings = config.settings(&rig);
    let kernel = windowed_kernel();
    assert_eq!(
        settings.flow,
        crate::system::build::FlowSettings {
            threads: kernel.threads,
            rig: FlowCameras::AllCameras,
            window: kernel.window,
            retry: kernel.retry,
            forward_backward: kernel.forward_backward,
            refill: kernel.refill,
            adopt_landmarks: true,
            gyro_guess: GyroGuess::RotatedRay,
            pose: FlowPose::AnalyticGn { max_iter: 3 },
        }
    );
    assert_eq!(settings.klt_kernel, LkKernel::WindowedU8);
    assert_eq!(settings.klt_min_tracks, Some(30));
    assert_eq!(settings.klt_prediction, Some((1, 10)));
    let fixed = FlowKernel::FixedPointU8(FixedPointFlow { window: 15 });
    orb_mut(&mut config).flow.kernel = fixed;
    let settings = config.settings(&rig);
    assert_eq!(settings.klt_kernel, LkKernel::FixedPointU8);
    assert_eq!(settings.flow.window, 15);
    assert_eq!(settings.flow.threads, 1);
    assert_eq!(settings.flow.refill, TrackRefill::Off);
}

#[test]
fn frontend_and_keyframe_settings_are_range_checked() {
    let keypoints = |n_keypoints| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).frontend = FrontendConfig::Orb(OrbFrontendConfig {
            n_keypoints,
            ..OrbFrontendConfig::default()
        });
        config.validate()
    };
    let range = OrbFrontendConfig::N_KEYPOINTS_RANGE;
    for n in [*range.start(), *range.end()] {
        assert_eq!(keypoints(n), Ok(()), "n_keypoints {n}");
    }
    for n in [0, *range.start() - 1, *range.end() + 1] {
        assert!(
            matches!(keypoints(n), Err(ConfigError::KeypointsOutOfRange { value, .. }) if value == n),
            "n_keypoints {n}"
        );
    }

    let gaps = |min, max| {
        let mut config = SystemConfig::default();
        let keyframes = &mut orb_mut(&mut config).keyframes;
        keyframes.min_frames_between = min;
        keyframes.max_frames_between = max;
        config.validate()
    };
    assert_eq!(gaps(8, 8), Ok(()));
    assert_eq!(gaps(1, 2), Ok(()));
    for (min, max) in [(0, 8), (9, 8)] {
        assert_eq!(
            gaps(min, max),
            Err(ConfigError::InvalidKeyframeGaps { min, max })
        );
    }

    let ratio = |ref_ratio| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).keyframes.ref_ratio = ref_ratio;
        config.validate()
    };
    assert_eq!(ratio(0.0), Ok(()));
    assert_eq!(ratio(1.0), Ok(()));
    for ref_ratio in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(ratio(ref_ratio), Err(ConfigError::InvalidRefRatio(_))),
            "ratio {ref_ratio}"
        );
    }

    let parallax = |min_parallax_px: Option<f64>| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).keyframes.insertion = min_parallax_px
            .map(|min_parallax_px| KeyframeInsertionStrategy::Parallax { min_parallax_px })
            .unwrap_or(KeyframeInsertionStrategy::FrameBased);
        invalid_setting(&config)
    };
    assert_eq!(parallax(None), None);
    assert_eq!(parallax(Some(10.0)), None);
    for px in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            parallax(Some(px)).as_deref(),
            Some("keyframes.insertion.min_parallax_px"),
            "parallax {px}"
        );
    }

    let interval = |max_interval_sec| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).keyframes.max_interval_sec = max_interval_sec;
        invalid_setting(&config)
    };
    assert_eq!(interval(Some(0.5)), None);
    for secs in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            interval(Some(secs)).as_deref(),
            Some("keyframes.max_interval_sec"),
            "interval {secs}"
        );
    }
}

/// A parked inertial rig with no keyframe bound would buffer IMU samples, and
/// grow the next IMU edge, for the whole stop.
#[test]
fn an_inertial_system_needs_a_keyframe_bound() {
    let parked = |imu, max_frames_between, max_interval_sec| {
        let mut config = SystemConfig {
            sensors: sensors(CameraSelection::Stereo, imu),
            ..SystemConfig::default()
        };
        let keyframes = &mut orb_mut(&mut config).keyframes;
        keyframes.max_frames_between = max_frames_between;
        keyframes.insertion = KeyframeInsertionStrategy::Parallax {
            min_parallax_px: 10.0,
        };
        keyframes.max_interval_sec = max_interval_sec;
        config.validate()
    };
    assert_eq!(
        parked(true, usize::MAX, None),
        Err(ConfigError::UnboundedInertialKeyframes)
    );
    assert_eq!(parked(true, usize::MAX, Some(0.5)), Ok(()));
    assert_eq!(parked(true, 30, None), Ok(()));
    assert_eq!(parked(false, usize::MAX, None), Ok(()));
}

fn invalid_setting(config: &SystemConfig) -> Option<String> {
    match config.validate() {
        Err(ConfigError::InvalidSetting { setting, .. }) => Some(setting),
        _ => None,
    }
}

/// The local map keeps main's selection by default and is named only when
/// set.
#[test]
fn local_map_defaults_to_kornia_and_prints_nothing() {
    let mut config = SystemConfig::default();
    assert_eq!(
        orb_mut(&mut config).tracking.local_map,
        LocalMapRules::Kornia
    );
    assert!(!config.to_string().contains("local map:"));
    orb_mut(&mut config).tracking.local_map = LocalMapRules::OrbSlam3;
    assert!(
        config.to_string().contains("  local map: OrbSlam3"),
        "{config}"
    );
    // The temporal keyframes are ORB-SLAM3's for IMU sensors.
    assert_eq!(
        config.validate(),
        Err(ConfigError::InertialKnobWithoutImu("tracking.local_map"))
    );
    config.sensors.imu = true;
    assert_eq!(config.validate(), Ok(()));
}

/// The propagated frame velocity is named in the header, needs an IMU and
/// is refused beside a pose-inertial mode, which carries its own velocity.
#[test]
fn the_propagated_frame_velocity_is_named_and_validated() {
    let with = |imu, pose_inertial| {
        let mut config = SystemConfig::default();
        config.sensors.imu = imu;
        let orb = orb_mut(&mut config);
        orb.tracking.frame_velocity = FrameVelocity::PropagatedFromKeyframe;
        orb.tracking.pose_inertial = pose_inertial;
        config
    };
    assert!(
        !SystemConfig::default()
            .to_string()
            .contains("frame velocity")
    );
    let on = with(true, PoseInertial::Off);
    assert_eq!(on.validate(), Ok(()));
    assert!(
        on.to_string()
            .contains("  frame velocity: PropagatedFromKeyframe")
    );
    assert_eq!(
        with(false, PoseInertial::Off).validate(),
        Err(ConfigError::InertialKnobWithoutImu(
            "tracking.frame_velocity"
        ))
    );
    assert_eq!(
        with(true, PoseInertial::OrbSlam3).validate(),
        Err(ConfigError::FrameVelocityWithPoseInertial)
    );
}

/// The snapback fix is named in the header, needs an IMU and is refused
/// beside a pose-inertial mode, of which it is a part.
#[test]
fn the_snapback_fix_is_named_and_validated() {
    let with = |imu, pose_inertial| {
        let mut config = SystemConfig::default();
        config.sensors.imu = imu;
        let orb = orb_mut(&mut config);
        orb.tracking.snapback_fix = SnapbackFix::AnchorNextFrame;
        orb.tracking.pose_inertial = pose_inertial;
        config
    };
    assert!(!SystemConfig::default().to_string().contains("snapback"));
    let on = with(true, PoseInertial::Off);
    assert_eq!(on.validate(), Ok(()));
    assert!(on.to_string().contains("  snapback fix: AnchorNextFrame"));
    assert_eq!(
        with(false, PoseInertial::Off).validate(),
        Err(ConfigError::InertialKnobWithoutImu("tracking.snapback_fix"))
    );
    assert_eq!(
        with(true, PoseInertial::LastKeyframe).validate(),
        Err(ConfigError::SnapbackFixWithPoseInertial)
    );
}

/// Keyframes link every tracked match by default, and the knob is named
/// in the header only when set.
#[test]
fn keyframe_observations_default_to_all_matches_and_print_nothing() {
    use crate::tracking::pose_estimation::map_projection::KeyframeObservations;
    let mut config = SystemConfig::default();
    assert_eq!(
        orb_mut(&mut config).mapping.keyframe_observations,
        KeyframeObservations::AllMatches
    );
    assert!(!config.to_string().contains("keyframe observations"));
    orb_mut(&mut config).mapping.keyframe_observations = KeyframeObservations::PnpInliersClaimed;
    assert!(
        config
            .to_string()
            .contains("  keyframe observations: PnpInliersClaimed"),
        "{config}"
    );
}

/// ORB-SLAM3's rules are its inertial branches; a visual-only run would get
/// the 0.5 s bound `c3`, which ORB-SLAM3 applies only with an IMU.
#[test]
fn orb_slam3_keyframe_rules_need_an_imu_and_a_frame_count() {
    let with = |max_frames, imu| {
        let mut config = SystemConfig::default();
        config.sensors.imu = imu;
        orb_mut(&mut config).keyframes.rules = KeyframeRules::OrbSlam3 { max_frames };
        config
    };
    assert_eq!(with(20, true).validate(), Ok(()));
    assert_eq!(
        with(20, false).validate(),
        Err(ConfigError::InertialKnobWithoutImu("keyframes.rules"))
    );
    assert_eq!(
        invalid_setting(&with(0, true)).as_deref(),
        Some("keyframes.rules.max_frames")
    );
    // c3 bounds the IMU edge, so no Kornia bound is needed.
    let mut unbounded = with(20, true);
    orb_mut(&mut unbounded).keyframes.max_frames_between = usize::MAX;
    assert_eq!(unbounded.validate(), Ok(()));
}

#[test]
fn tracking_loss_defaults_reproduce_the_base() {
    let PipelineDefinition::OrbSlam(orb) = SystemConfig::default().pipeline else {
        unreachable!()
    };
    let grace = orb.tracking_loss.grace;
    assert_eq!(grace.min_keyframes_for_grace, 10);
    assert_eq!(grace.timeout_imu_sec, 5.0);
    assert_eq!(grace.timeout_visual_sec, 0.5);
    assert_eq!(grace.min_imu_confidence_sec, 2.0);
    assert_eq!(grace.keyframe_interval_while_lost_sec, 0.2);
    assert!(!orb.tracking_loss.reseed.relocalize_when_lost);
    assert_eq!(orb.tracking_loss.reseed.own_window_keyframes, 0);
    assert_eq!(orb.tracking_loss.reseed.max_coast_speed_mps, 4.0);
    assert_eq!(
        orb.tracking_loss.keyframes_while_lost,
        crate::tracking::KeyframesWhileLost::Enabled
    );
    let header = SystemConfig::default().to_string();
    assert!(!header.contains("tracking loss"), "{header}");
    assert!(!header.contains("keyframes while lost"), "{header}");
}

/// The coast speed cap is a platform speed: any finite positive one, named
/// in the header only off the walking default.
#[test]
fn the_coast_speed_cap_is_checked_and_named_off_its_default() {
    let mut config = SystemConfig {
        sensors: sensors(CameraSelection::Stereo, true),
        ..SystemConfig::default()
    };
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        orb_mut(&mut config)
            .tracking_loss
            .reseed
            .max_coast_speed_mps = bad;
        assert_eq!(
            invalid_setting(&config).as_deref(),
            Some("tracking_loss.reseed.max_coast_speed_mps"),
            "{bad}"
        );
    }
    orb_mut(&mut config)
        .tracking_loss
        .reseed
        .max_coast_speed_mps = 12.5;
    assert_eq!(config.validate(), Ok(()));
    assert!(
        config.to_string().contains(", coast at most 12.5 m/s\n"),
        "{config}"
    );
}

#[test]
fn the_bridge_bias_defaults_to_the_fixed_sigmas_and_is_named_off_them() {
    use crate::system::BridgeBias;
    let mut config = SystemConfig::default();
    let reseed = &mut orb_mut(&mut config).tracking_loss.reseed;
    assert_eq!(reseed.bridge_bias, BridgeBias::Fixed);
    reseed.bridge_bias = BridgeBias::ImuRandomWalk;
    assert!(
        config.to_string().contains(", bridge bias ImuRandomWalk\n"),
        "{config}"
    );
}

#[test]
fn anchors_while_lost_are_named_in_the_header() {
    let mut config = SystemConfig::default();
    orb_mut(&mut config).tracking_loss.keyframes_while_lost =
        crate::tracking::KeyframesWhileLost::Anchor;
    assert!(
        config
            .to_string()
            .contains("  keyframes while lost: Anchor\n")
    );
}

/// Propagation re-predicts velocities on IMU edges at the factory
/// calibration: it needs an IMU, and not the online calibration.
#[test]
fn a_propagating_merge_needs_an_imu_and_no_online_calibration() {
    use crate::mapping::ba::online_calibration::{OnlineCalibrationConfig, RotationSlicePrior};
    use crate::mapping::map::LocalBaMerge;
    let with = |imu: bool, online_calibration| {
        let mut config = SystemConfig::default();
        config.sensors.cameras = CameraSelection::Stereo;
        config.sensors.imu = imu;
        let local_ba = &mut orb_mut(&mut config).mapping.local_ba;
        local_ba.merge = LocalBaMerge::PropagateToNewer;
        local_ba.online_calibration = online_calibration;
        config
    };
    let off = OnlineCalibrationConfig::default();
    assert_eq!(with(true, off).validate(), Ok(()));
    assert_eq!(
        with(false, off).validate(),
        Err(ConfigError::InertialKnobWithoutImu(
            "mapping.local_ba.merge"
        ))
    );
    let calibrated = OnlineCalibrationConfig {
        camera_rotation: Some(RotationSlicePrior {
            step_sigma_deg: 0.1,
            value_sigma_deg: 1.0,
        }),
        ..off
    };
    assert_eq!(
        with(true, calibrated).validate(),
        Err(ConfigError::PropagatedMergeWithOnlineCalibration)
    );
}

#[test]
fn a_propagating_merge_reaches_the_params_and_the_header() {
    use crate::mapping::map::LocalBaMerge;
    let mut config = SystemConfig::default();
    orb_mut(&mut config).mapping.local_ba.merge = LocalBaMerge::PropagateToNewer;
    assert_eq!(
        config.settings(&rig()).local_ba.merge,
        LocalBaMerge::PropagateToNewer
    );
    assert!(
        config
            .to_string()
            .contains("  local BA merge: PropagateToNewer\n")
    );
}

/// The literals the local BA used before its settings existed: 3 active
/// keyframes (`MAX_ACTIVE_KFS`), a VI-BA cap of 50 iterations from λ 1.
#[test]
fn local_ba_defaults_reproduce_main() {
    let local_ba = LocalBaConfig::default();
    assert_eq!(
        (
            local_ba.active_keyframes,
            local_ba.max_iterations,
            local_ba.initial_lambda
        ),
        (3, 50, 1.0)
    );
    let params = SystemConfig::default().settings(&rig()).local_ba;
    assert_eq!(params, crate::mapping::ba::LocalBaParams::default());
    assert!(!params.newest_marginal);
    assert_eq!(
        local_ba.merge,
        crate::mapping::map::LocalBaMerge::SnapshotOnly
    );
    let header = SystemConfig::default().to_string();
    assert!(!header.contains("local BA"), "{header}");

    let mut set = SystemConfig::default();
    orb_mut(&mut set).mapping.local_ba = LocalBaConfig {
        active_keyframes: 10,
        max_iterations: 10,
        initial_lambda: 1e-4,
        ..LocalBaConfig::default()
    };
    assert!(
        set.to_string().contains(
            "  local BA: 10 active keyframes, 10 iterations from lambda 0.0001, visual information Unit\n"
        ),
        "{set}"
    );
    assert!(set.validate().is_ok());
    assert_eq!(
        LocalBaConfig::default().visual_information,
        crate::mapping::ba::visual_information::VisualInformation::Unit
    );
}

/// The reduced system is `15 · active` square: an `active_keyframes` of 0
/// solves nothing, and one above the cap would allocate without a bound the
/// file states.
#[test]
fn local_ba_settings_out_of_range_are_refused_by_name() {
    let refused = |local_ba: LocalBaConfig| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).mapping.local_ba = local_ba;
        match config.validate() {
            Err(ConfigError::InvalidSetting { setting, .. }) => setting,
            other => panic!("{local_ba:?}: {other:?}"),
        }
    };
    let default = LocalBaConfig::default();
    for active_keyframes in [0, MAX_ACTIVE_KEYFRAMES + 1, usize::MAX] {
        assert_eq!(
            refused(LocalBaConfig {
                active_keyframes,
                ..default
            }),
            "mapping.local_ba.active_keyframes"
        );
    }
    assert_eq!(
        refused(LocalBaConfig {
            max_iterations: 0,
            ..default
        }),
        "mapping.local_ba.max_iterations"
    );
    for initial_lambda in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            refused(LocalBaConfig {
                initial_lambda,
                ..default
            }),
            "mapping.local_ba.initial_lambda"
        );
    }
    let mut largest = SystemConfig::default();
    orb_mut(&mut largest).mapping.local_ba.active_keyframes = MAX_ACTIVE_KEYFRAMES;
    assert!(largest.validate().is_ok());
}

/// The scaled edge is the default and out of the header; `Marginal` is
/// named, needs an IMU, and refuses a sigma that is not finite and positive.
#[test]
fn the_marginal_boundary_is_named_in_the_header_and_range_checked() {
    use crate::mapping::ba::marginalization::{BoundaryPrior, FrozenPoseSigma};
    assert_eq!(LocalBaConfig::default().boundary, BoundaryPrior::ScaledEdge);
    let with = |boundary, imu| {
        let mut config = SystemConfig::default();
        config.sensors.cameras = CameraSelection::Stereo;
        config.sensors.imu = imu;
        orb_mut(&mut config).mapping.local_ba.boundary = boundary;
        config
    };
    assert!(
        !with(BoundaryPrior::ScaledEdge, true)
            .to_string()
            .contains("local BA boundary")
    );
    let marginal = BoundaryPrior::Marginal(FrozenPoseSigma::default());
    let on = with(marginal, true);
    assert_eq!(on.validate(), Ok(()));
    assert!(
        on.to_string()
            .contains("  local BA boundary: Marginal(FrozenPoseSigma {"),
        "{on}"
    );
    assert_eq!(
        with(marginal, false).validate(),
        Err(ConfigError::InertialKnobWithoutImu(
            "mapping.local_ba.boundary"
        ))
    );
    // 1e-200 overflows the information sigma^-2, 1e200 makes it 0.
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-200, 1e200] {
        for pose_sigma in [
            FrozenPoseSigma {
                frozen_pose_sigma_m: sigma,
                ..FrozenPoseSigma::default()
            },
            FrozenPoseSigma {
                frozen_pose_sigma_rad: sigma,
                ..FrozenPoseSigma::default()
            },
        ] {
            assert!(matches!(
                with(BoundaryPrior::Marginal(pose_sigma), true).validate(),
                Err(ConfigError::InvalidSetting { setting, .. })
                    if setting == "mapping.local_ba.boundary"
            ));
        }
    }
}

/// Online calibration is off by default and out of the header; on, it is
/// named, needs an IMU, and every sigma is checked by name.
#[test]
fn online_calibration_is_off_by_default_and_checked() {
    use crate::mapping::ba::online_calibration::{
        FocalSlicePrior, GyroIntrinsicsPrior, OnlineCalibrationConfig, RotationSlicePrior,
    };
    let default = LocalBaConfig::default().online_calibration;
    assert_eq!(default, OnlineCalibrationConfig::default());
    assert!(!default.is_enabled());
    assert_eq!(
        LocalBaConfig::default().params().online_calibration,
        default
    );
    let with = |online_calibration, imu| {
        let mut config = SystemConfig::default();
        config.sensors.cameras = CameraSelection::Stereo;
        config.sensors.imu = imu;
        orb_mut(&mut config).mapping.local_ba.online_calibration = online_calibration;
        config
    };
    assert!(
        !with(default, true)
            .to_string()
            .contains("online calibration")
    );
    let rotation = RotationSlicePrior {
        step_sigma_deg: 0.05,
        value_sigma_deg: 1.0,
    };
    let focal = FocalSlicePrior {
        step_sigma: 5e-4,
        value_sigma: 0.01,
    };
    let gyro = GyroIntrinsicsPrior { sigma: 0.005 };
    let all = OnlineCalibrationConfig {
        camera_rotation: Some(rotation),
        camera_focal: Some(focal),
        gyro_intrinsics: Some(gyro),
    };
    let on = with(all, true);
    assert_eq!(on.validate(), Ok(()));
    assert!(
        on.to_string()
            .contains("  local BA online calibration: OnlineCalibrationConfig {"),
        "{on}"
    );
    let ba = LocalBaConfig {
        online_calibration: all,
        ..LocalBaConfig::default()
    };
    assert_eq!(ba.params().online_calibration, all);
    for one in [
        OnlineCalibrationConfig {
            camera_rotation: Some(rotation),
            ..default
        },
        OnlineCalibrationConfig {
            camera_focal: Some(focal),
            ..default
        },
        OnlineCalibrationConfig {
            gyro_intrinsics: Some(gyro),
            ..default
        },
    ] {
        assert_eq!(
            with(one, false).validate(),
            Err(ConfigError::InertialKnobWithoutImu(
                "mapping.local_ba.online_calibration"
            ))
        );
    }
    let field = "mapping.local_ba.online_calibration.";
    // A prior's information is sigma^-2: 1e-200 overflows it, 1e200 makes it 0.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-200, 1e200] {
        for (config, name) in [
            (
                OnlineCalibrationConfig {
                    camera_rotation: Some(RotationSlicePrior {
                        step_sigma_deg: bad,
                        ..rotation
                    }),
                    ..all
                },
                "camera_rotation.step_sigma_deg",
            ),
            (
                OnlineCalibrationConfig {
                    camera_rotation: Some(RotationSlicePrior {
                        value_sigma_deg: bad,
                        ..rotation
                    }),
                    ..all
                },
                "camera_rotation.value_sigma_deg",
            ),
            (
                OnlineCalibrationConfig {
                    camera_focal: Some(FocalSlicePrior {
                        step_sigma: bad,
                        ..focal
                    }),
                    ..all
                },
                "camera_focal.step_sigma",
            ),
            (
                OnlineCalibrationConfig {
                    camera_focal: Some(FocalSlicePrior {
                        value_sigma: bad,
                        ..focal
                    }),
                    ..all
                },
                "camera_focal.value_sigma",
            ),
            (
                OnlineCalibrationConfig {
                    gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: bad }),
                    ..all
                },
                "gyro_intrinsics.sigma",
            ),
        ] {
            assert_eq!(
                invalid_setting(&with(config, true)),
                Some(format!("{field}{name}")),
                "{name} = {bad}"
            );
        }
    }
}

/// The large window is off by default and out of the header; on, it is
/// named, needs an IMU, and its `active_keyframes` is capped as the window's
/// and not below it.
#[test]
fn the_large_window_is_named_in_the_header_and_range_checked() {
    use crate::mapping::ba::LargeWindow;
    assert_eq!(LocalBaConfig::default().large_window, LargeWindow::Off);
    let enabled = |active_keyframes, max_iterations, initial_lambda| LargeWindow::Enabled {
        min_tracked_inliers: 100,
        active_keyframes,
        max_iterations,
        initial_lambda,
    };
    let with_imu = |large_window, imu| {
        let mut config = SystemConfig::default();
        config.sensors.cameras = CameraSelection::Stereo;
        config.sensors.imu = imu;
        orb_mut(&mut config).mapping.local_ba.large_window = large_window;
        config
    };
    let with = |large_window| with_imu(large_window, true);
    assert!(!with(LargeWindow::Off).to_string().contains("large window"));
    let on = with(enabled(25, 4, 1e-2));
    assert_eq!(on.validate(), Ok(()));
    // VI-BA only: without an IMU it would be a no-op the header still names.
    assert_eq!(
        with_imu(enabled(25, 4, 1e-2), false).validate(),
        Err(ConfigError::InertialKnobWithoutImu(
            "mapping.local_ba.large_window"
        ))
    );
    assert!(
        on.to_string().contains(
            "  local BA large window: Enabled { min_tracked_inliers: 100, active_keyframes: 25,"
        ),
        "{on}"
    );
    assert_eq!(
        with(enabled(MAX_ACTIVE_KEYFRAMES, 4, 1e-2)).validate(),
        Ok(())
    );
    let refused = |large_window| match with(large_window).validate() {
        Err(ConfigError::InvalidSetting { setting, .. }) => setting,
        other => panic!("{large_window:?}: {other:?}"),
    };
    // Below the default window's 3, zero, above the cap.
    for active in [2, 0, MAX_ACTIVE_KEYFRAMES + 1, usize::MAX] {
        assert_eq!(
            refused(enabled(active, 4, 1e-2)),
            "mapping.local_ba.large_window.active_keyframes"
        );
    }
    assert_eq!(
        refused(enabled(25, 0, 1e-2)),
        "mapping.local_ba.large_window.max_iterations"
    );
    for lambda in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            refused(enabled(25, 4, lambda)),
            "mapping.local_ba.large_window.initial_lambda"
        );
    }
}

/// The erase is off by default and out of the header; on, it is named, needs
/// an IMU, and its thresholds are range checked.
#[test]
fn the_outlier_erase_is_named_in_the_header_and_range_checked() {
    use crate::mapping::ba::outlier_erase::{ChiSquareErase, OutlierErase};
    assert_eq!(LocalBaConfig::default().outlier_erase, OutlierErase::Off);
    let with = |outlier_erase, imu| {
        let mut config = SystemConfig::default();
        config.sensors.cameras = CameraSelection::Stereo;
        config.sensors.imu = imu;
        orb_mut(&mut config).mapping.local_ba.outlier_erase = outlier_erase;
        config
    };
    assert!(
        !with(OutlierErase::Off, true)
            .to_string()
            .contains("outlier erase")
    );
    let on = with(OutlierErase::ChiSquare(ChiSquareErase::default()), true);
    assert_eq!(on.validate(), Ok(()));
    assert!(
        on.to_string().contains(
            "  local BA outlier erase: ChiSquare(ChiSquareErase { reprojection_chi2: 5.991,"
        ),
        "{on}"
    );
    assert_eq!(
        with(OutlierErase::ChiSquare(ChiSquareErase::default()), false).validate(),
        Err(ConfigError::InertialKnobWithoutImu(
            "mapping.local_ba.outlier_erase"
        ))
    );
    let default = ChiSquareErase::default();
    for rule in [
        ChiSquareErase {
            reprojection_chi2: 0.0,
            ..default
        },
        ChiSquareErase {
            stereo_chi2: f64::NAN,
            ..default
        },
        ChiSquareErase {
            close_factor: 0.5,
            ..default
        },
        ChiSquareErase {
            close_range_m: -1.0,
            ..default
        },
    ] {
        assert_eq!(
            invalid_setting(&with(OutlierErase::ChiSquare(rule), true)).as_deref(),
            Some("mapping.local_ba.outlier_erase"),
            "{rule:?}"
        );
    }
}

/// The literals the base used before the knobs existed: relocalization only
/// while the IMU is not trusted, EPnP, and `RELOCALIZATION_MAX_JUMP_M`.
#[test]
fn relocalization_defaults_reproduce_the_base() {
    use crate::tracking::relocalization::{RelocalizationConfig, RelocalizationSolver};
    let PipelineDefinition::OrbSlam(orb) = SystemConfig::default().pipeline else {
        unreachable!()
    };
    let relocalization = orb.tracking_loss.relocalization;
    assert!(!relocalization.while_lost);
    assert_eq!(relocalization.solver, RelocalizationSolver::PrimaryEpnp);
    assert_eq!(relocalization.max_jump_m, 0.5);
    assert_eq!(
        RelocalizationConfig::default().solver,
        RelocalizationSolver::PrimaryEpnp
    );
    let header = SystemConfig::default().to_string();
    assert!(!header.contains("relocalization"), "{header}");
}

#[test]
fn relocalization_knobs_need_loop_closing() {
    use crate::tracking::relocalization::RelocalizationSolver;
    type Knob = (&'static str, fn(&mut OrbSlamPipeline));
    let knobs: [Knob; 4] = [
        ("tracking_loss.relocalization.max_jump_m", |orb| {
            orb.tracking_loss.relocalization.max_jump_m = 0.3;
        }),
        ("tracking_loss.relocalization.while_lost", |orb| {
            orb.tracking_loss.relocalization.while_lost = true;
        }),
        ("tracking_loss.relocalization.solver", |orb| {
            orb.tracking_loss.relocalization.solver = RelocalizationSolver::RigAp3p;
        }),
        ("tracking_loss.relocalization.solver", |orb| {
            orb.tracking_loss.relocalization.solver = RelocalizationSolver::PrimaryAp3p;
        }),
    ];
    let stereo = sensors(CameraSelection::Stereo, false);
    for (knob, set) in knobs {
        let mut without = with_loop_closing(LoopClosingMode::Disabled, stereo);
        set(orb_mut(&mut without));
        assert_eq!(
            without.validate(),
            Err(ConfigError::RelocalizationWithoutVocabulary(knob))
        );
        let mut with = with_loop_closing(loop_closing(), stereo);
        set(orb_mut(&mut with));
        assert_eq!(with.validate(), Ok(()), "{knob}");
        assert!(with.to_string().contains("  relocalization: "), "{knob}");
    }
    for mode in [LoopClosingMode::Disabled, loop_closing()] {
        assert_eq!(with_loop_closing(mode, stereo).validate(), Ok(()));
    }
}

#[test]
fn the_relocalization_jump_bound_must_be_positive() {
    for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).tracking_loss.relocalization.max_jump_m = bad;
        assert_eq!(
            invalid_setting(&config).as_deref(),
            Some("tracking_loss.relocalization.max_jump_m"),
            "{bad}"
        );
    }
}

#[test]
fn keyframes_stillness_defaults_to_off() {
    assert_eq!(KeyframePolicy::default().stillness, Stillness::Off);
    let PipelineDefinition::OrbSlam(orb) = SystemConfig::default().pipeline else {
        unreachable!()
    };
    assert_eq!(orb.keyframes.stillness, Stillness::Off);
    let header = SystemConfig::default().to_string();
    assert!(!header.contains("stillness"), "{header}");
    let mut observe = SystemConfig::default();
    orb_mut(&mut observe).keyframes.stillness = Stillness::Observe;
    let line =
        "  stillness: Observe (99.9 %, 0.5 s IMU chunks, heartbeat 3 s settled, 0.5 s before)\n";
    assert_eq!(observe.to_string().replacen(line, "", 1), header);
}

/// Under `Gate` a still frame defers the time bound to the heartbeat, so
/// the header calls it an ask rather than a ceiling.
#[test]
fn the_time_bound_under_gate_is_printed_as_an_ask() {
    let mut config = SystemConfig::default();
    orb_mut(&mut config).keyframes.max_interval_sec = Some(0.5);
    assert!(config.to_string().contains(", at most 0.5 s apart\n"));
    orb_mut(&mut config).keyframes.stillness = Stillness::Gate;
    let header = config.to_string();
    assert!(header.contains(", a time ask after 0.5 s\n"), "{header}");
    assert!(!header.contains("at most"), "{header}");
}

#[test]
fn the_reseed_defaults_start_cold_and_print_nothing() {
    use crate::system::{RecoveryConfig, SeedPlacement};
    let reseed = RecoveryConfig::default();
    assert!(!reseed.keep_inertial);
    assert_eq!(reseed.seed, SeedPlacement::CoastedIfPlausible);
    assert_eq!(reseed.min_seed_points, 50);
    assert_eq!(reseed.min_cold_start_points, 50);
    assert!(!SystemConfig::default().to_string().contains("re-seed"));
}

#[test]
fn a_kept_inertial_state_needs_the_imu_and_a_held_seed_needs_it_kept() {
    use crate::system::SeedPlacement;
    let with = |imu: bool, keep: bool, seed: SeedPlacement| {
        let mut config = SystemConfig::default();
        config.sensors.cameras = CameraSelection::Stereo;
        config.sensors.imu = imu;
        let reseed = &mut orb_mut(&mut config).tracking_loss.reseed;
        reseed.keep_inertial = keep;
        reseed.seed = seed;
        config.validate()
    };
    assert_eq!(with(true, true, SeedPlacement::Held), Ok(()));
    assert_eq!(
        with(false, true, SeedPlacement::CoastedIfPlausible),
        Err(ConfigError::InertialKnobWithoutImu(
            "tracking_loss.reseed.keep_inertial"
        ))
    );
    assert_eq!(
        with(false, true, SeedPlacement::Held),
        Err(ConfigError::InertialKnobWithoutImu(
            "tracking_loss.reseed.seed"
        ))
    );
    assert_eq!(
        with(true, false, SeedPlacement::Held),
        Err(ConfigError::HeldSeedWithoutKeptInertialState)
    );
    for name in ["min_seed_points", "min_cold_start_points"] {
        let mut config = SystemConfig::default();
        let reseed = &mut orb_mut(&mut config).tracking_loss.reseed;
        match name {
            "min_seed_points" => reseed.min_seed_points = 0,
            _ => reseed.min_cold_start_points = 0,
        }
        assert_eq!(
            invalid_setting(&config),
            Some(format!("tracking_loss.reseed.{name}"))
        );
    }
}

/// The own window holds a kept re-seed, so it needs the inertial state
/// kept, and is bounded so it lifts.
#[test]
fn the_bridge_bias_needs_a_kept_inertial_state() {
    use crate::system::BridgeBias;
    let with = |keep: bool, bridge_bias| {
        let mut config = SystemConfig {
            sensors: sensors(CameraSelection::Stereo, true),
            ..SystemConfig::default()
        };
        let reseed = &mut orb_mut(&mut config).tracking_loss.reseed;
        reseed.keep_inertial = keep;
        reseed.bridge_bias = bridge_bias;
        config.validate()
    };
    assert_eq!(with(true, BridgeBias::ImuRandomWalk), Ok(()));
    assert_eq!(with(false, BridgeBias::Fixed), Ok(()));
    assert_eq!(
        with(false, BridgeBias::ImuRandomWalk),
        Err(ConfigError::BridgeBiasWithoutKeptInertialState)
    );
}

#[test]
fn the_own_window_needs_a_kept_inertial_state_and_at_most_100_keyframes() {
    let with = |keep: bool, own: usize| {
        let mut config = SystemConfig {
            sensors: sensors(CameraSelection::Stereo, true),
            ..SystemConfig::default()
        };
        let reseed = &mut orb_mut(&mut config).tracking_loss.reseed;
        reseed.keep_inertial = keep;
        reseed.own_window_keyframes = own;
        config
    };
    assert_eq!(with(true, 100).validate(), Ok(()));
    assert_eq!(
        with(false, 3).validate(),
        Err(ConfigError::OwnWindowWithoutKeptInertialState)
    );
    assert_eq!(with(true, 2).validate(), Ok(()));
    for own in [1, 101] {
        assert_eq!(
            invalid_setting(&with(true, own)),
            Some("tracking_loss.reseed.own_window_keyframes".to_string())
        );
    }
    let header = with(true, 3).to_string();
    assert!(
        header.contains("(50 cold), own window 3 keyframes\n"),
        "{header}"
    );
}

/// The knob runs only on the frames of a kept re-seed and draws its
/// candidates from loop closing's keyframe database, so it is refused
/// without either.
#[test]
fn relocalization_when_lost_needs_a_vocabulary_and_a_kept_inertial_state() {
    let with = |mode: LoopClosingMode, keep: bool| {
        let mut config = with_loop_closing(mode, sensors(CameraSelection::Stereo, true));
        let reseed = &mut orb_mut(&mut config).tracking_loss.reseed;
        reseed.keep_inertial = keep;
        reseed.relocalize_when_lost = true;
        config
    };
    assert_eq!(with(loop_closing(), true).validate(), Ok(()));
    assert_eq!(
        with(LoopClosingMode::Disabled, true).validate(),
        Err(ConfigError::RelocalizationWithoutVocabulary(
            "tracking_loss.reseed.relocalize_when_lost"
        ))
    );
    assert_eq!(
        with(loop_closing(), false).validate(),
        Err(ConfigError::LostRelocalizationWithoutKeptInertialState)
    );
    let header = with(loop_closing(), true).to_string();
    assert!(
        header.contains("(50 cold), relocalizes when lost\n"),
        "{header}"
    );
    let mut kept = with(loop_closing(), true);
    orb_mut(&mut kept).tracking_loss.reseed.relocalize_when_lost = false;
    assert!(!kept.to_string().contains("relocalizes"));
}

#[test]
fn negative_or_nan_grace_settings_are_refused_by_name() {
    type Field = fn(&mut TrackingLossRecoveryPolicy) -> &mut f64;
    let fields: [(&str, Field); 4] = [
        ("timeout_imu_sec", |g| &mut g.timeout_imu_sec),
        ("timeout_visual_sec", |g| &mut g.timeout_visual_sec),
        ("min_imu_confidence_sec", |g| &mut g.min_imu_confidence_sec),
        ("keyframe_interval_while_lost_sec", |g| {
            &mut g.keyframe_interval_while_lost_sec
        }),
    ];
    for (name, field) in fields {
        for value in [-1.0, f64::NAN, f64::INFINITY] {
            let mut config = SystemConfig::default();
            *field(&mut orb_mut(&mut config).tracking_loss.grace) = value;
            assert_eq!(
                invalid_setting(&config),
                Some(format!("tracking_loss.grace.{name}")),
                "{value}"
            );
        }
    }
    let mut config = SystemConfig::default();
    orb_mut(&mut config)
        .tracking_loss
        .grace
        .keyframe_interval_while_lost_sec = 0.0;
    assert_eq!(
        invalid_setting(&config).as_deref(),
        Some("tracking_loss.grace.keyframe_interval_while_lost_sec")
    );
}

/// A map is young below a few dozen keyframes; a count past 1000 never
/// grants the grace period on any run (`usize::MAX` reads as "always reset").
#[test]
fn a_keyframe_count_for_grace_past_1000_is_refused() {
    for (value, refused) in [(0, false), (1000, false), (1001, true), (usize::MAX, true)] {
        let mut config = SystemConfig::default();
        orb_mut(&mut config)
            .tracking_loss
            .grace
            .min_keyframes_for_grace = value;
        assert_eq!(
            invalid_setting(&config).as_deref(),
            refused.then_some("tracking_loss.grace.min_keyframes_for_grace"),
            "{value}"
        );
    }
}

#[test]
fn the_covariance_imu_trust_needs_the_imu_and_a_positive_sigma_count() {
    use crate::inertial::trust::ImuTrustMode;
    let with = |imu: bool, search_sigmas: f64| {
        let mut config = SystemConfig::default();
        config.sensors.imu = imu;
        orb_mut(&mut config).tracking.imu_trust = ImuTrustMode::Covariance { search_sigmas };
        config.validate()
    };
    assert_eq!(with(true, 3.0), Ok(()));
    assert_eq!(
        with(false, 3.0),
        Err(ConfigError::InertialKnobWithoutImu("tracking.imu_trust"))
    );
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            with(true, bad),
            Err(ConfigError::InvalidSetting { setting, .. })
                if setting == "tracking.imu_trust.search_sigmas"
        ));
    }
    let PipelineDefinition::OrbSlam(orb) = SystemConfig::default().pipeline else {
        unreachable!()
    };
    assert_eq!(orb.tracking.imu_trust, ImuTrustMode::TimeSinceInit);
}

#[test]
fn the_pose_inertial_solve_needs_the_imu_and_its_bar_needs_the_solve() {
    let with = |imu: bool, mode: PoseInertial, bar: PoseInertialMinInliers| {
        let mut config = SystemConfig::default();
        config.sensors.imu = imu;
        let tracking = &mut orb_mut(&mut config).tracking;
        tracking.pose_inertial = mode;
        tracking.pose_inertial_min_inliers = bar;
        config.validate()
    };
    use PoseInertialMinInliers::{Visual, WithPrediction};
    assert_eq!(with(true, PoseInertial::OrbSlam3, WithPrediction), Ok(()));
    assert_eq!(
        with(false, PoseInertial::LastKeyframe, Visual),
        Err(ConfigError::InertialKnobWithoutImu(
            "tracking.pose_inertial"
        ))
    );
    assert_eq!(
        with(true, PoseInertial::Off, WithPrediction),
        Err(ConfigError::PoseInertialMinInliersWithoutSolve)
    );

    let mut config = SystemConfig::default();
    config.sensors.imu = true;
    let orb = orb_mut(&mut config);
    orb.tracking.pose_inertial = PoseInertial::OrbSlam3;
    orb.flow = FlowConfig {
        first: KltFirst::Enabled(FlowOnlyFrames {
            min_tracks: 30,
            pose: FlowPose::AnalyticGn { max_iter: 5 },
        }),
        ..windowed(WindowedFlow::default())
    };
    assert_eq!(
        config.validate(),
        Err(ConfigError::PoseInertialWithLockFreeFlow)
    );
    // The snapback solve is a pose-inertial solve too.
    let orb = orb_mut(&mut config);
    orb.tracking.pose_inertial = PoseInertial::Off;
    orb.tracking.snapback_fix = SnapbackFix::AnchorNextFrame;
    assert_eq!(
        config.validate(),
        Err(ConfigError::SnapbackFixWithLockFreeFlow)
    );
    orb_mut(&mut config).flow.first = flow_first(30);
    assert_eq!(config.validate(), Ok(()));
}

#[test]
fn the_default_gate_rejects() {
    use crate::tracking::pose_gate::{InnovationGate, InnovationMode, PoseGate};
    let PipelineDefinition::OrbSlam(orb) = SystemConfig::default().pipeline else {
        unreachable!()
    };
    assert_eq!(
        orb.tracking_loss.pose_gate,
        PoseGate::Innovation(InnovationGate {
            mode: InnovationMode::Reject
        })
    );
    assert_eq!(InnovationMode::default(), InnovationMode::Reject);
    assert!(!SystemConfig::default().to_string().contains("pose gate"));
}

#[test]
fn the_innovation_pose_gate_is_inert_without_the_imu() {
    use crate::tracking::pose_gate::{InnovationGate, InnovationMode, PoseGate};
    for mode in [InnovationMode::Observe, InnovationMode::Reject] {
        let mut config = SystemConfig::default();
        config.sensors.imu = false;
        orb_mut(&mut config).tracking_loss.pose_gate =
            PoseGate::Innovation(InnovationGate { mode });
        assert_eq!(config.validate(), Ok(()));
    }
}

#[test]
fn settings_are_range_checked() {
    let mut config = SystemConfig::default();
    let orb = orb_mut(&mut config);
    orb.frontend = FrontendConfig::Orb(OrbFrontendConfig {
        stereo_close_depth: StereoCloseDepth::Metres(-1.0),
        ..OrbFrontendConfig::default()
    });
    assert_eq!(
        invalid_setting(&config).as_deref(),
        Some("frontend.stereo_close_depth")
    );

    let mut config = SystemConfig::default();
    orb_mut(&mut config)
        .tuning
        .initialization
        .match_config
        .nn_ratio = 0.0;
    assert_eq!(
        invalid_setting(&config).as_deref(),
        Some("tuning.initialization.match_config.nn_ratio")
    );

    let mut config = SystemConfig::default();
    orb_mut(&mut config)
        .tuning
        .map_projection
        .local_projection
        .search_radius = f32::NAN;
    assert_eq!(
        invalid_setting(&config).as_deref(),
        Some("tuning.map_projection.local_projection.search_radius")
    );

    // Loop-correction tuning only matters, and is only checked, with loop
    // closing enabled.
    let mut config = with_loop_closing(loop_closing(), sensors(CameraSelection::Stereo, false));
    orb_mut(&mut config)
        .tuning
        .loop_correction
        .verification
        .pnp_ransac
        .confidence = 1.0;
    assert_eq!(
        invalid_setting(&config).as_deref(),
        Some("tuning.loop_correction.verification.pnp_ransac.confidence")
    );
    orb_mut(&mut config).loop_closing = LoopClosingMode::Disabled;
    assert_eq!(config.validate(), Ok(()));
}

#[test]
fn loop_graph_information_is_range_checked() {
    use crate::loop_closure::OdometryRandomWalk;
    let with = |information| {
        with_loop_closing(
            LoopClosingMode::Enabled {
                vocabulary: PathBuf::from("ORBvoc.txt"),
                graph: LoopGraphSettings { information },
                execution: LoopClosingExecution::default(),
            },
            sensors(CameraSelection::Stereo, false),
        )
    };
    let drift = |edit: fn(&mut OdometryRandomWalk, &mut [f64; 3])| {
        let mut odometry = OdometryRandomWalk {
            translation_m2_per_m: 0.0145,
            rotation_rad2_per_m: 2.7e-6,
            floor_m: 0.001,
            floor_rad: 1e-4,
        };
        let mut loop_values = [0.10, 1.0_f64.to_radians(), 3.0];
        edit(&mut odometry, &mut loop_values);
        let [loop_sigma_m, loop_sigma_rad, loop_cauchy_scale] = loop_values;
        invalid_setting(&with(LoopGraphInformation::Drift {
            odometry,
            loop_sigma_m,
            loop_sigma_rad,
            loop_cauchy_scale,
        }))
    };
    let at = |field: &str| Some(format!("pipeline.loop_closing.graph.information.{field}"));
    assert_eq!(drift(|_, _| {}), None);
    assert_eq!(with(LoopGraphInformation::ScalarWeights).validate(), Ok(()));
    assert_eq!(
        drift(|walk, _| walk.translation_m2_per_m = -1e-3),
        at("odometry.translation_m2_per_m")
    );
    assert_eq!(
        drift(|walk, _| walk.rotation_rad2_per_m = f64::NAN),
        at("odometry.rotation_rad2_per_m")
    );
    assert_eq!(drift(|walk, _| walk.floor_m = 0.0), at("odometry.floor_m"));
    assert_eq!(
        drift(|walk, _| walk.floor_rad = f64::INFINITY),
        at("odometry.floor_rad")
    );
    assert_eq!(drift(|_, values| values[0] = 0.0), at("loop_sigma_m"));
    assert_eq!(drift(|_, values| values[1] = -1.0), at("loop_sigma_rad"));
    assert_eq!(drift(|_, values| values[2] = 0.0), at("loop_cauchy_scale"));
    // Positive in f64, but zero or infinite where the solver reads them as f32.
    assert_eq!(
        drift(|_, values| values[2] = 1e-50),
        at("loop_cauchy_scale")
    );
    assert_eq!(drift(|_, values| values[0] = 1e-40), at("loop_sigma_m"));
    assert_eq!(
        drift(|walk, _| walk.floor_rad = 1e50),
        at("odometry.floor_rad")
    );
}

/// Loop closing solves inline unless a configuration asks for the worker, whatever the mapping
/// execution.
#[test]
fn default_loop_closing_execution_is_synchronous() {
    for mapping in [
        LocalMappingMode::Synchronous,
        LocalMappingMode::Asynchronous,
    ] {
        assert_eq!(
            LoopClosingExecution::default().resolve(mapping),
            LoopClosingExecution::Synchronous
        );
    }
}

#[test]
fn follow_mapping_resolves_to_the_mapping_execution() {
    use LoopClosingExecution::*;
    assert_eq!(
        FollowMapping.resolve(LocalMappingMode::Synchronous),
        Synchronous
    );
    assert_eq!(
        FollowMapping.resolve(LocalMappingMode::Asynchronous),
        Asynchronous
    );
    assert_eq!(
        AsynchronousReplay { frames: 2 }.resolve(LocalMappingMode::Asynchronous),
        AsynchronousReplay { frames: 2 }
    );
    assert_eq!(
        Synchronous.resolve(LocalMappingMode::Asynchronous),
        Synchronous
    );
}

#[test]
fn vocabulary_path_must_not_be_empty() {
    let config = with_loop_closing(
        LoopClosingMode::Enabled {
            vocabulary: PathBuf::new(),
            graph: LoopGraphSettings::default(),
            execution: LoopClosingExecution::default(),
        },
        SensorSelection::default(),
    );
    assert_eq!(config.validate(), Err(ConfigError::EmptyVocabularyPath));
}

#[test]
fn loop_closing_requires_metric_input() {
    let mono = with_loop_closing(loop_closing(), sensors(CameraSelection::Mono, false));
    assert_eq!(
        mono.validate(),
        Err(ConfigError::LoopClosingWithoutMetricScale)
    );
    for metric in [
        sensors(CameraSelection::Stereo, false),
        sensors(CameraSelection::Mono, true),
    ] {
        assert_eq!(with_loop_closing(loop_closing(), metric).validate(), Ok(()));
    }
}

#[test]
fn rig_must_provide_selected_sensors() {
    let mono = rig();
    let stereo_imu = stereo_rig().with_imu(Pose3d::IDENTITY);

    let stereo = sensors(CameraSelection::Stereo, false);
    let imu = sensors(CameraSelection::Mono, true);
    assert_eq!(
        stereo.validate_rig(&mono),
        Err(ConfigError::MissingSensor("stereo cameras"))
    );
    assert_eq!(
        imu.validate_rig(&mono),
        Err(ConfigError::MissingSensor("an IMU"))
    );
    assert_eq!(SensorSelection::default().validate_rig(&stereo_imu), Ok(()));
    assert_eq!(
        sensors(CameraSelection::Stereo, true).validate_rig(&stereo_imu),
        Ok(())
    );
}

/// An observation names its rig camera by a `u8`: a rig of more cameras is
/// refused once, here, not in every solve.
#[test]
fn a_rig_beyond_the_camera_index_is_refused() {
    use kornia_algebra::{Mat3F64, Vec3F64};
    let rig_of = |cameras: usize| {
        let mut all = vec![RigCamera::primary(camera(), SIZE)];
        all.extend((1..cameras).map(|k| {
            RigCamera::new(
                camera(),
                SIZE,
                Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.1 * k as f64, 0.0, 0.0)),
            )
        }));
        SensorRig::from_cameras(all).unwrap()
    };
    let selection = sensors(CameraSelection::Rig, false);
    assert_eq!(selection.validate_rig(&rig_of(256)), Ok(()));
    assert!(matches!(
        selection.validate_rig(&rig_of(257)),
        Err(ConfigError::InvalidSetting { value, .. }) if value == 257.0
    ));
}

#[test]
fn the_keyframe_growth_is_named_in_the_header_only_when_set() {
    use crate::mapping::{GrowthNeighbours, KeyframeGrowth};
    let mut config = SystemConfig::default();
    let header = config.to_string();
    assert!(!header.contains("keyframe growth") && !header.contains("growth neighbours"));
    orb_mut(&mut config).mapping.keyframe_growth = KeyframeGrowth::Mapping;
    orb_mut(&mut config).mapping.growth_neighbours = GrowthNeighbours::OrbSlam3 { covisible: 10 };
    assert!(config.to_string().contains(
        "  local mapping: asynchronous\n  keyframe growth: Mapping\n  \
         growth neighbours: OrbSlam3 { covisible: 10 }\n"
    ));
}

#[test]
fn the_growth_baseline_ratio_defaults_off_and_is_range_checked() {
    assert_eq!(MappingConfig::default().growth_min_baseline_ratio, 0.0);
    let ratio = |growth_min_baseline_ratio| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).mapping.growth_min_baseline_ratio = growth_min_baseline_ratio;
        config.validate()
    };
    assert_eq!(ratio(0.0), Ok(()));
    assert_eq!(ratio(0.0175), Ok(()));
    for value in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                ratio(value),
                Err(ConfigError::InvalidSetting { setting, .. })
                    if setting == "mapping.growth_min_baseline_ratio"
            ),
            "ratio {value}"
        );
    }
    assert!(
        !SystemConfig::default()
            .to_string()
            .contains("baseline/depth")
    );
    let mut config = SystemConfig::default();
    orb_mut(&mut config).mapping.growth_min_baseline_ratio = 0.0175;
    assert!(
        config
            .to_string()
            .contains("  growth: pairs under baseline/depth 0.0175 skipped\n")
    );
}

#[test]
fn orb_slam3_growth_needs_a_covisible_neighbour() {
    use crate::mapping::GrowthNeighbours;
    let covisible = |covisible| {
        let mut config = SystemConfig::default();
        orb_mut(&mut config).mapping.growth_neighbours = GrowthNeighbours::OrbSlam3 { covisible };
        config.validate()
    };
    assert_eq!(covisible(10), Ok(()));
    assert!(matches!(
        covisible(0),
        Err(ConfigError::InvalidSetting { setting, .. })
            if setting == "mapping.growth_neighbours.covisible"
    ));
}

mod runtime_settings {
    use super::*;

    fn stereo_imu_rig() -> SensorRig {
        stereo_rig().with_imu(Pose3d::IDENTITY)
    }

    #[test]
    fn stage_settings_reach_runtime() {
        let mut config = SystemConfig::default();
        let orb = orb_mut(&mut config);
        orb.frontend = FrontendConfig::Orb(OrbFrontendConfig {
            n_keypoints: 3000,
            ..OrbFrontendConfig::default()
        });
        orb.keyframes = KeyframePolicy {
            min_frames_between: 2,
            max_frames_between: 5,
            ref_ratio: 0.8,
            insertion: KeyframeInsertionStrategy::Parallax {
                min_parallax_px: 12.0,
            },
            max_interval_sec: Some(0.5),
            stillness: Stillness::Observe,
            rules: KeyframeRules::Kornia,
        };
        orb.mapping.execution = LocalMappingMode::Synchronous;
        orb.tuning.initialization.acceptance_config.min_inliers = 40;
        orb.tuning.map_projection.pnp.min_inliers = 12;
        orb.tracking_loss.grace.timeout_imu_sec = 2.0;

        let slam = config.settings(&rig());
        assert_eq!(slam.keyframe_policy, orb_keyframes(&config));
        assert_eq!(slam.local_mapping, LocalMappingMode::Synchronous);
        assert_eq!(slam.two_view_init.acceptance_config.min_inliers, 40);
        assert_eq!(slam.map_projection.pnp.min_inliers, 12);
        assert_eq!(slam.tracking_loss_grace.timeout_imu_sec, 2.0);
        assert_eq!(config.orb_detector().n_keypoints, 3000);
    }

    fn orb_keyframes(config: &SystemConfig) -> KeyframePolicy {
        let PipelineDefinition::OrbSlam(orb) = &config.pipeline else {
            unreachable!()
        };
        orb.keyframes
    }

    #[test]
    fn stereo_close_depth_resolves_against_the_baseline() {
        let stereo = sensors(CameraSelection::Stereo, false);
        let selected = stereo.select_rig(stereo_imu_rig()).unwrap();
        let close_depth = |depth| {
            let mut config = SystemConfig {
                sensors: stereo,
                ..SystemConfig::default()
            };
            orb_mut(&mut config).frontend = FrontendConfig::Orb(OrbFrontendConfig {
                stereo_close_depth: depth,
                ..OrbFrontendConfig::default()
            });
            config.settings(&selected).stereo_close_depth_m
        };
        assert_eq!(close_depth(StereoCloseDepth::default()), Some(0.11 * 35.0));
        assert_eq!(close_depth(StereoCloseDepth::Metres(2.5)), Some(2.5));
        assert_eq!(close_depth(StereoCloseDepth::Disabled), None);
    }

    /// The selection, not the rig, decides the layout: a rectified pair run as
    /// mono has no baseline and no close depth.
    #[test]
    fn a_stereo_rig_run_as_mono_has_no_baseline() {
        let settings = SystemConfig::default().settings(&stereo_imu_rig());
        assert_eq!(settings.stereo_baseline_m, None);
        assert_eq!(settings.stereo_close_depth_m, None);
    }

    fn raw_fisheye_rig() -> SensorRig {
        let fisheye = kornia_3d::camera::Fisheye624Camera {
            f: 240.0,
            cx: 320.0,
            cy: 240.0,
            k: [-0.025, 0.096, -0.063, 0.0062, 0.0035, -0.00073],
            p: [0.0009, 0.00036],
            s: [-0.0014, -0.0001, -0.00046, -0.0001],
        };
        SensorRig::from_cameras(vec![
            kornia_sensors::RigCamera::primary(fisheye, SIZE),
            kornia_sensors::RigCamera::new(
                fisheye,
                SIZE,
                Pose3d::new(
                    kornia_algebra::Mat3F64::IDENTITY,
                    kornia_algebra::Vec3F64::new(0.1, 0.0, 0.0),
                ),
            ),
        ])
        .unwrap()
    }

    /// The flow tracker reads raw pixels as pinhole pixels only when it
    /// flows the rig cameras; with the primary alone `flow.first` stays inert
    /// on a raw primary, so nothing needs refusing.
    #[test]
    fn klt_first_on_a_raw_rig_is_refused_only_with_rig_flow() {
        let rig_config = |first, cameras| {
            let mut config = SystemConfig {
                sensors: sensors(CameraSelection::Rig, false),
                ..SystemConfig::default()
            };
            orb_mut(&mut config).flow = FlowConfig {
                first,
                cameras,
                ..FlowConfig::default()
            };
            config
        };
        let enabled = flow_first(80);
        let selected = sensors(CameraSelection::Rig, false)
            .select_rig(raw_fisheye_rig())
            .unwrap();
        assert!(
            crate::SlamSystem::build(
                rig_config(KltFirst::Off, FlowCameras::PrimaryOnly),
                raw_fisheye_rig()
            )
            .is_ok()
        );
        assert_eq!(
            rig_config(enabled, FlowCameras::PrimaryOnly).validate_raw_fisheye(&selected),
            Ok(())
        );
        assert_eq!(
            rig_config(enabled, FlowCameras::AllCameras).validate_raw_fisheye(&selected),
            Err(ConfigError::FlowKnobNeeds {
                knob: "first",
                needs: "pinhole rig images",
            })
        );
        assert_eq!(
            rig_config(enabled, FlowCameras::AllCameras).validate_raw_fisheye(&rig()),
            Ok(())
        );
    }

    #[test]
    fn a_rig_may_hold_raw_fisheye_cameras() {
        let fisheye = kornia_3d::camera::Fisheye624Camera {
            f: 240.0,
            cx: 320.0,
            cy: 240.0,
            k: [-0.025, 0.096, -0.063, 0.0062, 0.0035, -0.00073],
            p: [0.0009, 0.00036],
            s: [-0.0014, -0.0001, -0.00046, -0.0001],
        };
        let rig = SensorRig::from_cameras(vec![
            kornia_sensors::RigCamera::primary(fisheye, SIZE),
            kornia_sensors::RigCamera::new(
                fisheye,
                SIZE,
                Pose3d::new(
                    kornia_algebra::Mat3F64::IDENTITY,
                    kornia_algebra::Vec3F64::new(0.1, 0.0, 0.0),
                ),
            ),
        ])
        .unwrap();
        assert_eq!(
            sensors(CameraSelection::Rig, false).validate_rig(&rig),
            Ok(())
        );
    }

    /// `cameras: AllCameras` lets a rig defer ORB to flow frames; the default
    /// keeps ORB on every rig frame.
    #[test]
    fn klt_first_reaches_a_rig_only_with_every_camera_tracked() {
        let two_cameras = SensorRig::from_cameras(vec![
            kornia_sensors::RigCamera::primary(camera(), SIZE),
            kornia_sensors::RigCamera::new(
                camera(),
                SIZE,
                Pose3d::new(
                    kornia_algebra::Mat3F64::IDENTITY,
                    kornia_algebra::Vec3F64::new(0.1, 0.0, 0.0),
                ),
            ),
        ])
        .unwrap();
        let selected = sensors(CameraSelection::Rig, false)
            .select_rig(two_cameras)
            .unwrap();
        let klt_min_tracks = |cameras| {
            let mut config = SystemConfig {
                sensors: sensors(CameraSelection::Rig, false),
                ..SystemConfig::default()
            };
            orb_mut(&mut config).flow = FlowConfig {
                first: flow_first(80),
                cameras,
                ..FlowConfig::default()
            };
            config.settings(&selected).klt_min_tracks
        };
        assert_eq!(klt_min_tracks(FlowCameras::PrimaryOnly), None);
        assert_eq!(klt_min_tracks(FlowCameras::AllCameras), Some(80));
    }

    #[test]
    fn only_the_rig_selection_keeps_the_rig_cameras() {
        let two_cameras = SensorRig::from_cameras(vec![
            kornia_sensors::RigCamera::primary(camera(), SIZE),
            kornia_sensors::RigCamera::new(
                camera(),
                SIZE,
                Pose3d::new(
                    crate::rig::tests::yaw(30.0),
                    kornia_algebra::Vec3F64::new(0.1, 0.0, 0.0),
                ),
            ),
        ])
        .unwrap();
        let selected = sensors(CameraSelection::Rig, false)
            .select_rig(two_cameras.clone())
            .unwrap();
        assert_eq!(selected.cameras().len(), 2);
        let config = SystemConfig {
            sensors: sensors(CameraSelection::Rig, false),
            ..SystemConfig::default()
        };
        let settings = config.settings(&selected);
        assert!(settings.multi_camera);
        assert_eq!(settings.stereo_baseline_m, None);
        let mono = sensors(CameraSelection::Mono, false)
            .select_rig(two_cameras)
            .unwrap();
        assert_eq!(mono.cameras().len(), 1);
        assert!(!SystemConfig::default().settings(&mono).multi_camera);
        assert!(matches!(
            sensors(CameraSelection::Rig, false).select_rig(rig()),
            Err(ConfigError::MissingSensor(_))
        ));
    }

    /// Flow-only tracking and the predicted search need flow pixels in the
    /// frame's pinhole: a raw fisheye primary keeps both off.
    #[test]
    fn a_fisheye_primary_runs_orb_on_every_frame() {
        let mut config = SystemConfig {
            sensors: sensors(CameraSelection::Mono, false),
            ..SystemConfig::default()
        };
        orb_mut(&mut config).flow = FlowConfig {
            first: flow_first(30),
            prediction: KltPrediction::Enabled {
                max_level: 1,
                max_iter: 10,
            },
            ..FlowConfig::default()
        };
        let size = ImageSize {
            width: 640,
            height: 480,
        };
        let pinhole = SensorRig::from_cameras(vec![RigCamera::primary(camera(), size)]).unwrap();
        let settings = config.settings(&pinhole);
        assert_eq!(settings.klt_min_tracks, Some(30));
        assert_eq!(settings.klt_prediction, Some((1, 10)));
        let fisheye = SensorRig::from_cameras(vec![RigCamera::primary(
            crate::rig::tests::aria_lens(),
            size,
        )])
        .unwrap();
        let settings = config.settings(&fisheye);
        assert_eq!(settings.klt_min_tracks, None);
        assert_eq!(settings.klt_prediction, None);
    }
}

#[cfg(feature = "serde")]
mod ron_files {
    use std::path::Path;

    use super::*;

    const EXPLICIT_DEFAULTS: &str = r#"
        (
            version: 1,
            sensors: ( cameras: Mono, imu: false ),
            pipeline: OrbSlam((
                frontend: Orb(( n_keypoints: 1000 )),
                keyframes: ( min_frames_between: 3, max_frames_between: 8, ref_ratio: 0.6 ),
                mapping: ( execution: Asynchronous ),
                loop_closing: Disabled,
            )),
        )
    "#;

    fn orb(config: &SystemConfig) -> &OrbSlamPipeline {
        let PipelineDefinition::OrbSlam(orb) = &config.pipeline else {
            unreachable!()
        };
        orb
    }

    fn parse(text: &str) -> Result<SystemConfig, LoadError> {
        SystemConfig::from_ron_str(text, Path::new(""))
    }

    fn parse_error(text: &str) -> ron::Error {
        match parse(text) {
            Err(LoadError::Parse(error)) => error.code,
            other => panic!("{text}: expected a parse error, got {other:?}"),
        }
    }

    /// A knob that only one kernel reads is refused by the parser, not by
    /// `validate`: it exists only inside that kernel.
    #[test]
    fn flow_knobs_outside_their_kernel_do_not_parse() {
        for text in [
            "(version: 1, pipeline: OrbSlam((frontend: Orb((klt_window: 31)))))",
            "(version: 1, pipeline: OrbSlam((frontend: Orb((klt_kernel: FixedPointU8, \
             klt_retry: CoarseLevel(max_level: 1))))))",
            "(version: 1, pipeline: OrbSlam((flow: (kernel: F32((window: 31))))))",
            "(version: 1, pipeline: OrbSlam((flow: (kernel: FixedPointU8((retry: \
             CoarseLevel(max_level: 1)))))))",
        ] {
            parse_error(text);
        }
    }

    /// The written form of each kernel and of `first`, read back.
    #[test]
    fn the_typed_flow_config_parses() {
        let config = parse(
            "(version: 1, sensors: (cameras: Rig), pipeline: OrbSlam((flow: (\
               first: Enabled((min_tracks: 30, pose: AnalyticGn(max_iter: 3))), \
               gyro_guess: RotatedRay, cameras: AllCameras, adopt_landmarks: true, \
               kernel: WindowedU8((window: 11, threads: 3, retry: CoarseLevel(max_level: 1), \
                 forward_backward: Enabled(max_round_trip_px: 0.6, max_iter: 4, every_n_frames: 1), \
                 refill: Enabled(per_camera: 64, min_spacing_px: 23.0, refill_below: 0.8, \
                   border_px: 9)))))))",
        )
        .unwrap();
        assert_eq!(orb(&config).flow, windowed_flow());
        let text = ron(&config);
        assert_eq!(orb(&parse(&text).unwrap()).flow, windowed_flow());
        let fixed =
            parse("(version: 1, pipeline: OrbSlam((flow: (kernel: FixedPointU8(())))))").unwrap();
        assert_eq!(
            orb(&fixed).flow.kernel,
            FlowKernel::FixedPointU8(FixedPointFlow::default())
        );
        let first =
            parse("(version: 1, pipeline: OrbSlam((flow: (first: Enabled((min_tracks: 80))))))")
                .unwrap();
        assert_eq!(orb(&first).flow.first, flow_first(80));
    }

    #[test]
    fn tracking_loss_selects_anchors_and_defaults_to_lost_keyframes() {
        use crate::tracking::KeyframesWhileLost;
        assert_eq!(
            orb(&parse("(version: 1)").unwrap())
                .tracking_loss
                .keyframes_while_lost,
            KeyframesWhileLost::Enabled
        );
        let config = parse(
            "(version: 1, pipeline: OrbSlam((tracking_loss: (keyframes_while_lost: Anchor))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).tracking_loss.keyframes_while_lost,
            KeyframesWhileLost::Anchor
        );
        assert!(
            parse(
                "(version: 1, pipeline: OrbSlam((tracking_loss: (keyframes_while_lost: Disabled))))"
            )
            .is_err()
        );
    }

    /// A file without `keyframes.rules` keeps the default rules, and the
    /// default header has no rules line.
    #[test]
    fn keyframe_rules_default_to_kornia_and_print_nothing() {
        let config = parse(EXPLICIT_DEFAULTS).unwrap();
        assert_eq!(orb(&config).keyframes, KeyframePolicy::default());
        assert_eq!(orb(&config).keyframes.rules, KeyframeRules::Kornia);
        assert!(!config.to_string().contains("keyframe rules"));
        assert!(
            !SystemConfig::default()
                .to_string()
                .contains("keyframe rules")
        );
        let orb_slam3 = parse(
            "(version: 1, sensors: (imu: true), pipeline: OrbSlam((keyframes: (rules: OrbSlam3(max_frames: 20)))))",
        )
        .unwrap();
        assert_eq!(
            orb(&orb_slam3).keyframes.rules,
            KeyframeRules::OrbSlam3 { max_frames: 20 }
        );
        assert!(
            orb_slam3
                .to_string()
                .contains("  keyframe rules: OrbSlam3 { max_frames: 20 }"),
            "{orb_slam3}"
        );
    }

    fn rejects_field(text: &str, field: &str) -> bool {
        matches!(parse_error(text), ron::Error::NoSuchStructField { found, .. } if found == field)
    }

    /// Tuning has no `PartialEq` and no file representation, so configurations
    /// are compared through their serialized form.
    fn ron(config: &SystemConfig) -> String {
        config.to_ron_string().unwrap()
    }

    #[test]
    fn the_keyframe_growth_settings_parse() {
        use crate::mapping::{GrowthNeighbours, KeyframeGrowth};
        let config = parse(
            "(version: 1, pipeline: OrbSlam((mapping: (keyframe_growth: Mapping, \
             growth_neighbours: OrbSlam3(covisible: 10), growth_min_baseline_ratio: 0.0175))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).mapping.keyframe_growth,
            KeyframeGrowth::Mapping
        );
        assert_eq!(
            orb(&config).mapping.growth_neighbours,
            GrowthNeighbours::OrbSlam3 { covisible: 10 }
        );
        assert_eq!(orb(&config).mapping.growth_min_baseline_ratio, 0.0175);
        assert_eq!(ron(&config), ron(&parse(&ron(&config)).unwrap()));
    }

    #[test]
    fn omitted_settings_take_their_defaults() {
        let default = ron(&SystemConfig::default());
        assert_eq!(ron(&parse(EXPLICIT_DEFAULTS).unwrap()), default);
        assert_eq!(ron(&parse("(version: 1)").unwrap()), default);

        let config =
            parse("(version: 1, pipeline: OrbSlam((frontend: Orb((n_keypoints: 3000)))))").unwrap();
        let mut expected = SystemConfig::default();
        orb_mut(&mut expected).frontend = FrontendConfig::Orb(OrbFrontendConfig {
            n_keypoints: 3000,
            ..OrbFrontendConfig::default()
        });
        assert_eq!(ron(&config), ron(&expected));

        let config = parse(
            "(version: 1, pipeline: OrbSlam((keyframes: (max_frames_between: 18446744073709551615, min_parallax_px: Some(10.0), max_interval_sec: Some(0.5)))))",
        )
        .unwrap();
        assert_eq!(orb(&config).keyframes.max_frames_between, usize::MAX);
        assert_eq!(
            orb(&config).keyframes.insertion,
            KeyframeInsertionStrategy::Parallax {
                min_parallax_px: 10.0,
            }
        );
        assert_eq!(orb(&config).keyframes.max_interval_sec, Some(0.5));
    }

    #[test]
    fn keyframe_insertion_accepts_legacy_or_canonical_ron_but_not_both() {
        let legacy_absent = parse("(version: 1, pipeline: OrbSlam((keyframes: ())))").unwrap();
        assert_eq!(
            orb(&legacy_absent).keyframes.insertion,
            KeyframeInsertionStrategy::FrameBased
        );

        let legacy_none =
            parse("(version: 1, pipeline: OrbSlam((keyframes: (min_parallax_px: None))))").unwrap();
        assert_eq!(
            orb(&legacy_none).keyframes.insertion,
            KeyframeInsertionStrategy::FrameBased
        );

        let named_legacy_none: KeyframePolicy =
            ron::from_str("KeyframePolicy(min_parallax_px: None)").unwrap();
        assert_eq!(
            named_legacy_none.insertion,
            KeyframeInsertionStrategy::FrameBased
        );

        let legacy_some =
            parse("(version: 1, pipeline: OrbSlam((keyframes: (min_parallax_px: Some(10.0)))))")
                .unwrap();
        assert_eq!(
            orb(&legacy_some).keyframes.insertion,
            KeyframeInsertionStrategy::Parallax {
                min_parallax_px: 10.0,
            }
        );
        let named_legacy_some: KeyframePolicy =
            ron::from_str("KeyframePolicy(min_parallax_px: Some(10.0))").unwrap();
        assert_eq!(
            named_legacy_some.insertion,
            KeyframeInsertionStrategy::Parallax {
                min_parallax_px: 10.0,
            }
        );
        let migrated = ron(&legacy_some);
        assert!(migrated.contains("insertion: Parallax"));
        assert!(!migrated.contains("min_parallax_px: Some"));
        let reparsed = parse(&migrated).unwrap();
        assert_eq!(
            orb(&reparsed).keyframes.insertion,
            orb(&legacy_some).keyframes.insertion
        );
        assert_eq!(ron(&reparsed), migrated);

        let frame_based =
            parse("(version: 1, pipeline: OrbSlam((keyframes: (insertion: FrameBased))))").unwrap();
        assert_eq!(
            orb(&frame_based).keyframes.insertion,
            KeyframeInsertionStrategy::FrameBased
        );

        let canonical = parse(
            "(version: 1, pipeline: OrbSlam((keyframes: (insertion: Parallax(min_parallax_px: 12.0)))))",
        )
        .unwrap();
        assert_eq!(
            orb(&canonical).keyframes.insertion,
            KeyframeInsertionStrategy::Parallax {
                min_parallax_px: 12.0,
            }
        );
        let serialized = ron(&canonical);
        assert!(serialized.contains("insertion: Parallax"));
        assert!(!serialized.contains("min_parallax_px: Some"));

        assert!(matches!(
            parse_error(
                "(version: 1, pipeline: OrbSlam((keyframes: (insertion: FrameBased, min_parallax_px: None))))",
            ),
            ron::Error::Message(message)
                if message == "keyframes.insertion and legacy keyframes.min_parallax_px are ambiguous"
        ));
        assert!(matches!(
            parse_error(
                "(version: 1, pipeline: OrbSlam((keyframes: (insertion: Parallax(min_parallax_px: 12.0), min_parallax_px: Some(10.0)))))",
            ),
            ron::Error::Message(message)
                if message == "keyframes.insertion and legacy keyframes.min_parallax_px are ambiguous"
        ));
    }

    #[test]
    fn keyframes_stillness_defaults_to_off_in_a_file() {
        assert_eq!(
            orb(&parse(EXPLICIT_DEFAULTS).unwrap()).keyframes.stillness,
            Stillness::Off
        );
        let config =
            parse("(version: 1, pipeline: OrbSlam((keyframes: (stillness: Gate))))").unwrap();
        assert_eq!(orb(&config).keyframes.stillness, Stillness::Gate);
        let reloaded = parse(&ron(&config)).unwrap();
        assert_eq!(orb(&reloaded).keyframes.stillness, Stillness::Gate);
        assert_eq!(ron(&reloaded), ron(&config));
    }

    #[test]
    fn tracking_loss_relocalization_reads_from_a_file() {
        use crate::tracking::relocalization::RelocalizationSolver;
        assert_eq!(
            orb(&parse(EXPLICIT_DEFAULTS).unwrap())
                .tracking_loss
                .relocalization,
            LostRelocalization::default()
        );
        let config = parse(
            "(version: 1, sensors: (cameras: Stereo), pipeline: OrbSlam((loop_closing: Enabled(vocabulary: \"v.txt\"), tracking_loss: (relocalization: (while_lost: true, solver: RigAp3p, max_jump_m: 0.3)))))",
        )
        .unwrap();
        let relocalization = orb(&config).tracking_loss.relocalization;
        assert!(relocalization.while_lost);
        assert_eq!(relocalization.solver, RelocalizationSolver::RigAp3p);
        assert_eq!(relocalization.max_jump_m, 0.3);
        let reloaded = parse(&ron(&config)).unwrap();
        assert_eq!(orb(&reloaded).tracking_loss.relocalization, relocalization);
        assert!(rejects_field(
            "(version: 1, pipeline: OrbSlam((tracking_loss: (relocalization: (max_jump: 0.3)))))",
            "max_jump"
        ));
    }

    /// Tuning is not part of the file format, so a file cannot set it.
    #[test]
    fn files_cannot_set_tuning() {
        assert!(rejects_field(
            "(version: 1, pipeline: OrbSlam((tuning: ())))",
            "tuning"
        ));
        let mut config = SystemConfig::default();
        orb_mut(&mut config).tuning.map_projection.pnp.min_inliers = 99;
        let reloaded = parse(&ron(&config)).unwrap();
        assert_eq!(
            orb(&reloaded).tuning.map_projection.pnp.min_inliers,
            OrbTuning::default().map_projection.pnp.min_inliers
        );
    }

    #[test]
    fn imu_trust_parses_from_ron() {
        let config = parse(
            "(version: 1, sensors: (imu: true), pipeline: OrbSlam((tracking: (imu_trust: Covariance(search_sigmas: 3.0)))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).tracking.imu_trust,
            crate::inertial::trust::ImuTrustMode::Covariance { search_sigmas: 3.0 }
        );
    }

    #[test]
    fn the_default_gate_round_trips_through_ron() {
        let default = SystemConfig::default();
        let reloaded = parse(&ron(&default)).unwrap();
        assert_eq!(orb(&reloaded).tracking_loss, orb(&default).tracking_loss);
        assert_eq!(
            orb(&parse("(version: 1)").unwrap()).tracking_loss,
            orb(&default).tracking_loss
        );
    }

    #[test]
    fn the_pose_gate_parses_from_ron() {
        use crate::tracking::pose_gate::{InnovationGate, InnovationMode, PoseGate};
        let config = parse(
            "(version: 1, sensors: (imu: true), pipeline: OrbSlam((tracking_loss: (pose_gate: Innovation((mode: Reject))))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).tracking_loss.pose_gate,
            PoseGate::Innovation(InnovationGate {
                mode: InnovationMode::Reject
            })
        );
        let reloaded = parse(&ron(&config)).unwrap();
        assert_eq!(orb(&reloaded).tracking_loss, orb(&config).tracking_loss);
    }

    #[test]
    fn tracking_loss_grace_parses_from_ron() {
        let config = parse(
            "(version: 1, pipeline: OrbSlam((tracking_loss: (grace: (timeout_imu_sec: 3.0, min_keyframes_for_grace: 4)))))",
        )
        .unwrap();
        let grace = orb(&config).tracking_loss.grace;
        assert_eq!(grace.timeout_imu_sec, 3.0);
        assert_eq!(grace.min_keyframes_for_grace, 4);
        assert_eq!(
            grace.timeout_visual_sec,
            TrackingLossRecoveryPolicy::default().timeout_visual_sec
        );
        let reloaded = parse(&ron(&config)).unwrap();
        assert_eq!(orb(&reloaded).tracking_loss, orb(&config).tracking_loss);
        assert!(rejects_field(
            "(version: 1, pipeline: OrbSlam((tracking_loss: (grace: (timeout_sec: 1.0)))))",
            "timeout_sec"
        ));
        let reseed = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((tracking_loss: (reseed: (keep_inertial: true, seed: Held, min_seed_points: 10)))))",
        )
        .unwrap();
        let kept = orb(&reseed).tracking_loss.reseed;
        assert!(kept.keep_inertial && kept.min_seed_points == 10);
        assert_eq!(kept.seed, crate::system::SeedPlacement::Held);
        assert_eq!(
            orb(&parse(&ron(&reseed)).unwrap()).tracking_loss.reseed,
            kept
        );
        let relocalizing = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((loop_closing: Enabled(vocabulary: \"v.txt\"), tracking_loss: (reseed: (keep_inertial: true, relocalize_when_lost: true)))))",
        )
        .unwrap();
        let reseed = orb(&relocalizing).tracking_loss.reseed;
        assert!(reseed.keep_inertial && reseed.relocalize_when_lost);
        assert_eq!(
            orb(&parse(&ron(&relocalizing)).unwrap())
                .tracking_loss
                .reseed,
            reseed
        );
        assert!(matches!(
            parse("(version: 1, pipeline: OrbSlam((tracking_loss: (grace: (timeout_imu_sec: -1.0)))))"),
            Err(LoadError::Invalid(ConfigError::InvalidSetting { setting, .. }))
                if setting == "tracking_loss.grace.timeout_imu_sec"
        ));
    }

    #[test]
    fn the_marginal_boundary_parses_with_its_sigmas() {
        use crate::mapping::ba::marginalization::{BoundaryPrior, FrozenPoseSigma};
        let config = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (boundary: Marginal((frozen_pose_sigma_m: 0.01)))))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).mapping.local_ba.boundary,
            BoundaryPrior::Marginal(FrozenPoseSigma {
                frozen_pose_sigma_m: 0.01,
                frozen_pose_sigma_rad: 0.001,
            })
        );
        let defaults = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (boundary: Marginal(()))))))",
        )
        .unwrap();
        assert_eq!(
            orb(&defaults).mapping.local_ba.boundary,
            BoundaryPrior::Marginal(FrozenPoseSigma::default())
        );
        assert_eq!(
            orb(&parse(&ron(&config)).unwrap()).mapping,
            orb(&config).mapping
        );
    }

    #[test]
    fn online_calibration_parses_from_ron() {
        use crate::mapping::ba::online_calibration::{
            GyroIntrinsicsPrior, OnlineCalibrationConfig, RotationSlicePrior,
        };
        let config = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (online_calibration: (camera_rotation: Some((step_sigma_deg: 0.05, value_sigma_deg: 1.0)), gyro_intrinsics: Some((sigma: 0.005))))))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).mapping.local_ba.online_calibration,
            OnlineCalibrationConfig {
                camera_rotation: Some(RotationSlicePrior {
                    step_sigma_deg: 0.05,
                    value_sigma_deg: 1.0,
                }),
                camera_focal: None,
                gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 0.005 }),
            }
        );
        assert_eq!(
            orb(&parse(&ron(&config)).unwrap()).mapping,
            orb(&config).mapping
        );
        assert!(
            parse(
                "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (online_calibration: (clock_offset: Some((sigma_ms: 2.0))))))))",
            )
            .is_err()
        );
    }

    #[test]
    fn the_large_window_parses_from_ron() {
        use crate::mapping::ba::LargeWindow;
        let config = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (large_window: Enabled(min_tracked_inliers: 100, active_keyframes: 25, max_iterations: 4, initial_lambda: 0.01))))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).mapping.local_ba.large_window,
            LargeWindow::Enabled {
                min_tracked_inliers: 100,
                active_keyframes: 25,
                max_iterations: 4,
                initial_lambda: 0.01,
            }
        );
        assert_eq!(
            orb(&parse(&ron(&config)).unwrap()).mapping,
            orb(&config).mapping
        );
    }

    #[test]
    fn the_outlier_erase_parses_to_orb_slam3s_thresholds() {
        use crate::mapping::ba::outlier_erase::{ChiSquareErase, OutlierErase};
        let config = parse(
            "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (outlier_erase: ChiSquare(()))))))",
        )
        .unwrap();
        assert_eq!(
            orb(&config).mapping.local_ba.outlier_erase,
            OutlierErase::ChiSquare(ChiSquareErase {
                reprojection_chi2: 5.991,
                stereo_chi2: 7.815,
                close_factor: 1.5,
                close_range_m: 10.0,
            })
        );
        assert_eq!(
            orb(&parse(&ron(&config)).unwrap()).mapping,
            orb(&config).mapping
        );
        assert!(
            parse(
                "(version: 1, sensors: (cameras: Stereo, imu: true), pipeline: OrbSlam((mapping: (local_ba: (outlier_erase: ChiSquare((chi2: 3.0)))))))",
            )
            .is_err()
        );
    }

    #[test]
    fn local_ba_parses_from_ron() {
        let config = parse(
            "(version: 1, pipeline: OrbSlam((mapping: (local_ba: (active_keyframes: 10, initial_lambda: 0.0001, visual_information: OctaveScaled)))))",
        )
        .unwrap();
        let local_ba = orb(&config).mapping.local_ba;
        assert_eq!(local_ba.active_keyframes, 10);
        assert_eq!(local_ba.initial_lambda, 1e-4);
        assert_eq!(
            local_ba.visual_information,
            crate::mapping::ba::visual_information::VisualInformation::OctaveScaled
        );
        assert_eq!(
            local_ba.max_iterations,
            LocalBaConfig::default().max_iterations
        );
        assert_eq!(
            orb(&parse(&ron(&config)).unwrap()).mapping,
            orb(&config).mapping
        );
        assert!(rejects_field(
            "(version: 1, pipeline: OrbSlam((mapping: (local_ba: (imu_huber: Off)))))",
            "imu_huber"
        ));
        assert!(matches!(
            parse("(version: 1, pipeline: OrbSlam((mapping: (local_ba: (active_keyframes: 101)))))"),
            Err(LoadError::Invalid(ConfigError::InvalidSetting { setting, .. }))
                if setting == "mapping.local_ba.active_keyframes"
        ));
    }

    #[test]
    fn version_is_required() {
        assert!(matches!(
            parse_error("()"),
            ron::Error::MissingStructField {
                field: "version",
                ..
            }
        ));
    }

    #[test]
    fn other_version_is_reported_before_its_fields() {
        let err = parse("(version: 2, pipeline: Future((stages: [])))").unwrap_err();
        assert!(matches!(
            err,
            LoadError::Invalid(ConfigError::UnsupportedVersion { found: 2, .. })
        ));
    }

    #[test]
    fn unknown_fields_are_rejected_at_every_level() {
        for (text, field) in [
            ("(version: 1, extra: 1)", "extra"),
            ("(version: 1, sensors: (lidar: true))", "lidar"),
            ("(version: 1, pipeline: OrbSlam((tracker: 1)))", "tracker"),
            (
                "(version: 1, pipeline: OrbSlam((frontend: Orb((n_levels: 8)))))",
                "n_levels",
            ),
            (
                "(version: 1, pipeline: OrbSlam((keyframes: (gap: 3))))",
                "gap",
            ),
            (
                "(version: 1, pipeline: OrbSlam((mapping: (window: 3))))",
                "window",
            ),
            (
                "(version: 1, pipeline: OrbSlam((loop_closing: Enabled(vocabulary: \"v.txt\", pgo: true))))",
                "pgo",
            ),
        ] {
            assert!(rejects_field(text, field), "{text}");
        }
    }

    #[test]
    fn loaded_files_are_validated() {
        let err = parse("(version: 1, pipeline: OrbSlam((frontend: Orb((n_keypoints: 0)))))")
            .unwrap_err();
        assert!(matches!(
            err,
            LoadError::Invalid(ConfigError::KeypointsOutOfRange { value: 0, .. })
        ));
    }

    #[test]
    fn vocabulary_resolves_against_base_dir() {
        let text = |path: &str| {
            format!(
                "(version: 1, sensors: (cameras: Stereo), pipeline: OrbSlam((loop_closing: Enabled(vocabulary: {path:?}))))"
            )
        };
        let base = Path::new("/configs");
        let relative = SystemConfig::from_ron_str(&text("../weights/ORBvoc.txt"), base).unwrap();
        assert_eq!(
            orb(&relative).loop_closing.vocabulary(),
            Some(Path::new("/configs/../weights/ORBvoc.txt"))
        );
        let absolute = SystemConfig::from_ron_str(&text("/weights/ORBvoc.bin"), base).unwrap();
        assert_eq!(
            orb(&absolute).loop_closing.vocabulary(),
            Some(Path::new("/weights/ORBvoc.bin"))
        );
    }

    const FULL_DRIFT: &str = "Drift(odometry: (translation_m2_per_m: 0.0145, rotation_rad2_per_m: 2.7e-6, floor_m: 0.001, floor_rad: 1e-4), loop_sigma_m: 0.1, loop_sigma_rad: 0.0175, loop_cauchy_scale: 2.0)";

    fn with_graph(graph: &str) -> String {
        format!(
            "(version: 1, sensors: (cameras: Stereo), pipeline: OrbSlam((loop_closing: Enabled(vocabulary: \"v.txt\"{graph}))))"
        )
    }

    #[test]
    fn loop_graph_defaults_to_scalar_weights_and_drift_is_opt_in() {
        let base = Path::new("/configs");
        let default = SystemConfig::from_ron_str(&with_graph(""), base).unwrap();
        assert_eq!(
            orb(&default).loop_closing.graph(),
            Some(LoopGraphSettings {
                information: LoopGraphInformation::ScalarWeights,
            })
        );
        let drift = SystemConfig::from_ron_str(
            &with_graph(&format!(", graph: (information: {FULL_DRIFT})")),
            base,
        )
        .unwrap();
        let LoopGraphInformation::Drift {
            odometry,
            loop_sigma_m,
            loop_cauchy_scale,
            ..
        } = orb(&drift).loop_closing.graph().unwrap().information
        else {
            panic!("Drift expected");
        };
        assert_eq!(odometry.translation_m2_per_m, 0.0145);
        assert_eq!(loop_sigma_m, 0.1);
        assert_eq!(loop_cauchy_scale, 2.0);
    }

    /// `Drift` has no defaults: every field is written out, and the sigmas are range-checked.
    #[test]
    fn drift_information_requires_every_field() {
        let base = Path::new("/configs");
        let parse = |information: &str| {
            SystemConfig::from_ron_str(
                &with_graph(&format!(", graph: (information: {information})")),
                base,
            )
        };
        match parse("Drift()") {
            Err(LoadError::Parse(error)) => {
                assert!(error.to_string().contains("odometry"), "{error}")
            }
            other => panic!("expected a parse error, got {other:?}"),
        }
        match parse(&FULL_DRIFT.replace(", loop_cauchy_scale: 2.0", "")) {
            Err(LoadError::Parse(error)) => {
                assert!(error.to_string().contains("loop_cauchy_scale"), "{error}")
            }
            other => panic!("expected a parse error, got {other:?}"),
        }
        assert!(parse(FULL_DRIFT).is_ok());
        assert!(matches!(
            parse(&FULL_DRIFT.replace("loop_sigma_m: 0.1", "loop_sigma_m: 0.0")),
            Err(LoadError::Invalid(ConfigError::InvalidSetting { .. }))
        ));
    }

    #[test]
    fn loop_closing_execution_is_optional_and_parses() {
        let base = Path::new("/configs");
        let parse = |execution: &str| SystemConfig::from_ron_str(&with_graph(execution), base);
        let execution = |config: &SystemConfig| match &orb(config).loop_closing {
            LoopClosingMode::Enabled { execution, .. } => *execution,
            LoopClosingMode::Disabled => panic!("loop closing is enabled"),
        };
        assert_eq!(
            execution(&parse("").unwrap()),
            LoopClosingExecution::Synchronous
        );
        assert_eq!(
            execution(&parse(", execution: FollowMapping").unwrap()),
            LoopClosingExecution::FollowMapping
        );
        assert_eq!(
            execution(&parse(", execution: AsynchronousReplay(frames: 4)").unwrap()),
            LoopClosingExecution::AsynchronousReplay { frames: 4 }
        );
        assert_eq!(
            execution(&parse(", execution: Asynchronous").unwrap()),
            LoopClosingExecution::Asynchronous
        );
        assert!(matches!(
            parse(", execution: Deferred(frames: 4)"),
            Err(LoadError::Parse(_))
        ));
    }

    #[test]
    fn file_paths_resolve_against_the_file_directory() {
        let dir = std::env::temp_dir().join(format!("kornia-slam-system-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("orb.ron");
        std::fs::write(
            &path,
            "(version: 1, sensors: (cameras: Stereo), pipeline: OrbSlam((loop_closing: Enabled(vocabulary: \"ORBvoc.txt\"))))",
        )
        .unwrap();
        let loaded = SystemConfig::from_ron_file(&path);
        std::fs::remove_dir_all(&dir).unwrap();

        let config = loaded.unwrap();
        assert_eq!(
            orb(&config).loop_closing.vocabulary(),
            Some(dir.join("ORBvoc.txt").as_path())
        );
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = SystemConfig::from_ron_file("/nonexistent/orb.ron").unwrap_err();
        assert!(matches!(err, LoadError::Io { .. }));
    }

    /// Every flow knob on that a stereo config allows: several flow threads
    /// and every camera need a rig.
    fn stereo_windowed_flow() -> FlowConfig {
        FlowConfig {
            prediction: KltPrediction::Enabled {
                max_level: 1,
                max_iter: 10,
            },
            cameras: FlowCameras::PrimaryOnly,
            kernel: FlowKernel::WindowedU8(WindowedFlow {
                threads: 1,
                ..windowed_kernel()
            }),
            ..windowed_flow()
        }
    }

    #[test]
    fn serialization_round_trips() {
        let mut config = with_loop_closing(
            LoopClosingMode::Enabled {
                vocabulary: PathBuf::from("/weights/ORBvoc.bin"),
                graph: LoopGraphSettings::default(),
                execution: LoopClosingExecution::default(),
            },
            sensors(CameraSelection::Stereo, true),
        );
        let settings = orb_mut(&mut config);
        settings.frontend = FrontendConfig::Orb(OrbFrontendConfig {
            n_keypoints: 2000,
            stereo_close_depth: StereoCloseDepth::Metres(4.0),
        });
        settings.flow = stereo_windowed_flow();
        settings.keyframes.ref_ratio = 0.75;
        settings.mapping.execution = LocalMappingMode::Synchronous;

        let text = ron(&config);
        let parsed = parse(&text).unwrap();
        assert_eq!(ron(&parsed), text);
        assert_ne!(text, ron(&SystemConfig::default()));
        assert_eq!(
            orb(&parsed).frontend,
            FrontendConfig::Orb(OrbFrontendConfig {
                n_keypoints: 2000,
                stereo_close_depth: StereoCloseDepth::Metres(4.0),
            })
        );
        assert_eq!(orb(&parsed).flow, stereo_windowed_flow());
    }
}
