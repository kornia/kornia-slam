//! The `pipeline: Vio(..)` runtime.

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_image::{Image, ImageSize};
use kornia_sensors::SensorRig;

use crate::odometry::{Observation, OdometryError, VioError, VioFrontend, VioPipeline, VioSystem};
use crate::system::{
    BuildError, CameraSelection, ConfigError, PipelineDefinition, ProcessError, SensorSelection,
    SystemConfig,
};

const SIZE: ImageSize = ImageSize {
    width: 376,
    height: 240,
};

fn camera() -> PinholeCamera {
    PinholeCamera {
        fx: 435.0,
        fy: 435.0,
        cx: 188.0,
        cy: 120.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

fn stereo_imu_rig() -> SensorRig {
    SensorRig::rectified_stereo(camera(), SIZE, 0.11).with_imu(Pose3d::IDENTITY)
}

fn vio_config() -> SystemConfig {
    SystemConfig {
        sensors: SensorSelection {
            cameras: CameraSelection::Stereo,
            imu: true,
        },
        pipeline: PipelineDefinition::Vio(VioPipeline::default()),
        ..SystemConfig::default()
    }
}

fn system(frontend: VioFrontend) -> VioSystem {
    let mut config = vio_config();
    config.pipeline = PipelineDefinition::Vio(VioPipeline {
        frontend,
        ..VioPipeline::default()
    });
    let Ok(system) = VioSystem::build(config, stereo_imu_rig()) else {
        unreachable!()
    };
    system
}

fn black(size: ImageSize) -> Image<u8, 1> {
    let Ok(image) = Image::from_size_val(size, 0) else {
        unreachable!()
    };
    image
}

#[test]
fn vio_system_builds_only_a_vio_pipeline_on_a_stereo_imu_rig() {
    assert!(VioSystem::build(vio_config(), stereo_imu_rig()).is_ok());
    let orb = SystemConfig {
        sensors: vio_config().sensors,
        ..SystemConfig::default()
    };
    assert!(matches!(
        VioSystem::build(orb, stereo_imu_rig()),
        Err(BuildError::Config(ConfigError::PipelineNotVio))
    ));
    for rig in [
        SensorRig::rectified_stereo(camera(), SIZE, 0.11),
        SensorRig::mono(camera(), SIZE).with_imu(Pose3d::IDENTITY),
    ] {
        assert!(matches!(
            VioSystem::build(vio_config(), rig),
            Err(BuildError::Config(ConfigError::MissingSensor(_)))
        ));
    }
}

#[test]
fn a_refused_pair_never_reaches_the_estimator() {
    let Ok(mut system) = VioSystem::build(vio_config(), stereo_imu_rig()) else {
        unreachable!()
    };
    let image = black(SIZE);
    // No IMU yet: the estimator sees the pair and gives no estimate.
    assert!(matches!(
        system.process_stereo(1.0, &image, &image),
        Err(VioError::Odometry(_))
    ));
    assert!(system.output().is_none());
    assert_eq!(system.counters().frames, 1);
    assert!(matches!(
        system.process_stereo(1.0, &image, &image),
        Err(VioError::Input(ProcessError::NonMonotonicTimestamp { .. }))
    ));
    let narrow = black(ImageSize {
        width: SIZE.width - 2,
        height: SIZE.height,
    });
    assert!(matches!(
        system.process_stereo(2.0, &image, &narrow),
        Err(VioError::Input(ProcessError::StereoSizeMismatch { .. }))
    ));
    assert_eq!(system.counters().frames, 1);
}

#[test]
fn a_pair_off_the_calibrated_resolution_is_refused() {
    let Ok(mut system) = VioSystem::build(vio_config(), stereo_imu_rig()) else {
        unreachable!()
    };
    let half = black(ImageSize {
        width: SIZE.width / 2,
        height: SIZE.height / 2,
    });
    assert!(matches!(
        system.process_stereo(1.0, &half, &half),
        Err(VioError::Input(ProcessError::RigSizeMismatch {
            camera: 0,
            ..
        }))
    ));
    assert_eq!(system.counters().frames, 0);
}

/// Under `frontend: Inject` the system takes tracks and checks each frame's
/// stamp as it does a pair's.
#[test]
fn an_injected_frontend_takes_tracks_in_stamp_order() {
    let mut system = system(VioFrontend::Inject);
    let tracks = [Observation {
        landmark: 3,
        camera: 0,
        pixel: [10.0, 20.0],
    }];
    // No IMU yet: the estimator sees the tracks and gives no estimate.
    assert!(matches!(
        system.process_tracks(2.0, &tracks),
        Err(VioError::Odometry(OdometryError::NoGravity))
    ));
    assert_eq!(system.tracks(), Some(&tracks[..]));
    assert!(matches!(
        system.process_tracks(2.0, &tracks),
        Err(VioError::Input(ProcessError::NonMonotonicTimestamp { .. }))
    ));
    assert!(matches!(
        system.process_tracks(f64::NAN, &tracks),
        Err(VioError::Input(ProcessError::NonFiniteTimestamp { .. }))
    ));
    assert_eq!(system.counters().frames, 1);
}

/// The default flow frontend refuses tracks and dumps what it tracked.
#[test]
fn the_flow_frontend_refuses_tracks_and_dumps_its_own() {
    let mut system = system(VioFrontend::Flow);
    assert!(system.tracks().is_none());
    assert!(matches!(
        system.process_tracks(1.0, &[]),
        Err(VioError::Odometry(OdometryError::ImagesExpected))
    ));
    let image = black(SIZE);
    assert!(system.process_stereo(2.0, &image, &image).is_err());
    assert_eq!(system.tracks(), Some(&[][..]));
}

/// The estimator refuses input of the wrong kind and malformed tracks
/// without counting a frame; the frame's stamp is taken all the same.
#[test]
fn a_refused_frame_takes_its_stamp() {
    let mut injected = system(VioFrontend::Inject);
    let image = black(SIZE);
    let track = |landmark| Observation {
        landmark,
        camera: 0,
        pixel: [10.0, 20.0],
    };
    assert!(matches!(
        injected.process_stereo(1.0, &image, &image),
        Err(VioError::Odometry(OdometryError::TracksExpected))
    ));
    assert!(matches!(
        injected.process_tracks(2.0, &[track(4), track(3)]),
        Err(VioError::Odometry(OdometryError::InvalidTracks))
    ));
    assert!(injected.tracks().is_none());
    assert_eq!(injected.counters().frames, 0);
    assert!(matches!(
        injected.process_tracks(2.0, &[track(3), track(4)]),
        Err(VioError::Input(ProcessError::NonMonotonicTimestamp { .. }))
    ));
}
