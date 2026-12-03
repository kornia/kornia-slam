//! The `pipeline: Vio(..)` runtime.

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_image::{Image, ImageSize};
use kornia_sensors::{RigCamera, SensorRig};

use crate::odometry::{VioError, VioPipeline, VioSystem};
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
fn max_states_is_basalts_unless_the_run_file_sets_it() {
    use crate::odometry::SlidingWindowOdometry;
    let states = |max_states| {
        let config = VioPipeline {
            max_states,
            ..VioPipeline::default()
        };
        let Ok(Some(odometry)) = SlidingWindowOdometry::new(&config, &stereo_imu_rig()) else {
            unreachable!()
        };
        odometry.window.tuning.max_states
    };
    assert_eq!(states(None), 3);
    assert_eq!(states(Some(20)), 20);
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

/// Two cameras 60° apart, the second of another resolution, with an IMU.
fn turned_rig() -> SensorRig {
    let turn = kornia_algebra::SO3F64::exp(kornia_algebra::Vec3F64::new(0.0, 1.05, 0.0)).matrix();
    let Ok(rig) = SensorRig::from_cameras(vec![
        RigCamera::primary(camera(), SIZE),
        RigCamera::new(
            camera(),
            OTHER,
            Pose3d::new(turn, kornia_algebra::Vec3F64::new(0.1, 0.0, 0.0)),
        ),
    ]) else {
        unreachable!()
    };
    rig.with_imu(Pose3d::IDENTITY)
}

const OTHER: ImageSize = ImageSize {
    width: 320,
    height: 200,
};

/// A non-rectified two-camera rig runs under `cameras: Rig`; each image is
/// checked against its own camera's resolution before the estimator sees it.
#[test]
fn a_two_camera_rig_takes_one_image_per_camera() {
    let config = SystemConfig {
        sensors: SensorSelection {
            cameras: CameraSelection::Rig,
            imu: true,
        },
        ..vio_config()
    };
    let Ok(mut system) = VioSystem::build(config, turned_rig()) else {
        unreachable!()
    };
    let (primary, other) = (black(SIZE), black(OTHER));
    assert!(matches!(
        system.process_rig(1.0, &[&primary]),
        Err(VioError::Input(ProcessError::RigImageCount {
            expected: 2,
            got: 1
        }))
    ));
    assert!(matches!(
        system.process_rig(1.0, &[&primary, &primary]),
        Err(VioError::Input(ProcessError::RigSizeMismatch {
            camera: 1,
            ..
        }))
    ));
    assert_eq!(system.counters().frames, 0);
    // No IMU yet: the estimator sees the frame and gives no estimate.
    assert!(matches!(
        system.process_rig(1.0, &[&primary, &other]),
        Err(VioError::Odometry(_))
    ));
    assert_eq!(system.counters().frames, 1);
}
