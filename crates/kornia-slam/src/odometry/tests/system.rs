//! The `pipeline: Vio(..)` runtime.

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_image::{Image, ImageSize};
use kornia_sensors::SensorRig;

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
