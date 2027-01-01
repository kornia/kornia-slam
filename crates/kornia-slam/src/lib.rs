//! Visual odometry and SLAM building blocks for kornia-rs.
//!
//! [`SlamSystem`] is the runtime: [`SlamSystem::build`] assembles it from a
//! [`SystemConfig`] and the source's calibrated [`SensorRig`], and
//! [`SlamSystem::process_imu`] buffers IMU samples as they arrive and
//! [`SlamSystem::process_image`] tracks one image (or
//! [`SlamSystem::process_stereo`] a stereo pair).
//! Images are in the coordinates of the rig's primary camera, rectified for
//! stereo; for a fisheye primary they are the raw fisheye images, and the
//! system maps their keypoints into the camera's undistorted pinhole
//! ([`RigCamera::pinhole`]).
//!
//! ```no_run
//! # use kornia_3d::camera::PinholeCamera;
//! # use kornia_image::{Image, ImageSize};
//! use kornia_slam::{SystemConfig, SensorRig, SlamSystem};
//!
//! # fn run(camera: PinholeCamera, size: ImageSize, images: Vec<Image<u8, 1>>) -> Result<(), Box<dyn std::error::Error>> {
//! let mut system = SlamSystem::build(SystemConfig::default(), SensorRig::mono(camera, size))?;
//! for (idx, image) in images.iter().enumerate() {
//!     let result = system.process_image(idx as f64 / 20.0, image)?;
//!     println!("{idx}: {:?}", result.status);
//! }
//! # Ok(())
//! # }
//! ```

/// `eprintln!` only when `KORNIA_SLAM_DEBUG` is set. The solvers' diagnostic lines run per solve
/// (~100 unbuffered writes a keyframe); on an embedded host whose stderr is a file on eMMC they
/// blocked the caller's solve thread on journal commits for seconds (2026-10-11, XLeRobot).
macro_rules! debug_eprintln {
    ($($arg:tt)*) => {
        if $crate::debug_enabled() {
            eprintln!($($arg)*);
        }
    };
}

/// Whether [`debug_eprintln!`] prints: `KORNIA_SLAM_DEBUG` set to anything, read once.
pub(crate) fn debug_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KORNIA_SLAM_DEBUG").is_some())
}

pub mod calibration;
mod config_check;
pub mod features;
pub mod frame;
pub(crate) mod frontend;
pub mod fusion;
pub mod graph;
pub(crate) mod guided_match;
pub mod inertial;
pub mod initialization;
pub mod loop_closure;
pub mod mapping;
pub mod odometry;
pub(crate) mod overlap;
pub mod planar;
mod pose_conversion;
pub mod range3d;
pub mod rectify;
pub mod rig;
pub(crate) mod solver;
pub mod stereo;
pub mod system;
pub mod tracking;
pub mod trajectory;

pub use features::{Descriptor, DescriptorSet, Features, RBrief, ScalePyramid};
pub use frame::Frame;
pub use frontend::FrontendObservation;
pub use kornia_sensors::{ImuCalibration, RigCamera, SensorRig};
pub use loop_closure::{LoopClosingConfig, LoopClosureEvent};
#[cfg(feature = "serde")]
pub use system::LoadError;
pub use system::{
    BuildError, CameraSelection, ConfigError, LoopClosingExecution, LoopClosingMode, ProcessError,
    SensorSelection, SlamSystem, SystemConfig, TrackingResult, TrackingStatus,
};
pub use tracking::{
    KeyframeInsertionStrategy, KeyframePolicy, MapProjectionEstimator, TrackingTimings,
};
