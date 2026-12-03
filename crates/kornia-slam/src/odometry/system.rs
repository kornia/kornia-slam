//! [`VioSystem`]: the `pipeline: Vio(..)` runtime over a source's rig.

use kornia_image::Image;
use kornia_sensors::SensorRig;
use kornia_sensors::imu::ImuMeasurement;

use super::{
    OdometryCounters, OdometryError, OdometryOutput, SlidingWindowOdometry, TrackDeath, TrackPoint,
};
use crate::system::input::{validate_rig_images, validate_stereo_pair};
use crate::system::{BuildError, ConfigError, PipelineDefinition, ProcessError, SystemConfig};

/// Why a stereo pair got no estimate.
#[derive(Debug, thiserror::Error)]
pub enum VioError {
    /// The pair was refused before the estimator saw it; nothing changed.
    #[error(transparent)]
    Input(#[from] ProcessError),
    /// The estimator saw the pair and gave no estimate. A window error
    /// restarts the window at the next pair; a flow-frontend error keeps it,
    /// and the next pair preintegrates from the last estimated one.
    #[error(transparent)]
    Odometry(#[from] OdometryError),
}

/// The sliding-window odometry a `pipeline: Vio(..)` configuration
/// describes, on the two cameras and IMU of the source's rig: a rectified
/// stereo pair or any two-camera rig.
pub struct VioSystem {
    rig: SensorRig,
    odometry: SlidingWindowOdometry,
    /// Timestamp (s) of the last pair the estimator saw.
    last_pair_sec: Option<f64>,
    output: Option<OdometryOutput>,
}

impl VioSystem {
    /// Builds the estimator `config` describes from the source's rig,
    /// restricted to the selected sensors.
    pub fn build(config: SystemConfig, rig: SensorRig) -> Result<Self, BuildError> {
        let PipelineDefinition::Vio(vio) = &config.pipeline else {
            return Err(ConfigError::PipelineNotVio.into());
        };
        config.validate()?;
        let rig = config.sensors.select_rig(rig)?;
        let odometry = SlidingWindowOdometry::new(vio, &rig)?.ok_or(ConfigError::MissingSensor(
            "two cameras with the camera-to-body extrinsic",
        ))?;
        Ok(Self {
            rig,
            odometry,
            last_pair_sec: None,
            output: None,
        })
    }

    /// The selected rig the estimator runs on.
    pub fn rig(&self) -> &SensorRig {
        &self.rig
    }

    /// Queues IMU samples (body frame, timestamps in s on the image clock).
    pub fn process_imu(&mut self, samples: &[ImuMeasurement]) {
        self.odometry.push_imu(samples);
    }

    /// Tracks one rectified pair taken at `timestamp_sec` and returns the
    /// newest state of the window.
    ///
    /// # Errors
    ///
    /// [`VioError::Input`] for a pair that is empty, of mismatched sizes, off
    /// the rig's calibrated resolution or not later than the previous pair;
    /// the estimator is untouched.
    /// [`VioError::Odometry`] when the estimator gave no estimate for it.
    pub fn process_stereo(
        &mut self,
        timestamp_sec: f64,
        left: &Image<u8, 1>,
        right: &Image<u8, 1>,
    ) -> Result<OdometryOutput, VioError> {
        validate_stereo_pair(timestamp_sec, self.last_pair_sec, left, right)?;
        // The intrinsics and the row gate are in calibrated pixels.
        let calibrated = self.rig.primary().size;
        if left.size() != calibrated {
            return Err(ProcessError::RigSizeMismatch {
                camera: 0,
                image: left.size(),
                calibrated,
            }
            .into());
        }
        self.last_pair_sec = Some(timestamp_sec);
        let output = self.odometry.process_pair(timestamp_sec, [left, right]);
        self.output = output.as_ref().ok().copied();
        Ok(output?)
    }

    /// Tracks one image per rig camera taken at `timestamp_sec`, the primary
    /// first, and returns the newest state of the window.
    ///
    /// # Errors
    ///
    /// [`VioError::Input`] for a wrong image count, an empty image, one off
    /// its camera's calibrated resolution or a stamp not later than the
    /// previous frame's; the estimator is untouched.
    /// [`VioError::Odometry`] when the estimator gave no estimate for it.
    pub fn process_rig(
        &mut self,
        timestamp_sec: f64,
        images: &[&Image<u8, 1>],
    ) -> Result<OdometryOutput, VioError> {
        validate_rig_images(
            timestamp_sec,
            self.last_pair_sec,
            images,
            self.rig.cameras(),
        )?;
        let &[first, second] = images else {
            return Err(ProcessError::RigImageCount {
                expected: 2,
                got: images.len(),
            }
            .into());
        };
        self.last_pair_sec = Some(timestamp_sec);
        let output = self.odometry.process_pair(timestamp_sec, [first, second]);
        self.output = output.as_ref().ok().copied();
        Ok(output?)
    }

    /// The estimate of the last pair, `None` when it got none.
    pub fn output(&self) -> Option<&OdometryOutput> {
        self.output.as_ref()
    }

    /// The estimator's run totals.
    pub fn counters(&self) -> &OdometryCounters {
        self.odometry.counters()
    }

    /// The flow observations of the last pair the estimator saw.
    pub fn tracks(&self) -> impl Iterator<Item = TrackPoint> + '_ {
        self.odometry.tracks()
    }

    /// The tracks the last pair dropped, at their last pixel, and why.
    pub fn track_deaths(&self) -> impl Iterator<Item = (TrackPoint, TrackDeath)> + '_ {
        self.odometry.track_deaths()
    }
}
