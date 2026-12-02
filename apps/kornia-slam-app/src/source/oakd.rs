//! Live OAK-D camera settings; the device itself needs the `oakd` feature.

use std::path::{Path, PathBuf};

use kornia_slam::SensorSelection;
use serde::Deserialize;

use super::{OpenedSource, Rectification, SourceError, positive, resolve};

#[cfg(feature = "oakd")]
mod device;

#[cfg(feature = "oakd")]
use device::{OakdRequest, OakdSource};

/// A live OAK-D camera: CamB mono, or CamB+CamC stereo, optionally with the IMU.
/// Both are rectified with the device's factory calibration unless `calib` is set.
#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(not(feature = "oakd"), expect(dead_code))]
#[serde(deny_unknown_fields)]
pub struct OakdConfig {
    /// 0 runs until stopped.
    #[serde(default)]
    pub max_frames: usize,
    /// Streamed resolution; a `calib` YAML's resolution wins.
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default = "default_fps")]
    pub fps: f32,
    /// IMU rate (Hz) when the system uses the IMU; at most 400.
    #[serde(default = "default_imu_hz")]
    pub imu_hz: u32,
    /// Stereo calibration YAML overriding the factory calibration.
    #[serde(default)]
    pub calib: Option<PathBuf>,
}

fn default_width() -> u32 {
    640
}

fn default_height() -> u32 {
    400
}

fn default_fps() -> f32 {
    30.0
}

fn default_imu_hz() -> u32 {
    200
}

impl OakdConfig {
    pub(super) fn validate(&self, sensors: SensorSelection) -> Result<(), String> {
        positive("fps", self.fps.into())?;
        if sensors.imu {
            positive("imu_hz", self.imu_hz.into())?;
        }
        positive("width", self.width.into())?;
        positive("height", self.height.into())?;
        self.factory_intrinsics_match_stream()
    }

    /// depthai-core scales the factory intrinsics for a letterboxed image when a
    /// 16:10 sensor is asked for 4:3 or narrower, but the stream is cropped, so
    /// those sizes need a `calib` YAML.
    fn factory_intrinsics_match_stream(&self) -> Result<(), String> {
        let aspect = self.width as f32 / self.height as f32;
        if self.calib.is_none() && aspect <= 1.34 {
            return Err(format!(
                "{}x{} is 4:3 or narrower, where the factory intrinsics do not match the \
                 cropped stream; use a 16:10 size such as 640x400, or give `calib`",
                self.width, self.height
            ));
        }
        Ok(())
    }

    pub(super) fn resolve_paths(&mut self, base_dir: &Path) {
        if let Some(calib) = &mut self.calib {
            resolve(calib, base_dir);
        }
    }

    #[cfg(feature = "oakd")]
    pub(super) fn open(
        &self,
        sensors: SensorSelection,
        rectification: Rectification,
    ) -> Result<OpenedSource, SourceError> {
        let request = OakdRequest {
            width: self.width,
            height: self.height,
            fps: self.fps,
            imu_hz: if sensors.imu { self.imu_hz } else { 0 },
            stereo: sensors.cameras == kornia_slam::CameraSelection::Stereo,
            calib: self.calib.as_deref(),
            max_frames: self.max_frames,
        };
        let source = OakdSource::open(&request, rectification)?;
        Ok(OpenedSource {
            summary: None,
            source: Box::new(source),
        })
    }

    #[cfg(not(feature = "oakd"))]
    pub(super) fn open(
        &self,
        _sensors: SensorSelection,
        _rectification: Rectification,
    ) -> Result<OpenedSource, SourceError> {
        Err(SourceError::other(
            "this build has no OAK-D support; rebuild with `--features oakd`",
        ))
    }
}
