//! Frame sources: offline datasets (EuRoC, Hilti, LaMAria, TUM-VI, MCAP recordings) and live
//! cameras (OAK-D, UVC) behind one [`FrameSource`] trait. Each source module
//! also owns the run-file settings it is opened from.

pub mod euroc;
pub mod hilti;
pub mod lamaria;
pub mod mcap;
pub mod oakd;
pub mod tumvi;
pub mod uvc;

use std::path::{Path, PathBuf};

use kornia_3d::camera::Camera;
use kornia_3d::pose::Pose3d;
use kornia_image::{Image, ImageSize};
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::{decode_image_jpeg_layout, decode_image_jpeg_mono8, decode_image_jpeg_rgb8};
use kornia_sensors::imu::ImuMeasurement;
use kornia_sensors::rig_calibration::{RigCalibration, rig_cameras_from_body_extrinsics};
use kornia_sensors::{ImuCalibration, SensorRig};
use serde::Deserialize;

use crate::datasets::StereoRectifier;
use crate::datasets::euroc::GroundTruthPose;
use kornia_slam::rectify::{RemapQuantisation, StereoRemap};
use kornia_slam::{CameraSelection, SensorSelection};

use euroc::EurocConfig;
use hilti::HiltiConfig;
use lamaria::LamariaConfig;
use mcap::McapConfig;
use oakd::OakdConfig;
use tumvi::TumViConfig;
use uvc::UvcConfig;

/// One frame yielded by a source.
pub struct FrameItem {
    /// Absolute frame index (source-defined; EuRoC counts samples, OAK-D counts received frames).
    pub idx: usize,
    /// Capture timestamp in seconds (host clock for live sources).
    pub timestamp_sec: f64,
    /// The source's own integer stamp (ns) when it has one (dataset files),
    /// for output that must match it exactly.
    pub timestamp_ns: Option<i64>,
    /// Grayscale image (rectified left view when the source is stereo).
    pub image: Image<u8, 1>,
    /// Rectified right view, when the source provides a stereo pair.
    pub right_image: Option<Image<u8, 1>>,
    /// Images of the other rig cameras, in rig order after `image` (the
    /// primary), when the source yields a multi-camera rig.
    pub rig_images: Vec<Image<u8, 1>>,
    /// IMU samples between the previous yielded camera frame and this one.
    pub imu_samples: Vec<ImuMeasurement>,
}

/// Pull-based interface for frame producers.
///
/// `next_frame` returns `Ok(None)` when the stream is exhausted. Offline
/// datasets exhaust after their last sample; live sources may exhaust when
/// their `max_frames` is reached.
pub trait FrameSource {
    /// Calibration of the sensors behind this source. Must be valid before the
    /// first `next_frame` call. For a stereo source the camera is the rectified
    /// one shared by both views, and the IMU extrinsic (when present) refers to it.
    /// A source of raw fisheye images declares their model as the camera's
    /// model, with the raw image size.
    fn rig(&self) -> SensorRig;

    /// Total frames the source will yield, if known.
    ///
    /// Live sources without a cap return `None`. The TUI uses this to render
    /// a progress bar; absent it, the bar shows elapsed-only.
    fn n_frames_hint(&self) -> Option<usize>;

    /// Pull the next frame. `Ok(None)` ⇒ end of stream.
    fn next_frame(&mut self) -> Result<Option<FrameItem>, SourceError>;
}

/// Errors returned from a [`FrameSource`].
#[derive(thiserror::Error, Debug)]
pub enum SourceError {
    /// I/O error reading a frame from disk.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Other error (dataset parse, image decode, device error).
    #[error("{0}")]
    Other(Box<dyn std::error::Error + Send + Sync + 'static>),
}

impl SourceError {
    /// Wrap any boxable error as a `SourceError::Other`.
    pub fn other<E>(err: E) -> Self
    where
        E: Into<Box<dyn std::error::Error + Send + Sync + 'static>>,
    {
        Self::Other(err.into())
    }
}

/// A source opened from its run configuration.
pub struct OpenedSource {
    pub source: Box<dyn FrameSource>,
    /// Ground truth for evaluation; `None` when the dataset has none.
    pub ground_truth: Option<Vec<GroundTruthPose>>,
    /// One line describing what will be read, for the startup log.
    pub summary: Option<String>,
}

/// Where a run's frames come from.
#[derive(Debug, Clone, Deserialize)]
pub enum SourceConfig {
    Euroc(EurocConfig),
    Hilti(HiltiConfig),
    Lamaria(LamariaConfig),
    Mcap(McapConfig),
    Oakd(OakdConfig),
    TumVi(TumViConfig),
    Uvc(UvcConfig),
}

impl SourceConfig {
    /// Checks, before anything is opened, that the source can provide the
    /// selected sensors and has the settings it needs. `SlamSystem::build`
    /// checks the opened source's calibration again.
    pub fn validate(&self, sensors: SensorSelection) -> Result<(), String> {
        match self {
            Self::Euroc(_) => Ok(()),
            Self::Hilti(hilti) => hilti.validate(sensors),
            Self::Lamaria(lamaria) => lamaria.validate(sensors),
            Self::Mcap(mcap) => mcap.validate(sensors),
            Self::Oakd(oakd) => oakd.validate(sensors),
            Self::TumVi(tumvi) => tumvi.validate(sensors),
            Self::Uvc(uvc) => uvc.validate(sensors),
        }
    }

    /// Whether the source rectifies a raw stereo pair, so that
    /// `RunConfig.rectification` applies to it.
    pub fn rectifies_stereo(&self) -> bool {
        matches!(self, Self::Euroc(_) | Self::Mcap(_) | Self::Oakd(_))
    }

    /// Resolves relative paths against `base_dir`.
    pub fn resolve_paths(&mut self, base_dir: &Path) {
        match self {
            Self::Euroc(euroc) => euroc.resolve_paths(base_dir),
            Self::Hilti(hilti) => hilti.resolve_paths(base_dir),
            Self::Lamaria(lamaria) => lamaria.resolve_paths(base_dir),
            Self::Mcap(mcap) => mcap.resolve_paths(base_dir),
            Self::Oakd(oakd) => oakd.resolve_paths(base_dir),
            Self::TumVi(tumvi) => tumvi.resolve_paths(base_dir),
            Self::Uvc(_) => {}
        }
    }

    /// Opens the source in the mode the selected sensors need; stereo pairs
    /// from raw cameras are rectified as `rectification` says.
    pub fn open(
        &self,
        sensors: SensorSelection,
        rectification: Rectification,
    ) -> Result<OpenedSource, SourceError> {
        let stereo = sensors.cameras == CameraSelection::Stereo;
        match self {
            Self::Euroc(euroc) => euroc.open(sensors.cameras, rectification),
            Self::Hilti(hilti) => hilti.open(sensors.imu),
            Self::Lamaria(lamaria) => lamaria.open(sensors),
            Self::Mcap(mcap) => mcap.open(stereo, rectification),
            Self::Oakd(oakd) => oakd.open(stereo, rectification),
            Self::TumVi(tumvi) => tumvi.open(sensors.imu),
            Self::Uvc(uvc) => uvc.open(),
        }
    }
}

/// A source's rig from per-camera body extrinsics `T_BC`, `primary` first, built
/// as a [`RigCalibration`] and checked by [`RigCalibration::to_sensor_rig`], the
/// path a rig calibration file takes. `imu` refers to the primary camera.
fn rig_from_body_extrinsics(
    cameras: &[(Camera, ImageSize, Pose3d)],
    primary: usize,
    imu: Option<ImuCalibration>,
) -> Result<SensorRig, SourceError> {
    let mut rig = SensorRig::from_cameras(rig_cameras_from_body_extrinsics(cameras, primary))
        .map_err(SourceError::other)?;
    rig.imu = imu;
    RigCalibration::from_sensor_rig(&rig)
        .to_sensor_rig()
        .map_err(SourceError::other)
}

/// Decode a JPEG payload to a luma8 image. Mono JPEGs are decoded directly;
/// RGB JPEGs (used by the `compressed` channel) are decoded then converted.
fn decode_jpeg_to_luma(
    jpeg_bytes: &[u8],
) -> Result<Image<u8, 1>, Box<dyn std::error::Error + Send + Sync>> {
    let layout = decode_image_jpeg_layout(jpeg_bytes)?;
    let size = layout.image_size;
    match layout.channels {
        1 => {
            let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
            decode_image_jpeg_mono8(jpeg_bytes, &mut dst)?;
            Ok(dst)
        }
        3 => {
            let mut rgb = Image::<u8, 3>::from_size_val(size, 0)?;
            decode_image_jpeg_rgb8(jpeg_bytes, &mut rgb)?;
            let mut gray = Image::<u8, 1>::from_size_val(size, 0)?;
            gray_from_rgb_u8(&rgb, &mut gray)?;
            Ok(gray)
        }
        n => Err(format!("unsupported JPEG channel count: {n} (want 1 or 3)").into()),
    }
}

fn resolve(path: &mut PathBuf, base_dir: &Path) {
    if path.is_relative() {
        *path = base_dir.join(&*path);
    }
}

fn mono_only(source: &str, sensors: SensorSelection) -> Result<(), String> {
    if sensors.cameras == CameraSelection::Stereo {
        return Err(format!("{source} provides monocular images only"));
    }
    Ok(())
}

fn no_imu(source: &str, sensors: SensorSelection) -> Result<(), String> {
    if sensors.imu {
        return Err(format!("{source} provides no IMU data"));
    }
    Ok(())
}

/// Stereo from a raw camera pair needs a calibration to rectify it with.
fn stereo_needs_calib(
    source: &str,
    sensors: SensorSelection,
    calib: Option<&Path>,
) -> Result<(), String> {
    if sensors.cameras == CameraSelection::Stereo && calib.is_none() {
        return Err(format!("{source} with stereo cameras needs `calib`"));
    }
    Ok(())
}

fn positive(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} is {value}, but must be finite and > 0"))
    }
}

fn finite(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("{name} must be finite"))
    }
}

/// Startup line for a dataset read through a frame window.
fn dataset_summary(total: usize, start: usize, n_frames: Option<usize>) -> String {
    format!(
        "Dataset: {total} frames (processing {start}..{})",
        start + n_frames.unwrap_or(0)
    )
}

/// Datasets report missing ground truth as an empty list.
fn non_empty(poses: Vec<GroundTruthPose>) -> Option<Vec<GroundTruthPose>> {
    (!poses.is_empty()).then_some(poses)
}

/// How a raw stereo pair is rectified (`RunConfig.rectification`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub enum Rectification {
    /// kornia-rs `remap_u8` on the f32 maps, on rayon rows.
    #[default]
    RemapF32,
    /// Precomputed fixed-point tables, on the source thread. The same bytes
    /// as `RemapF32`.
    FixedPoint,
}

/// A [`StereoRectifier`] and, for [`Rectification::FixedPoint`], its tables.
pub struct PairRectifier {
    rectifier: StereoRectifier,
    tables: Option<StereoRemap>,
}

impl PairRectifier {
    pub fn new(rectifier: StereoRectifier, mode: Rectification) -> Result<Self, SourceError> {
        let tables = match mode {
            Rectification::RemapF32 => None,
            Rectification::FixedPoint => Some(
                StereoRemap::new(&rectifier, RemapQuantisation::Q10Trunc)
                    .map_err(SourceError::other)?,
            ),
        };
        Ok(Self { rectifier, tables })
    }

    /// Rectify a raw stereo pair into freshly allocated `(left, right)` images.
    fn rectify(
        &self,
        left: &Image<u8, 1>,
        right: &Image<u8, 1>,
    ) -> Result<(Image<u8, 1>, Image<u8, 1>), SourceError> {
        let mut left_rect = Image::from_size_val(left.size(), 0).map_err(SourceError::other)?;
        let mut right_rect = Image::from_size_val(right.size(), 0).map_err(SourceError::other)?;
        match &self.tables {
            Some(tables) => tables
                .rectify(left, right, &mut left_rect, &mut right_rect)
                .map_err(SourceError::other)?,
            None => {
                self.rectifier
                    .rectify_left(left, &mut left_rect)
                    .map_err(SourceError::other)?;
                self.rectifier
                    .rectify_right(right, &mut right_rect)
                    .map_err(SourceError::other)?;
            }
        }
        Ok((left_rect, right_rect))
    }
}

impl std::ops::Deref for PairRectifier {
    type Target = StereoRectifier;

    fn deref(&self) -> &StereoRectifier {
        &self.rectifier
    }
}
