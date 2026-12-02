//! Stereo calibration for non-rectified sources (e.g. an OAK-D mono pair).
//!
//! Per-camera intrinsics + Brown-Conrady distortion, plus the left→right
//! extrinsic, loaded from YAML or read off a device, to build a
//! [`StereoRectifier`]. Distortion is the 8-coefficient OpenCV
//! order `[k1, k2, p1, p2, k3, k4, k5, k6]`; the rotation is row-major 3×3 and
//! the translation is in metres.
//!
//! TODO: this is a generic stereo-calibration loader; move it upstream next to
//! `kornia_3d::stereo::StereoRectifier`.

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;
use serde::Deserialize;

use kornia_3d::stereo::{CameraCalib, StereoError, StereoRectifier};

/// One eye's pinhole intrinsics (pixels) and distortion.
#[derive(Deserialize)]
pub struct StereoEye {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// `[k1, k2, p1, p2, k3, k4, k5, k6]` (OpenCV order).
    pub distortion: [f64; 8],
}

/// Stereo calibration (see module docs for the conventions).
#[derive(Deserialize)]
pub struct StereoCalib {
    /// Image width (pixels) both views are calibrated for.
    pub width: usize,
    /// Image height (pixels) both views are calibrated for.
    pub height: usize,
    pub left: StereoEye,
    pub right: StereoEye,
    /// Left→right rotation (`X_right = R · X_left + t`), row-major 3×3.
    pub r_left_to_right: [f64; 9],
    /// Left→right translation in metres.
    pub t_left_to_right_m: [f64; 3],
}

impl StereoCalib {
    /// Loads a calibration YAML from `path`.
    pub fn load(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_yaml::from_str(&text)?)
    }

    /// Builds a [`StereoRectifier`] from this calibration.
    pub fn rectifier(&self) -> Result<StereoRectifier, StereoError> {
        let calib = |c: &StereoEye| CameraCalib {
            width: self.width,
            height: self.height,
            fx: c.fx,
            fy: c.fy,
            cx: c.cx,
            cy: c.cy,
            distortion: PolynomialDistortion {
                k1: c.distortion[0],
                k2: c.distortion[1],
                p1: c.distortion[2],
                p2: c.distortion[3],
                k3: c.distortion[4],
                k4: c.distortion[5],
                k5: c.distortion[6],
                k6: c.distortion[7],
            },
        };
        // Read as column-major, a row-major array is the transpose.
        let r = Mat3F64::from_cols_array(&self.r_left_to_right).transpose();
        let t = Vec3F64::from_array(self.t_left_to_right_m);
        StereoRectifier::from_calib(&calib(&self.left), &calib(&self.right), r, t)
    }
}
