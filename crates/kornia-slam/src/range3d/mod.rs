//! Clouds from a depth camera on a ground robot.
//!
//! [`DepthToCloud`] turns depth images into clouds without the pixels whose
//! depth is no surface, by the [`RangeNoise`] of the sensor. [`level_mount`]
//! corrects the mount of the sensor by the floor that a cloud sees.

mod depth;
mod level;
mod noise;
#[cfg(test)]
mod tests;

use kornia_3d::depth::DepthError;
use kornia_image::ImageError;

pub use depth::{DepthCloudConfig, DepthToCloud};
pub use level::level_mount;
pub use noise::RangeNoise;

/// Errors of this module.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Range3dError {
    /// A configuration field is out of range.
    #[error("invalid 3D range configuration: {0}")]
    InvalidConfig(&'static str),
    /// A point of the cloud is not finite.
    #[error("the cloud must be finite")]
    NonFiniteCloud,
    /// A pose that is not finite or not rigid.
    #[error("the pose must be a finite rigid transform")]
    InvalidPose,
    #[error(transparent)]
    Depth(#[from] DepthError),
    #[error(transparent)]
    Image(#[from] ImageError),
}
