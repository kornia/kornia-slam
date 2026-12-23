use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::{DepthImage, DepthSample};
use kornia_image::Image;
use kornia_imgproc::depth::{DepthPixel, flying_pixel_mask};

use super::{Range3dError, RangeNoise};
use crate::config_check::{check_fields, is_not_negative};

/// Configuration of [`DepthToCloud`].
#[derive(Debug, Clone, Copy)]
pub struct DepthCloudConfig {
    /// Depths kept, metres. Stereo depth gets noisy with the square of the
    /// range: far points cost time and add little.
    pub min_depth: f64,
    pub max_depth: f64,
    /// A pixel is flying when it is this many standard deviations from its
    /// neighbours.
    pub flying_sigmas: f64,
    /// Fewest valid pixels of the 3x3 window around a pixel, itself included.
    pub min_valid: usize,
}

impl Default for DepthCloudConfig {
    fn default() -> Self {
        Self {
            min_depth: 0.2,
            max_depth: 4.0,
            flying_sigmas: 3.0,
            min_valid: 5,
        }
    }
}

/// Turns depth images into clouds, reusing its buffers.
pub struct DepthToCloud {
    config: DepthCloudConfig,
    noise: RangeNoise,
    keep: Option<Image<u8, 1>>,
}

impl DepthToCloud {
    /// # Errors
    ///
    /// [`Range3dError::InvalidConfig`] if a field is out of range.
    pub fn new(config: DepthCloudConfig, noise: RangeNoise) -> Result<Self, Range3dError> {
        let depths = is_not_negative(config.min_depth)
            && config.max_depth.is_finite()
            && config.min_depth < config.max_depth;
        check_fields(&[
            (depths, "min_depth and max_depth"),
            (config.flying_sigmas > 0.0, "flying_sigmas"),
            (config.min_valid <= 9, "min_valid"),
            (noise.is_valid(), "noise"),
        ])
        .map_err(Range3dError::InvalidConfig)?;
        Ok(Self {
            config,
            noise,
            keep: None,
        })
    }

    /// Writes the points of `depth` to `points` (cleared first), in the
    /// optical frame, metres. Missing, flying and too far pixels are left out.
    ///
    /// # Errors
    ///
    /// [`Range3dError::Image`] or [`Range3dError::Depth`] if the image or the
    /// camera is not usable.
    pub fn convert<T: DepthPixel + DepthSample>(
        &mut self,
        depth: &DepthImage<T>,
        camera: &PinholeCamera,
        points: &mut Vec<[f64; 3]>,
    ) -> Result<(), Range3dError> {
        points.clear();
        let mut mask = match self.keep.take().filter(|m| m.size() == depth.size()) {
            Some(mask) => mask,
            None => Image::from_size_val(depth.size(), 0)?,
        };
        let c = &self.config;
        let meter = f64::from(depth.meter());
        let nearest = c.flying_sigmas * self.noise.along(c.min_depth) * meter;
        let farthest = c.flying_sigmas * self.noise.along(c.max_depth) / c.max_depth;
        flying_pixel_mask(
            depth.image(),
            &mut mask,
            nearest as f32,
            farthest as f32,
            c.min_valid,
        )?;
        for flying in mask.as_slice_mut() {
            *flying = !*flying;
        }
        depth.to_pointcloud_into(camera, Some(&mask), points, None)?;
        points.retain(|p| (c.min_depth..=c.max_depth).contains(&p[2]));
        self.keep = Some(mask);
        Ok(())
    }
}
