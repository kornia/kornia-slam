use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::{DepthImage, DepthSample};
use kornia_3d::registration::DepthNoise;
use kornia_image::{Image, ImageSize};
use kornia_imgproc::depth::{DepthPixel, flying_pixel_mask};

use super::Range3dError;
use crate::config_check::{check_fields, is_not_negative, is_positive};

/// Configuration of [`DepthToCloud`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct DepthCloudConfig {
    /// Depths kept, metres. Stereo depth gets noisy with the square of the
    /// range: far points cost time and add little.
    pub min_depth: f64,
    pub max_depth: f64,
    /// A pixel is flying when it is this many standard deviations from the
    /// median of its neighbours. For stereo this holds at `max_depth` only:
    /// nearer, the limit shrinks with the depth and the noise with its square,
    /// so a pixel must be further off to count.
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

const NO_PIXELS: ImageSize = ImageSize {
    width: 0,
    height: 0,
};

/// Turns depth images into clouds, reusing its buffers.
pub struct DepthToCloud {
    config: DepthCloudConfig,
    noise: DepthNoise,
    keep: Image<u8, 1>,
}

impl DepthToCloud {
    /// # Errors
    ///
    /// [`Range3dError::InvalidConfig`] if a field, or the noise at `max_depth`,
    /// is out of range.
    pub fn new(config: DepthCloudConfig, noise: DepthNoise) -> Result<Self, Range3dError> {
        let depths = is_not_negative(config.min_depth)
            && config.max_depth.is_finite()
            && config.min_depth < config.max_depth;
        check_fields(&[
            (depths, "min_depth and max_depth"),
            (config.flying_sigmas > 0.0, "flying_sigmas"),
            (config.min_valid <= 9, "min_valid"),
            (is_positive(noise.depth_sigma(config.max_depth)), "noise"),
        ])
        .map_err(Range3dError::InvalidConfig)?;
        Ok(Self {
            config,
            noise,
            keep: Image::from_size_val(NO_PIXELS, 0)?,
        })
    }

    /// Writes the points of `depth` to `points` (cleared first), in the
    /// optical frame, metres. Pixels that are missing, flying, too near or too
    /// far are left out. So are objects about one pixel wide, a thin pole for
    /// one: nothing tells them from a flying pixel.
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
        if self.keep.size() != depth.size() {
            self.keep = Image::from_size_val(depth.size(), 0)?;
        }
        let c = &self.config;
        let meter = f64::from(depth.meter());
        let nearest = c.flying_sigmas * self.noise.depth_sigma(c.min_depth) * meter;
        let farthest = c.flying_sigmas * self.noise.depth_sigma(c.max_depth) / c.max_depth;
        flying_pixel_mask(
            depth.image(),
            &mut self.keep,
            nearest as f32,
            farthest as f32,
            c.min_valid,
        )?;
        for flying in self.keep.as_slice_mut() {
            *flying = !*flying;
        }
        depth.to_pointcloud_into(camera, Some(&self.keep), points, None)?;
        points.retain(|p| (c.min_depth..=c.max_depth).contains(&p[2]));
        Ok(())
    }
}
