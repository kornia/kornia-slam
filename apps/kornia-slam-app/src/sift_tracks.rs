//! SIFT matches between keyframes for `session-build --sift-tracks`: the front end of
//! `scripts/lamaria/sd_ref/frontend.py` in the process, without its Python environment.
//!
//! Each keyframe's two images get RootSIFT. Mutual nearest neighbours between the cameras and
//! across the keyframe lags pass a ratio test, a descriptor distance gate and an
//! essential-matrix RANSAC on the rays. The keyframe poses are not read: a match stands on the
//! images alone, so an error of the seed does not remove it.
//!
//! As OpenCV does for `frontend.py`, SIFT first doubles the image: the smallest keypoints come
//! from that octave.

use std::collections::VecDeque;

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::{RansacParams, ransac_essential_5pt_normalized};
use kornia_algebra::Vec2F64;
use kornia_image::Image;
use kornia_imgproc::features::{
    DESCR_LEN, FirstOctave, SiftConfig, SiftConfigError, SiftWorkspace, l2_sq,
    sift_detect_and_compute, sift_match_descriptors,
};

use crate::session_build::{CAMERAS, LAGS, Match};

/// Lowe's ratio of the best to the second-best descriptor distance.
const RATIO: f32 = 0.78;
/// Largest distance of two matched RootSIFT descriptors, which have unit length.
const MAX_L2: f32 = 0.7;
/// The RANSAC's inlier threshold, in normalized image units.
const RANSAC_THRESHOLD: f64 = 0.004;
/// Scale step of the ORB pyramid, whose levels the session's octaves count.
const ORB_SCALE: f64 = 1.2;
const ORB_LEVELS: u8 = 8;

fn sift_config() -> SiftConfig {
    SiftConfig {
        n_features: 900,
        contrast_threshold: 0.006,
        edge_threshold: 12.0,
        sigma: 1.6,
        ..SiftConfig::default()
    }
}

/// A SIFT keypoint as the session stores it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Keypoint {
    pub(crate) pixel: Vec2F64,
    /// The ORB pyramid level of the SIFT octave, so the solve weights both features alike.
    pub(crate) octave: u8,
}

/// What matching reads of one image.
struct Described {
    rays: Vec<Vec2F64>,
    descriptors: Vec<f32>,
}

impl Described {
    fn descriptor(&self, i: usize) -> &[f32] {
        &self.descriptors[i * DESCR_LEN..][..DESCR_LEN]
    }
}

/// Matches the images of a sequence of keyframes, one keyframe at a time. Only the descriptors
/// of the keyframes a later one can still reach are kept.
#[derive(Default)]
pub(crate) struct SiftMatcher {
    workspace: SiftWorkspace,
    /// The latest keyframes, oldest first.
    recent: VecDeque<[Described; CAMERAS]>,
    keyframes: usize,
    matches: Vec<Match>,
}

impl SiftMatcher {
    /// Adds the next keyframe and returns its keypoints per camera.
    pub(crate) fn push(
        &mut self,
        images: &[Image<u8, 1>; CAMERAS],
        cameras: &[PinholeCamera; CAMERAS],
    ) -> Result<[Vec<Keypoint>; CAMERAS], SiftConfigError> {
        let (left, left_described) = extract(&mut self.workspace, &images[0], &cameras[0])?;
        let (right, right_described) = extract(&mut self.workspace, &images[1], &cameras[1])?;
        self.add([left_described, right_described]);
        Ok([left, right])
    }

    fn add(&mut self, described: [Described; CAMERAS]) {
        let k = self.keyframes;
        for lag in LAGS.into_iter().filter(|&lag| lag <= k) {
            let earlier = &self.recent[self.recent.len() - lag];
            for (camera, (a, b)) in earlier.iter().zip(&described).enumerate() {
                let images = (CAMERAS * (k - lag) + camera, CAMERAS * k + camera);
                self.matches.extend(matches(images, match_pair(a, b)));
            }
        }
        let [left, right] = &described;
        let images = (CAMERAS * k, CAMERAS * k + 1);
        self.matches
            .extend(matches(images, match_pair(left, right)));
        self.recent.push_back(described);
        if self.recent.len() > LAGS[LAGS.len() - 1] {
            self.recent.pop_front();
        }
        self.keyframes += 1;
    }

    /// The matches of all keyframes, by image `CAMERAS · keyframe + camera`.
    pub(crate) fn into_matches(self) -> Vec<Match> {
        self.matches
    }
}

/// `pairs` of keypoints as matches of two images. Chaining does not read the distance.
fn matches((a, b): (usize, usize), pairs: Vec<(usize, usize)>) -> impl Iterator<Item = Match> {
    pairs.into_iter().map(move |(i, j)| ((a, i), (b, j), 0))
}

fn extract(
    workspace: &mut SiftWorkspace,
    image: &Image<u8, 1>,
    camera: &PinholeCamera,
) -> Result<(Vec<Keypoint>, Described), SiftConfigError> {
    let gray: Vec<f32> = image.as_slice().iter().map(|&v| f32::from(v)).collect();
    let mut features = sift_detect_and_compute(
        workspace,
        &gray,
        image.width(),
        image.height(),
        &sift_config(),
        FirstOctave::Double,
        usize::MAX,
        false,
    )?;
    root_sift(&mut features.descriptors);
    let keypoints: Vec<Keypoint> = features
        .keypoints
        .iter()
        .map(|k| Keypoint {
            pixel: Vec2F64::new(f64::from(k.x), f64::from(k.y)),
            // The octave is the signed low byte, -1 for the doubled image; kornia-rs packs the
            // layer above it. The levels count from the doubled octave.
            octave: orb_level(k.octave as i8 + 1),
        })
        .collect();
    let rays = keypoints
        .iter()
        .map(|k| {
            Vec2F64::new(
                (k.pixel.x - camera.cx) / camera.fx,
                (k.pixel.y - camera.cy) / camera.fy,
            )
        })
        .collect();
    let described = Described {
        rays,
        descriptors: features.descriptors,
    };
    Ok((keypoints, described))
}

/// RootSIFT (Arandjelović and Zisserman, 2012): the square root of the L1-normalized
/// descriptor, so the Euclidean distance compares histograms by the Hellinger kernel.
fn root_sift(descriptors: &mut [f32]) {
    for descriptor in descriptors.as_chunks_mut::<DESCR_LEN>().0 {
        let sum = descriptor.iter().sum::<f32>().max(1e-12);
        for v in descriptor {
            *v = (*v / sum).sqrt();
        }
    }
}

/// The ORB pyramid level nearest a SIFT octave, where octave 0 is the doubled image.
fn orb_level(octave: i8) -> u8 {
    let level = f64::from(octave.max(0)) * 2f64.ln() / ORB_SCALE.ln();
    (level.round() as u8).min(ORB_LEVELS - 1)
}

/// The `(a, b)` keypoints that match and agree with one essential matrix.
fn match_pair(a: &Described, b: &Described) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = sift_match_descriptors(
        &a.descriptors,
        a.rays.len(),
        &b.descriptors,
        b.rays.len(),
        RATIO,
        true,
    )
    .into_iter()
    .map(|[i, j]| (i as usize, j as usize))
    .filter(|&(i, j)| l2_sq(a.descriptor(i), b.descriptor(j)) <= MAX_L2 * MAX_L2)
    .collect();
    let (rays_a, rays_b): (Vec<Vec2F64>, Vec<Vec2F64>) =
        pairs.iter().map(|&(i, j)| (a.rays[i], b.rays[j])).unzip();
    let params = RansacParams {
        max_iterations: 1000,
        threshold: RANSAC_THRESHOLD,
        min_inliers: 5,
        confidence: 0.999,
        ..RansacParams::DEFAULT_NORMALIZED
    };
    // Too few matches or no model: the pair of images adds nothing.
    let Ok(fit) = ransac_essential_5pt_normalized(&rays_a, &rays_b, &params) else {
        return Vec::new();
    };
    let mut inlier = fit.inliers.iter();
    pairs.retain(|_| inlier.next().is_some_and(|&keep| keep));
    pairs
}

#[cfg(test)]
pub(crate) mod tests;
