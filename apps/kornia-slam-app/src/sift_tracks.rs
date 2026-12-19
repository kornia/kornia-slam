//! SIFT matches between keyframes for `session-build --sift-tracks`: the front end of
//! `scripts/lamaria/sd_ref/frontend.py` in the process, without its Python environment.
//!
//! Each keyframe's two images get RootSIFT. Mutual nearest neighbours between the cameras and
//! across the keyframe lags pass a ratio test, a descriptor distance gate and an
//! essential-matrix RANSAC on the rays. The keyframe poses are not read: a match stands on the
//! images alone, so an error of the seed does not remove it.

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
/// Blur of SIFT octave 0, the unit of a keypoint's size.
const SIFT_SIGMA: f64 = 1.6;

fn sift_config() -> SiftConfig {
    SiftConfig {
        n_features: 900,
        contrast_threshold: 0.006,
        edge_threshold: 12.0,
        sigma: SIFT_SIGMA,
        ..SiftConfig::default()
    }
}

/// A SIFT keypoint as the session stores it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Keypoint {
    pub(crate) pixel: Vec2F64,
    /// The ORB pyramid level nearest in scale, so the solve weights both features alike.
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
            octave: orb_level(f64::from(k.size)),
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

/// The ORB pyramid level nearest the SIFT octave of a keypoint of `size`, which is
/// `SIFT_SIGMA · 2^(octave + layer / 3)`.
fn orb_level(size: f64) -> u8 {
    let octave = (size / SIFT_SIGMA).log2().floor().max(0.0);
    let level = (octave * 2f64.ln() / ORB_SCALE.ln()).round();
    level.min(f64::from(ORB_LEVELS - 1)) as u8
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
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    const WIDTH: usize = 320;
    const HEIGHT: usize = 240;

    fn camera() -> PinholeCamera {
        PinholeCamera {
            fx: 200.0,
            fy: 210.0,
            cx: 160.0,
            cy: 120.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    /// Dark and bright blobs of several sizes on gray, all moved by `shift` pixels.
    fn blobs(shift: [f64; 2]) -> Image<u8, 1> {
        let mut seed = 7u64;
        let mut next = |range: f64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 * range
        };
        let blobs: Vec<[f64; 4]> = (0..120)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                [
                    next(WIDTH as f64),
                    next(HEIGHT as f64),
                    2.0 + next(4.0),
                    sign * (40.0 + next(60.0)),
                ]
            })
            .collect();
        let data = (0..WIDTH * HEIGHT)
            .map(|p| {
                let (x, y) = ((p % WIDTH) as f64 - shift[0], (p / WIDTH) as f64 - shift[1]);
                let sum: f64 = blobs
                    .iter()
                    .map(|&[u, v, s, a]| {
                        a * (-((x - u).powi(2) + (y - v).powi(2)) / (2.0 * s * s)).exp()
                    })
                    .sum();
                (128.0 + sum).round().clamp(0.0, 255.0) as u8
            })
            .collect();
        Image::new([WIDTH, HEIGHT].into(), data).unwrap()
    }

    /// An isolated Gaussian blob gives a keypoint at its centre, at the ORB level of its SIFT
    /// octave, with its ray and a descriptor of unit length. Like OpenCV's, the first octave of
    /// twice the image size moves every keypoint by 0.25 px in x and y.
    #[test]
    fn a_blob_gives_its_centre_level_and_ray() {
        let (u, v, sigma) = (100.0, 80.0, 8.0);
        let data = (0..WIDTH * HEIGHT)
            .map(|p| {
                let (x, y) = ((p % WIDTH) as f64, (p / WIDTH) as f64);
                let r2 = (x - u).powi(2) + (y - v).powi(2);
                (128.0 + 100.0 * (-r2 / (2.0 * sigma * sigma)).exp()).round() as u8
            })
            .collect();
        let image = Image::new([WIDTH, HEIGHT].into(), data).unwrap();
        let (keypoints, described) =
            extract(&mut SiftWorkspace::default(), &image, &camera()).unwrap();
        assert!(!keypoints.is_empty());
        for (i, (keypoint, ray)) in keypoints.iter().zip(&described.rays).enumerate() {
            let Vec2F64 { x, y } = keypoint.pixel;
            assert!((x - u - 0.25).hypot(y - v - 0.25) < 0.1, "{keypoint:?}");
            // A blob of 8 px is found in SIFT octave 2, 1.2^7.6 up: the top ORB level.
            assert_eq!(keypoint.octave, 7);
            assert_eq!(*ray, Vec2F64::new((x - 160.0) / 200.0, (y - 120.0) / 210.0));
            let norm: f32 = described.descriptor(i).iter().map(|d| d * d).sum();
            assert!((norm - 1.0).abs() < 1e-5, "{norm}");
        }
    }

    /// Each keyframe moves the scene by 3 px and the right camera by 8 px: the matches join
    /// keypoints that moved by that, for the stereo pair and each camera's lags.
    #[test]
    fn matches_follow_the_image_motion() {
        let mut matcher = SiftMatcher::default();
        let mut pixels: Vec<Vec<Keypoint>> = Vec::new();
        let shift = |image: usize| {
            let (k, c) = ((image / CAMERAS) as f64, (image % CAMERAS) as f64);
            [3.0 * k - 8.0 * c, k]
        };
        for k in 0..4 {
            let images = [blobs(shift(CAMERAS * k)), blobs(shift(CAMERAS * k + 1))];
            pixels.extend(matcher.push(&images, &[camera(), camera()]).unwrap());
        }
        // Per pair of images: the matches, and those that follow the motion.
        let mut per_pair: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
        for ((a, i), (b, j), _) in matcher.into_matches() {
            let (p, q) = (pixels[a][i].pixel, pixels[b][j].pixel);
            let (from, to) = (shift(a), shift(b));
            let error = (q.x - p.x - (to[0] - from[0])).hypot(q.y - p.y - (to[1] - from[1]));
            let count = per_pair.entry((a, b)).or_default();
            count.0 += 1;
            count.1 += usize::from(error < 0.5);
        }
        // Stereo at 4 keyframes, then lag 1 three times and lag 2 twice per camera.
        let pairs: Vec<(usize, usize)> = per_pair.keys().copied().collect();
        let expected = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 3),
            (1, 5),
            (2, 3),
            (2, 4),
            (2, 6),
            (3, 5),
            (3, 7),
            (4, 5),
            (4, 6),
            (5, 7),
            (6, 7),
        ];
        assert_eq!(pairs, expected);
        // The RANSAC cannot see a wrong match along the epipolar line, so a few may stay.
        for (pair, (count, following)) in per_pair {
            assert!(
                count >= 100 && following * 100 >= count * 95,
                "{pair:?}: {following} of {count}"
            );
        }
    }

    /// `points` at depths of 2 to 6 m with descriptors one axis apart, seen by a camera that
    /// moved `path` m, mostly sideways. `lean` turns every descriptor by the angle of that sine.
    fn scene(points: &[usize], path: f64, lean: f32) -> Described {
        let rays = points
            .iter()
            .map(|&i| {
                let (column, row) = ((i % 6) as f64, (i / 6) as f64);
                let depth = 2.0 + (7 * i % 5) as f64;
                let (x, y) = ((0.2 * column - 0.5) * depth, (0.2 * row - 0.3) * depth);
                let z = depth - 0.2 * path;
                Vec2F64::new((x - path) / z, (y - 0.3 * path) / z)
            })
            .collect();
        let mut descriptors = vec![0.0; points.len() * DESCR_LEN];
        let rows = descriptors.as_chunks_mut::<DESCR_LEN>().0;
        for (&i, descriptor) in points.iter().zip(rows) {
            descriptor[i] = (1.0 - lean * lean).sqrt();
            descriptor[i + DESCR_LEN / 2] = lean;
        }
        Described { rays, descriptors }
    }

    fn same(points: std::ops::Range<usize>) -> Vec<(usize, usize)> {
        points.map(|i| (i, i)).collect()
    }

    /// Keyframe 40 reaches back to 39, 38, 36, 32, 24 and 8, and only the 32 keyframes a
    /// later one can reach are kept. Keyframe `k` lists the points from `k` on, so the indices
    /// of a match tell how far apart its keyframes are.
    #[test]
    fn a_keyframe_matches_every_lag_back() {
        const POINTS: usize = 40;
        let mut matcher = SiftMatcher::default();
        for k in 0..41 {
            let points: Vec<usize> = (0..24).map(|i| (k + i) % POINTS).collect();
            let path = 0.05 * k as f64;
            matcher.add([scene(&points, path, 0.0), scene(&points, path + 0.1, 0.0)]);
        }
        assert_eq!(matcher.recent.len(), 32);
        let mut reached = BTreeMap::<(usize, usize), usize>::new();
        for &((a, i), (b, j), _) in &matcher.matches {
            let lag = (b - a) / CAMERAS;
            assert_eq!(
                (i + POINTS - j) % POINTS,
                lag % POINTS,
                "images {a} and {b}"
            );
            if b / CAMERAS == 40 {
                *reached.entry((a, b)).or_default() += 1;
            }
        }
        let mut expected: Vec<(usize, usize)> = [8, 24, 32, 36, 38, 39]
            .iter()
            .flat_map(|k| [(2 * k, 80), (2 * k + 1, 81)])
            .collect();
        expected.push((80, 81));
        assert_eq!(reached.into_keys().collect::<Vec<_>>(), expected);
    }

    /// The descriptor gate keeps pairs 0.63 apart and drops those 0.76 apart, whose ratio test
    /// would pass; four matches are too few for an essential matrix.
    #[test]
    fn far_descriptors_and_small_sets_do_not_match() {
        let all: Vec<usize> = (0..24).collect();
        let first = scene(&all, 0.0, 0.0);
        assert_eq!(match_pair(&first, &scene(&all, 0.1, 0.6)), same(0..24));
        assert!(match_pair(&first, &scene(&all, 0.1, 0.7)).is_empty());
        assert!(match_pair(&scene(&all[..4], 0.0, 0.0), &scene(&all[..4], 0.1, 0.0)).is_empty());
    }

    /// A keypoint with two equally near candidates, and one whose candidate is nearer to
    /// another keypoint, have no match, though both would fit the motion.
    #[test]
    fn ambiguous_and_one_sided_matches_are_dropped() {
        let all: Vec<usize> = (0..24).collect();
        let (mut first, mut moved) = (scene(&all, 0.0, 0.0), scene(&all, 0.1, 0.0));
        let copy = |described: &mut Described, from: usize, to: usize| {
            described.rays[to] = described.rays[from];
            let row = from * DESCR_LEN..(from + 1) * DESCR_LEN;
            described.descriptors.copy_within(row, to * DESCR_LEN);
        };
        // Keypoint 0 sees its point twice.
        copy(&mut moved, 0, 1);
        // Keypoint 3 is a worse view of point 2.
        copy(&mut first, 2, 3);
        first.descriptors[3 * DESCR_LEN + 100] = 0.3;
        let expected: Vec<_> = same(2..24).into_iter().filter(|&(i, _)| i != 3).collect();
        assert_eq!(match_pair(&first, &moved), expected);
    }

    /// A match 0.01 off the epipolar geometry of the others, 2.4 px here, is dropped.
    #[test]
    fn a_match_off_the_epipolar_geometry_is_dropped() {
        let all: Vec<usize> = (0..24).collect();
        let mut moved = scene(&all, 0.1, 0.0);
        moved.rays[5].y += 0.01;
        let pairs = match_pair(&scene(&all, 0.0, 0.0), &moved);
        let expected: Vec<_> = same(0..24).into_iter().filter(|&(i, _)| i != 5).collect();
        assert_eq!(pairs, expected);
    }

    /// The levels `sift_tracks.py` gives SIFT octaves -1 to 5.
    #[test]
    fn sift_octaves_map_to_orb_levels() {
        for part in [1.01, 1.99] {
            let levels: Vec<u8> = (-1..6)
                .map(|octave| orb_level(SIFT_SIGMA * 2f64.powi(octave) * part))
                .collect();
            assert_eq!(levels, [0, 0, 4, 7, 7, 7, 7]);
        }
    }
}
