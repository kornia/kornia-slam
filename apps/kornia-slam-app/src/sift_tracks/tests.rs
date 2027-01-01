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
pub(crate) fn blobs(shift: [f64; 2]) -> Image<u8, 1> {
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

/// An isolated Gaussian blob gives a keypoint at its centre, with its ray and a descriptor of
/// unit length. Layers 1 to 3 of SIFT octave `o`, counted from the doubled image, search blob
/// scales of `0.8 * 2^(o + layer / 3)` input pixels, so blobs of 1.2 and 3 px fall in octaves 0
/// (doubled) and 1 (native). Their ORB levels, at scale 1.2 per level, are 0 and
/// `ln 2 / ln 1.2 = 3.8`, so 4; a blob of 8 px is past the last level, 7.
#[test]
fn a_blob_gives_its_centre_level_and_ray() {
    // Off the half pixel of the doubled image, where the smallest blob has no single peak.
    let (u, v) = (100.3, 80.3);
    for (sigma, level) in [(1.2, 0), (3.0, 4), (8.0, 7)] {
        let data = (0..WIDTH * HEIGHT)
            .map(|p| {
                let (x, y) = ((p % WIDTH) as f64, (p / WIDTH) as f64);
                let r2: f64 = (x - u).powi(2) + (y - v).powi(2);
                (128.0 + 100.0 * (-r2 / (2.0 * sigma * sigma)).exp()).round() as u8
            })
            .collect();
        let image = Image::new([WIDTH, HEIGHT].into(), data).unwrap();
        let (keypoints, described) =
            extract(&mut SiftWorkspace::default(), &image, &camera()).unwrap();
        assert!(!keypoints.is_empty(), "sigma {sigma}");
        for (i, (keypoint, ray)) in keypoints.iter().zip(&described.rays).enumerate() {
            let Vec2F64 { x, y } = keypoint.pixel;
            // The upsampling samples the image at `x / 2 - 0.25` and a keypoint is at `x / 2`,
            // as in OpenCV, so positions are 0.25 px past the centre.
            let off = (x - u - 0.25).hypot(y - v - 0.25);
            assert!(off < 0.1, "sigma {sigma}: {keypoint:?}");
            assert_eq!(keypoint.octave, level, "sigma {sigma}");
            assert_eq!(*ray, Vec2F64::new((x - 160.0) / 200.0, (y - 120.0) / 210.0));
            let norm: f32 = described.descriptor(i).iter().map(|d| d * d).sum();
            assert!((norm - 1.0).abs() < 1e-5, "{norm}");
        }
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

/// One ray is moved by three times the threshold of 0.004, and its match is dropped.
#[test]
fn a_match_off_the_epipolar_geometry_is_dropped() {
    let all: Vec<usize> = (0..24).collect();
    let mut moved = scene(&all, 0.1, 0.0);
    moved.rays[9].y += 0.012;
    let pairs = match_pair(&scene(&all, 0.0, 0.0), &moved);
    let expected: Vec<_> = same(0..24).into_iter().filter(|&(i, _)| i != 9).collect();
    assert_eq!(pairs, expected);
}

/// The levels `sift_tracks.py` gives SIFT octaves -1 to 5.
#[test]
fn sift_octaves_map_to_orb_levels() {
    let levels: Vec<u8> = (-1..6).map(orb_level).collect();
    assert_eq!(levels, [0, 0, 4, 7, 7, 7, 7]);
}
