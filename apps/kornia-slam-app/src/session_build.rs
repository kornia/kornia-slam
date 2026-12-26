//! `session-build`: a session for `offline-ba` built from given keyframe
//! poses instead of an online run, so the offline solve can be judged from a
//! known seed. Each pose stamp's two images get the frontend's ORB; matches
//! between the cameras and across keyframe lags are gated by the epipolar
//! geometry of the poses, chained into tracks and triangulated at the poses.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::{Pose3d, triangulate_n_view_linear};
use kornia_algebra::{Mat3F64, SO3F64, Vec2F64, Vec3F64};
use kornia_imgproc::features::OrbDetector;
use kornia_sensors::SensorRig;
use kornia_sensors::imu::GRAVITY_MAGNITUDE;
use kornia_slam::features::{Descriptor, Features, RBrief};
use kornia_slam::mapping::session::{
    ImuSample, SESSION_DUMP_VERSION, SessionDump, SessionKeyframe, SessionLandmark,
    SessionObservation, SessionPose, SessionRelativePose, session_rig,
};
use kornia_slam::system::FrontendConfig;

use crate::config::RunConfig;
use crate::datasets::lamaria::LamariaDataset;
use crate::npz::{self, NpyArray};
use crate::sift_tracks::{Keypoint, SiftMatcher};
use crate::source::SourceConfig;
use crate::source::lamaria::{LamariaImages, read_gray};

type Error = Box<dyn std::error::Error>;

/// Builds a session from keyframe poses and a LaMAria run file's images
/// and IMU, for `offline-ba`; no online run happens.
#[derive(argh::FromArgs)]
#[argh(subcommand, name = "session-build")]
pub struct SessionBuildArgs {
    /// keyframe poses, `timestamp_ns tx ty tz qx qy qz qw` per line (world
    /// from body); each stamp must name a cam0 image within 1 ms
    #[argh(option)]
    pub poses: String,

    /// tracks matched outside the epipolar gate (such as SIFT at long
    /// keyframe lags), `track timestamp_ns camera u v octave` per line; each
    /// stamp must name a keyframe of `--poses`. They join the ORB tracks and
    /// are triangulated at `--poses` the same way
    #[argh(option)]
    pub extra_tracks: Option<String>,

    /// match SIFT between the cameras and across the keyframe lags, without
    /// reading the poses; the tracks join the ORB ones like `--extra-tracks`
    #[argh(switch)]
    pub sift_tracks: bool,

    /// skip the ORB matching, so only `--extra-tracks` and `--sift-tracks`
    /// become landmarks
    #[argh(switch)]
    pub no_orb: bool,

    /// revisit edges, an `.npz` of `a_ns`, `b_ns` and `b_from_a` (body
    /// `T_b⁻¹ T_a`); each stamp must name a keyframe of `--poses`
    #[argh(option)]
    pub revisit: Option<String>,

    /// write the session here (CBOR)
    #[argh(option)]
    pub out: String,
}

/// Keyframe lags matched within each camera.
pub(crate) const LAGS: [usize; 6] = [1, 2, 4, 8, 16, 32];
/// Largest distance (px) of a match from its epipolar line.
const MAX_EPIPOLAR_PX: f64 = 2.0;
/// Lowe's ratio of the best to the second-best gated candidate distance.
const RATIO: f64 = 0.8;
/// A pose names the image within this (ns): the evaluator's association.
const STAMP_TOLERANCE_NS: i64 = 1_000_000;
pub(crate) const CAMERAS: usize = 2;
/// Seed reprojection error (px) reported as the share within it.
const REPORT_PX: f64 = 3.0;
/// Tracks over at least this many keyframes are reported as a share.
const LONG_TRACK_KEYFRAMES: usize = 5;
/// `--extra-tracks` and `--sift-tracks` landmarks spanning at least this long (s) are counted:
/// longer than the online tracker's local window.
const EXTRA_SPAN_S: f64 = 3.0;

/// One image: its features, pinhole and world-to-camera pose.
struct View {
    features: Features<RBrief>,
    pixels: Vec<Vec2F64>,
    camera: PinholeCamera,
    pose_cw: Pose3d,
}

impl View {
    /// Appends a keypoint that has no ORB descriptor; returns its index.
    fn push_keypoint(&mut self, pixel: Vec2F64, octave: u8) -> usize {
        self.features
            .keypoints_xy
            .push([pixel.x as f32, pixel.y as f32]);
        self.features.octaves.push(octave);
        self.pixels.push(pixel);
        self.pixels.len() - 1
    }
}

/// A keypoint: `(image, index)`, with image `CAMERAS · keyframe + camera`.
pub(crate) type Node = (usize, usize);
/// Two matched keypoints and their descriptor distance.
pub(crate) type Match = (Node, Node, u32);

/// `session-build`: extracts, matches, chains and triangulates, then writes
/// the session.
pub fn run(run: &RunConfig, args: &SessionBuildArgs) -> Result<(), Error> {
    let SourceConfig::Lamaria(lamaria) = &run.source else {
        return Err("session-build reads a Lamaria source".into());
    };
    pinhole_only(&lamaria.images)?;
    let orb = run
        .system
        .pipeline
        .orb()
        .ok_or("session-build extracts the OrbSlam frontend's ORB: the pipeline is Vio")?;
    let FrontendConfig::Orb(frontend) = orb.frontend;
    let detector = OrbDetector {
        n_keypoints: frontend.n_keypoints,
        ..OrbDetector::default()
    };
    let (dataset, rig) = lamaria.open_dataset(true)?;
    let poses = read_poses(Path::new(&args.poses))?;
    let stamps: Vec<i64> = dataset.cameras[0]
        .iter()
        .map(|s| s.timestamp_ns as i64)
        .collect();
    let keyframes = keyframe_frames(&stamps, &poses)?;
    if keyframes.len() < 2 {
        return Err("fewer than two poses name an image".into());
    }
    if keyframes.len() < poses.len() {
        eprintln!(
            "[session_build] {} of {} poses name no image and are dropped",
            poses.len() - keyframes.len(),
            poses.len()
        );
    }
    let mut timer = StageTimer::default();
    let mut views = Vec::with_capacity(CAMERAS * keyframes.len());
    for &(frame, pose_wb) in &keyframes {
        for camera in 0..CAMERAS {
            views.push(view(&dataset, &rig, &detector, frame, camera, &pose_wb)?);
        }
    }
    timer.lap("extract");
    let matches = if args.no_orb {
        Vec::new()
    } else {
        match_views(&views, keyframes.len())
    };
    timer.lap("match");
    let sizes: Vec<usize> = views.iter().map(|v| v.pixels.len()).collect();
    let (mut tracks, conflicted) = chain_tracks(&sizes, &matches);
    timer.lap("chain");
    let keyframe_stamps: Vec<i64> = keyframes
        .iter()
        .map(|&(f, _)| dataset.cameras[0][f].timestamp_ns as i64)
        .collect();
    if let Some(path) = &args.extra_tracks {
        tracks.extend(extra_tracks(&keyframe_stamps, &mut views, Path::new(path))?);
        timer.lap("extra");
    }
    if args.sift_tracks {
        tracks.extend(sift_tracks(&dataset, &keyframes, &mut views)?);
        timer.lap("sift");
    }
    let landmarks: Vec<(Vec<Node>, Vec3F64)> = tracks
        .into_iter()
        .filter_map(|track| triangulate(&views, &track).map(|x| (track, x)))
        .collect();
    timer.lap("triangulate");
    let mut dump = session(&dataset, &rig, &detector, &keyframes, &views, &landmarks)?;
    if let Some(path) = &args.revisit {
        let frames: Vec<u64> = keyframes.iter().map(|&(f, _)| f as u64).collect();
        dump.revisit_edges = revisit_edges(&keyframe_stamps, &frames, &npz::read(Path::new(path))?)
            .map_err(|e| format!("{path}: {e}"))?;
        eprintln!("[session_build] revisit_edges={}", dump.revisit_edges.len());
    }
    crate::session::write_dump(Path::new(&args.out), &dump)?;
    timer.lap("write");
    let built = Built {
        keyframes: &keyframes,
        views: &views,
        sizes: &sizes,
        landmarks: &landmarks,
    };
    built.report(&dataset, &dump, matches.len(), conflicted, args);
    eprintln!("[session_build] ms {}", timer.laps.join(" "));
    Ok(())
}

/// The epipolar gate and the triangulation read pinhole pixels, so raw
/// fisheye images are refused rather than read as pinhole.
fn pinhole_only(images: &LamariaImages) -> Result<(), Error> {
    match images {
        LamariaImages::Pinhole => Ok(()),
        LamariaImages::RawFisheye { .. } => Err("session-build reads pinhole pixels: \
             set the Lamaria source's images to Pinhole, not RawFisheye"
            .into()),
    }
}

/// What a build made, for its summary lines.
struct Built<'a> {
    keyframes: &'a [(usize, Pose3d)],
    views: &'a [View],
    /// ORB keypoints per view; the other tracks' keypoints sit past them.
    sizes: &'a [usize],
    landmarks: &'a [(Vec<Node>, Vec3F64)],
}

impl Built<'_> {
    /// The summary line, and with `--extra-tracks` or `--sift-tracks` one on
    /// their landmarks.
    fn report(
        &self,
        dataset: &LamariaDataset,
        dump: &SessionDump,
        matches: usize,
        conflicted: usize,
        args: &SessionBuildArgs,
    ) {
        let (keyframes, views, landmarks) = (self.keyframes, self.views, self.landmarks);
        let observations: usize = dump.keyframes.iter().map(|k| k.observations.len()).sum();
        let errors = seed_errors(views, landmarks);
        let long = landmarks
            .iter()
            .filter(|(track, _)| keyframe_count(track) >= LONG_TRACK_KEYFRAMES)
            .count();
        eprintln!(
            "[session_build] keyframes={} matches={matches} tracks_conflicted={conflicted} landmarks={} \
             observations={observations} landmarks_{LONG_TRACK_KEYFRAMES}kf={:.4} \
             seed_median_px={:.3} seed_within_{REPORT_PX}px={:.4} imu={} -> {}",
            keyframes.len(),
            landmarks.len(),
            long as f64 / landmarks.len().max(1) as f64,
            median(&errors),
            within(&errors),
            dump.imu.len(),
            args.out
        );
        if args.extra_tracks.is_none() && !args.sift_tracks {
            return;
        }
        let extra: Vec<(Vec<Node>, Vec3F64)> = landmarks
            .iter()
            .filter(|(track, _)| track[0].1 >= self.sizes[track[0].0])
            .cloned()
            .collect();
        let time = |image: usize| dataset.cameras[0][keyframes[image / CAMERAS].0].timestamp_sec;
        let (mut seen, mut long) = (vec![false; keyframes.len()], vec![0usize; keyframes.len()]);
        let mut spanning = 0;
        for (track, _) in &extra {
            let spans = time(track[track.len() - 1].0) - time(track[0].0) >= EXTRA_SPAN_S;
            spanning += usize::from(spans);
            for &(image, _) in track {
                seen[image / CAMERAS] = true;
                long[image / CAMERAS] += usize::from(spans);
            }
        }
        let with = seen.iter().filter(|&&s| s).count();
        let errors = seed_errors(views, &extra);
        eprintln!(
            "[session_build] extra landmarks={} span_{EXTRA_SPAN_S}s={spanning} \
             span_{EXTRA_SPAN_S}s_per_extra_keyframe={:.1} (keyframes {with}) \
             span_{EXTRA_SPAN_S}s_per_keyframe={:.1} seed_median_px={:.3} seed_within_{REPORT_PX}px={:.4}",
            extra.len(),
            long.iter().sum::<usize>() as f64 / with.max(1) as f64,
            long.iter().sum::<usize>() as f64 / keyframes.len() as f64,
            median(&errors),
            within(&errors),
        );
    }
}

/// Share of `errors` within [`REPORT_PX`].
fn within(errors: &[f64]) -> f64 {
    errors.iter().filter(|&&e| e <= REPORT_PX).count() as f64 / errors.len().max(1) as f64
}

/// The index of the stamp in sorted `stamps` nearest `ns`, if within `tolerance`.
fn nearest_within(stamps: &[i64], ns: i64, tolerance: i64) -> Option<usize> {
    let at = stamps.partition_point(|&s| s < ns);
    [at.checked_sub(1), Some(at)]
        .into_iter()
        .flatten()
        .filter(|&i| stamps.get(i).is_some_and(|s| (s - ns).abs() <= tolerance))
        .min_by_key(|&i| (stamps[i] - ns).abs())
}

/// Revisit edges from `a_ns`, `b_ns` and `b_from_a`: edge `T_ij = T_b⁻¹ T_a` with `i`
/// the keyframe at `b_ns` and `j` the one at `a_ns` (stamps of `stamps`
/// within [`STAMP_TOLERANCE_NS`]), named by `frames`' `kf_idx`.
fn revisit_edges(
    stamps: &[i64],
    frames: &[u64],
    arrays: &HashMap<String, NpyArray>,
) -> Result<Vec<SessionRelativePose>, Error> {
    let stamps_of = |name: &str| match arrays.get(name) {
        Some(NpyArray::I64 { shape, values }) if shape.len() == 1 => Ok(values),
        _ => Err(format!("no 1-D int64 array {name}")),
    };
    let (a_ns, b_ns) = (stamps_of("a_ns")?, stamps_of("b_ns")?);
    let Some(NpyArray::F64 { shape, values }) = arrays.get("b_from_a") else {
        return Err("no float64 array b_from_a".into());
    };
    if a_ns.len() != b_ns.len() || shape.as_slice() != [a_ns.len(), 4, 4] {
        return Err("a_ns, b_ns and b_from_a (n × 4 × 4) disagree in length".into());
    }
    let kf_idx = |ns: i64| {
        nearest_within(stamps, ns, STAMP_TOLERANCE_NS)
            .map(|k| frames[k])
            .ok_or_else(|| format!("no keyframe at stamp {ns}"))
    };
    a_ns.iter()
        .zip(b_ns)
        .zip(values.as_chunks::<16>().0)
        .map(|((&a, &b), m)| {
            let rotation = Mat3F64::from_cols(
                Vec3F64::new(m[0], m[4], m[8]),
                Vec3F64::new(m[1], m[5], m[9]),
                Vec3F64::new(m[2], m[6], m[10]),
            );
            let i_from_j = Pose3d::new(rotation, Vec3F64::new(m[3], m[7], m[11]));
            Ok(SessionRelativePose {
                kf_i: kf_idx(b)?,
                kf_j: kf_idx(a)?,
                i_from_j: SessionPose::from_pose(&i_from_j),
            })
        })
        .collect()
}

/// The tracks of `path`, `track timestamp_ns camera u v octave` per line,
/// each observation appended to its view (keyframe of `stamps`, within
/// [`STAMP_TOLERANCE_NS`]) as a keypoint after the ORB matching, so the
/// views' ORB descriptors are not extended. A track with fewer than two
/// observations or two in one image is dropped.
fn extra_tracks(stamps: &[i64], views: &mut [View], path: &Path) -> Result<Vec<Vec<Node>>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut tracks: std::collections::BTreeMap<u64, Vec<Node>> = Default::default();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let [track, ns, camera, u, v, octave] = fields.as_slice() else {
            return Err(format!("{}: expected 6 fields in {line:?}", path.display()).into());
        };
        let ns: i64 = ns.parse()?;
        let k = nearest_within(stamps, ns, STAMP_TOLERANCE_NS)
            .ok_or_else(|| format!("{}: no keyframe at stamp {ns}", path.display()))?;
        let camera: usize = camera.parse()?;
        if camera >= CAMERAS {
            return Err(format!("{}: no camera {camera}", path.display()).into());
        }
        let image = CAMERAS * k + camera;
        let view = &mut views[image];
        let pixel = Vec2F64::new(u.parse()?, v.parse()?);
        let keypoint = view.push_keypoint(pixel, octave.parse()?);
        tracks
            .entry(track.parse()?)
            .or_default()
            .push((image, keypoint));
    }
    Ok(tracks
        .into_values()
        .map(|mut track| {
            track.sort_unstable();
            track
        })
        .filter(|track| track.len() >= 2 && track.windows(2).all(|w| w[0].0 != w[1].0))
        .collect())
}

/// SIFT tracks of the keyframes' images, their keypoints appended to the views
/// like those of [`extra_tracks`].
fn sift_tracks(
    dataset: &LamariaDataset,
    keyframes: &[(usize, Pose3d)],
    views: &mut [View],
) -> Result<Vec<Vec<Node>>, Error> {
    let mut matcher = SiftMatcher::default();
    let mut keypoints = Vec::with_capacity(views.len());
    for (&(frame, _), pair) in keyframes.iter().zip(views.as_chunks::<CAMERAS>().0) {
        let image = |camera: usize| read_gray(&dataset.cameras[camera][frame].image_path);
        let cameras = [pair[0].camera.clone(), pair[1].camera.clone()];
        keypoints.extend(matcher.push(&[image(0)?, image(1)?], &cameras)?);
    }
    let sizes: Vec<usize> = keypoints.iter().map(Vec::len).collect();
    let matches = matcher.into_matches();
    let (mut tracks, conflicted) = chain_tracks(&sizes, &matches);
    for (image, i) in tracks.iter_mut().flatten() {
        let Keypoint { pixel, octave } = keypoints[*image][*i];
        *i = views[*image].push_keypoint(pixel, octave);
    }
    eprintln!(
        "[session_build] sift keypoints={} matches={} tracks={} tracks_conflicted={conflicted}",
        sizes.iter().sum::<usize>(),
        matches.len(),
        tracks.len()
    );
    Ok(tracks)
}

/// Wall time of each build stage, for the refiner budget.
struct StageTimer {
    since: Instant,
    laps: Vec<String>,
}

impl Default for StageTimer {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            laps: Vec::new(),
        }
    }
}

impl StageTimer {
    fn lap(&mut self, stage: &str) {
        let ms = self.since.elapsed().as_secs_f64() * 1e3;
        self.laps.push(format!("{stage}={ms:.0}"));
        self.since = Instant::now();
    }
}

/// `(timestamp_ns, world_from_body)` per line of `path`.
///
/// # Errors
///
/// The file cannot be read or a line is not a pose.
pub fn read_poses(path: &Path) -> Result<Vec<(i64, Pose3d)>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut poses = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let [ns, values @ ..] = fields.as_slice() else {
            continue;
        };
        let values: Vec<f64> = values.iter().map(|v| v.parse()).collect::<Result<_, _>>()?;
        let [tx, ty, tz, qx, qy, qz, qw] = values.as_slice() else {
            return Err(format!("{}: expected 8 fields in {line:?}", path.display()).into());
        };
        let pose = SessionPose {
            rotation_xyzw: [*qx, *qy, *qz, *qw],
            translation: [*tx, *ty, *tz],
        };
        poses.push((ns.parse()?, pose.to_pose()));
    }
    Ok(poses)
}

/// `(frame, world_from_body)` of each pose that names a frame of the sorted
/// frame `stamps`; the frames must increase strictly, so no two poses name
/// one image.
fn keyframe_frames(stamps: &[i64], poses: &[(i64, Pose3d)]) -> Result<Vec<(usize, Pose3d)>, Error> {
    let keyframes: Vec<(usize, Pose3d)> = poses
        .iter()
        .filter_map(|&(ns, pose)| nearest_within(stamps, ns, STAMP_TOLERANCE_NS).map(|i| (i, pose)))
        .collect();
    if let Some(w) = keyframes.windows(2).find(|w| w[1].0 <= w[0].0) {
        return Err(format!(
            "poses name frames {} then {}: they must name distinct images in time order",
            w[0].0, w[1].0
        )
        .into());
    }
    Ok(keyframes)
}

fn view(
    dataset: &LamariaDataset,
    rig: &SensorRig,
    detector: &OrbDetector,
    frame: usize,
    camera: usize,
    pose_wb: &Pose3d,
) -> Result<View, Error> {
    let image = read_gray(&dataset.cameras[camera][frame].image_path)?;
    let features: Features<RBrief> = detector.detect_and_extract_u8(&image)?.into();
    let pose_cw = camera_cw(rig, camera, pose_wb)?;
    Ok(View {
        pixels: features
            .keypoints_xy
            .iter()
            .map(|&[u, v]| Vec2F64::new(f64::from(u), f64::from(v)))
            .collect(),
        features,
        camera: rig.cameras()[camera].pinhole(),
        pose_cw,
    })
}

/// World-to-camera pose of `camera` at the body pose `pose_wb`.
fn camera_cw(rig: &SensorRig, camera: usize, pose_wb: &Pose3d) -> Result<Pose3d, Error> {
    let body_from_camera = rig
        .camera_to_body_of(camera)
        .ok_or("the rig has no camera-to-IMU extrinsic")?;
    Ok(pose_wb.compose(&body_from_camera).inverse())
}

/// Matches of the two cameras at each keyframe and of each camera across
/// [`LAGS`].
fn match_views(views: &[View], keyframes: usize) -> Vec<Match> {
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for k in 0..keyframes {
        pairs.push((CAMERAS * k, CAMERAS * k + 1));
        for lag in LAGS.iter().filter(|&&lag| k + lag < keyframes) {
            pairs.extend((0..CAMERAS).map(|c| (CAMERAS * k + c, CAMERAS * (k + lag) + c)));
        }
    }
    pairs
        .into_iter()
        .flat_map(|(a, b)| {
            let pairs = fundamental(&views[a], &views[b])
                .map(|f| gated_matches(&views[a], &views[b], &f))
                .unwrap_or_default();
            pairs.into_iter().map(move |(i, j, d)| ((a, i), (b, j), d))
        })
        .collect()
}

/// `F` mapping a pixel of `a` to its epipolar line in `b`; `None` without
/// a baseline.
fn fundamental(a: &View, b: &View) -> Option<Mat3F64> {
    let rel = Pose3d::between(&a.pose_cw, &b.pose_cw);
    (rel.translation.length() > 1e-6).then(|| {
        k_inv(&b.camera).transpose()
            * SO3F64::hat(rel.translation)
            * rel.rotation
            * k_inv(&a.camera)
    })
}

fn k_inv(camera: &PinholeCamera) -> Mat3F64 {
    Mat3F64::from_cols(
        Vec3F64::new(1.0 / camera.fx, 0.0, 0.0),
        Vec3F64::new(0.0, 1.0 / camera.fy, 0.0),
        Vec3F64::new(-camera.cx / camera.fx, -camera.cy / camera.fy, 1.0),
    )
}

/// `(a, b)` keypoint pairs: each `a` keypoint takes its closest descriptor
/// among the `b` keypoints within [`MAX_EPIPOLAR_PX`] of its epipolar line,
/// when within `TH_LOW` and [`RATIO`] of the second closest; each `b`
/// keypoint keeps the closest `a` that took it. Each pair carries its
/// descriptor distance.
fn gated_matches(a: &View, b: &View, fundamental: &Mat3F64) -> Vec<(usize, usize, u32)> {
    let mut taken: Vec<Option<(u32, usize)>> = vec![None; b.pixels.len()];
    for (i, p) in a.pixels.iter().enumerate() {
        let line = *fundamental * Vec3F64::new(p.x, p.y, 1.0);
        let band = MAX_EPIPOLAR_PX * line.x.hypot(line.y);
        let descriptor = &a.features.descriptors[i];
        let (mut best, mut second) = ((u32::MAX, 0), u32::MAX);
        for (j, q) in b.pixels.iter().enumerate() {
            if (line.x * q.x + line.y * q.y + line.z).abs() > band {
                continue;
            }
            let d = descriptor.distance(&b.features.descriptors[j]);
            if d < best.0 {
                second = best.0;
                best = (d, j);
            } else if d < second {
                second = d;
            }
        }
        let (d, j) = best;
        let ambiguous = second != u32::MAX && f64::from(d) >= RATIO * f64::from(second);
        if d > RBrief::TH_LOW || ambiguous {
            continue;
        }
        if taken[j].is_none_or(|(e, _)| d < e) {
            taken[j] = Some((d, i));
        }
    }
    taken
        .iter()
        .enumerate()
        .filter_map(|(j, m)| m.map(|(d, i)| (i, j, d)))
        .collect()
}

fn root(parent: &mut [usize], mut k: usize) -> usize {
    while parent[k] != k {
        parent[k] = parent[parent[k]];
        k = parent[k];
    }
    k
}

/// Tracks of `matches` between images of `sizes` keypoints: the connected
/// keypoints, by image. A single keypoint is no track; a track with two
/// keypoints in one image is dropped and counted.
fn chain_tracks(sizes: &[usize], matches: &[Match]) -> (Vec<Vec<Node>>, usize) {
    let offsets: Vec<usize> = sizes
        .iter()
        .scan(0, |sum, &n| {
            let start = *sum;
            *sum += n;
            Some(start)
        })
        .collect();
    let total: usize = sizes.iter().sum();
    let id = |(image, i): Node| offsets[image] + i;
    let mut parent: Vec<usize> = (0..total).collect();
    for &(a, b, _) in matches {
        let (ra, rb) = (root(&mut parent, id(a)), root(&mut parent, id(b)));
        parent[ra.max(rb)] = ra.min(rb);
    }
    let mut slot: Vec<Option<usize>> = vec![None; total];
    let mut tracks: Vec<Vec<Node>> = Vec::new();
    for (image, &n) in sizes.iter().enumerate() {
        for i in 0..n {
            let r = root(&mut parent, id((image, i)));
            let at = *slot[r].get_or_insert_with(|| {
                tracks.push(Vec::new());
                tracks.len() - 1
            });
            tracks[at].push((image, i));
        }
    }
    let mut conflicted = 0;
    let tracks = tracks
        .into_iter()
        .filter(|track| track.len() >= 2)
        .filter(|track| {
            let repeats = track.windows(2).any(|w| w[0].0 == w[1].0);
            conflicted += usize::from(repeats);
            !repeats
        })
        .collect();
    (tracks, conflicted)
}

/// Distinct keyframes of `track`, whose images are in order.
fn keyframe_count(track: &[Node]) -> usize {
    let mut keyframes: Vec<usize> = track.iter().map(|&(image, _)| image / CAMERAS).collect();
    keyframes.dedup();
    keyframes.len()
}

/// The world point of `track` by N-view DLT, solved in its first camera's
/// frame for conditioning; `None` when degenerate or behind any view.
fn triangulate(views: &[View], track: &[Node]) -> Option<Vec3F64> {
    let world_from_first = views[track.first()?.0].pose_cw.inverse();
    let (pixels, projections): (Vec<Vec2F64>, Vec<[f64; 12]>) = track
        .iter()
        .map(|&(image, i)| {
            let view = &views[image];
            let pose = view.pose_cw.compose(&world_from_first);
            (view.pixels[i], projection(&view.camera, &pose))
        })
        .unzip();
    let point =
        world_from_first.transform_point(&triangulate_n_view_linear(&pixels, &projections)?);
    let in_front = track
        .iter()
        .all(|&(image, _)| views[image].pose_cw.transform_point(&point).z > 0.0);
    let finite = point.to_array().iter().all(|v| v.is_finite());
    (finite && in_front).then_some(point)
}

/// `K [R | t]`, row-major.
fn projection(camera: &PinholeCamera, pose: &Pose3d) -> [f64; 12] {
    let r = pose.rotation.to_cols_array();
    let t = pose.translation;
    let row = |i: usize| [r[i], r[3 + i], r[6 + i]];
    let (r0, r1, r2) = (row(0), row(1), row(2));
    let mut p = [0.0; 12];
    for c in 0..3 {
        p[c] = camera.fx * r0[c] + camera.cx * r2[c];
        p[4 + c] = camera.fy * r1[c] + camera.cy * r2[c];
        p[8 + c] = r2[c];
    }
    p[3] = camera.fx * t.x + camera.cx * t.z;
    p[7] = camera.fy * t.y + camera.cy * t.z;
    p[11] = t.z;
    p
}

/// Reprojection error (px) of every observation at the seed.
fn seed_errors(views: &[View], landmarks: &[(Vec<Node>, Vec3F64)]) -> Vec<f64> {
    landmarks
        .iter()
        .flat_map(|(track, x)| {
            track.iter().map(move |&(image, i)| {
                let view = &views[image];
                let c = view.pose_cw.transform_point(x);
                let u = view.camera.fx * c.x / c.z + view.camera.cx;
                let v = view.camera.fy * c.y / c.z + view.camera.cy;
                (u - view.pixels[i].x).hypot(v - view.pixels[i].y)
            })
        })
        .collect()
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The dump: keyframes at the seed with finite-difference velocities and
/// zero biases, one IMU-initialised
/// segment in a z-up world, and the IMU samples over the keyframes' span.
fn session(
    dataset: &LamariaDataset,
    rig: &SensorRig,
    detector: &OrbDetector,
    keyframes: &[(usize, Pose3d)],
    views: &[View],
    landmarks: &[(Vec<Node>, Vec3F64)],
) -> Result<SessionDump, Error> {
    let mut observations: Vec<Vec<SessionObservation>> = vec![Vec::new(); keyframes.len()];
    for (l, (track, _)) in landmarks.iter().enumerate() {
        for &(image, i) in track {
            let pixel = views[image].pixels[i];
            observations[image / CAMERAS].push(SessionObservation {
                landmark: u32::try_from(l)?,
                camera: (image % CAMERAS) as u8,
                octave: views[image].features.octaves[i],
                u: pixel.x as f32,
                v: pixel.y as f32,
                depth: None,
            });
        }
    }
    let frames = &dataset.cameras[0];
    let times: Vec<f64> = keyframes
        .iter()
        .map(|&(f, _)| frames[f].timestamp_sec)
        .collect();
    let positions: Vec<Vec3F64> = keyframes.iter().map(|(_, p)| p.translation).collect();
    let velocity = |k: usize| {
        let (lo, hi) = (k.saturating_sub(1), (k + 1).min(keyframes.len() - 1));
        (positions[hi] - positions[lo]) / (times[hi] - times[lo])
    };
    let keyframes = keyframes
        .iter()
        .zip(observations)
        .enumerate()
        .map(|(k, (&(frame, _), observations))| SessionKeyframe {
            kf_idx: frame as u64,
            timestamp_sec: times[k],
            timestamp_ns: i64::try_from(frames[frame].timestamp_ns).ok(),
            pose_cw: SessionPose::from_pose(&views[CAMERAS * k].pose_cw),
            velocity_world: velocity(k).to_array(),
            bias_gyro: [0.0; 3],
            bias_accel: [0.0; 3],
            segment: 0,
            imu_initialized: true,
            imu_chain_start: k == 0,
            observations,
        })
        .collect();
    let (first, last) = (times[0], times[times.len() - 1]);
    let mut imu: Vec<ImuSample> = Vec::new();
    for s in &dataset.imu_samples {
        // Samples up to 10 ms past each end, so the first and last edges are
        // covered.
        if s.timestamp_sec >= first - 0.01 && s.timestamp_sec <= last + 0.01 {
            if imu.last().is_some_and(|p| p.t >= s.timestamp_sec) {
                continue;
            }
            imu.push(ImuSample {
                t: s.timestamp_sec,
                gyro: s.gyro,
                accel: s.accel,
            });
        }
    }
    Ok(SessionDump {
        version: SESSION_DUMP_VERSION,
        rig: session_rig(rig),
        scale_factor: f64::from(detector.downscale),
        keyframes,
        landmarks: landmarks
            .iter()
            .enumerate()
            .map(|(l, (_, x))| {
                Ok(SessionLandmark {
                    idx: u32::try_from(l)?,
                    position_world: x.to_array(),
                })
            })
            .collect::<Result<_, std::num::TryFromIntError>>()?,
        imu,
        gravity_world: [0.0, 0.0, -GRAVITY_MAGNITUDE],
        revisit_edges: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use kornia_3d::camera::Camera;
    use kornia_image::Image;
    use kornia_io::png::write_image_png_rgb8;
    use kornia_sensors::imu::ImuNoise;

    use super::*;
    use crate::datasets::euroc::DatasetSample;
    use crate::datasets::lamaria::{LamariaCalibration, LamariaCamera};
    use crate::sift_tracks::tests::blobs;

    /// Matches chain across images into one track; a track that reaches two
    /// keypoints of one image is dropped, and a lone keypoint is no track.
    #[test]
    fn tracks_chain_matches_and_drop_repeated_images() {
        let sizes = [3, 3, 3];
        let matches = [
            ((0, 0), (1, 0), 0),
            ((1, 0), (2, 1), 0),
            ((0, 1), (1, 1), 0),
            ((1, 1), (2, 2), 0),
            ((0, 2), (2, 2), 0),
        ];
        let (tracks, conflicted) = chain_tracks(&sizes, &matches);
        assert_eq!(tracks, vec![vec![(0, 0), (1, 0), (2, 1)]]);
        assert_eq!(conflicted, 1);
        assert_eq!(keyframe_count(&[(0, 1), (1, 1), (2, 2), (3, 0)]), 2);
    }

    fn view(pose_cw: Pose3d, points: &[Vec3F64], descriptors: &[u8]) -> View {
        let camera = PinholeCamera {
            fx: 240.0,
            fy: 240.0,
            cx: 390.0,
            cy: 290.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let pixels: Vec<Vec2F64> = points
            .iter()
            .map(|x| {
                let c = pose_cw.transform_point(x);
                Vec2F64::new(
                    camera.fx * c.x / c.z + camera.cx,
                    camera.fy * c.y / c.z + camera.cy,
                )
            })
            .collect();
        View {
            features: Features {
                keypoints_xy: pixels.iter().map(|p| [p.x as f32, p.y as f32]).collect(),
                orientations: None,
                descriptors: descriptors.iter().map(|&b| RBrief([b; 32])).collect(),
                octaves: vec![0; points.len()],
            },
            pixels,
            camera,
            pose_cw,
        }
    }

    /// Two equal descriptors far off the epipolar line do not match; the
    /// projections of one point do, and it triangulates back to the point.
    #[test]
    fn epipolar_gate_matches_and_triangulates() {
        let points = [Vec3F64::new(0.3, -0.2, 4.0), Vec3F64::new(-1.0, 0.5, 6.0)];
        let a = view(Pose3d::IDENTITY, &points, &[0x0f, 0xf0]);
        let moved = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.05, 0.0)).matrix(),
            Vec3F64::new(-0.4, 0.0, 0.0),
        );
        // b sees the second point where a's descriptor 0x0f is, far off its line.
        let b = view(moved, &points, &[0xf0, 0x0f]);
        let f = fundamental(&a, &b).unwrap();
        assert!(gated_matches(&a, &b, &f).is_empty());
        let b = view(moved, &points, &[0x0f, 0xf0]);
        let matches = gated_matches(&a, &b, &f);
        assert_eq!(matches, vec![(0, 0, 0), (1, 1, 0)]);
        let views = [a, b];
        let x = triangulate(&views, &[(0, 1), (1, 1)]).unwrap();
        assert!((x - points[1]).length() < 1e-9, "{x:?}");
    }

    /// `--extra-tracks` observations become keypoints past the ORB ones, by
    /// stamp and camera; a lone observation is no track, and an unknown
    /// stamp is an error.
    #[test]
    fn extra_tracks_append_keypoints_and_triangulate() {
        let points = [Vec3F64::new(0.3, -0.2, 4.0), Vec3F64::new(-1.0, 0.5, 6.0)];
        let moved = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-0.4, 0.0, 0.0));
        let mut views = vec![
            view(Pose3d::IDENTITY, &points[..1], &[0x0f]),
            view(Pose3d::IDENTITY, &points[..1], &[0x0f]),
            view(moved, &points[..1], &[0x0f]),
            view(moved, &points[..1], &[0x0f]),
        ];
        let probe = [
            view(Pose3d::IDENTITY, &points, &[0, 0]),
            view(moved, &points, &[0, 0]),
        ];
        let (a, b) = (probe[0].pixels[1], probe[1].pixels[1]);
        let path = std::env::temp_dir().join(format!("extra-{}.txt", std::process::id()));
        std::fs::write(
            &path,
            format!(
                "9 2000500 0 {} {} 4\n5 1000000 1 10 20 0\n9 1000000 0 {} {} 0\n",
                b.x, b.y, a.x, a.y
            ),
        )
        .unwrap();
        let stamps = [1_000_000, 2_000_000];
        let tracks = extra_tracks(&stamps, &mut views, &path).unwrap();
        assert_eq!(tracks, vec![vec![(0, 1), (2, 1)]]);
        assert_eq!(views[1].pixels.len(), 2);
        assert_eq!(views[2].features.octaves, vec![0, 4]);
        let x = triangulate(&views, &tracks[0]).unwrap();
        assert!((x - points[1]).length() < 1e-4, "{x:?}");
        std::fs::write(&path, "1 3500000 0 1 1 0\n").unwrap();
        assert!(extra_tracks(&stamps, &mut views, &path).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    /// `--sift-tracks` keypoints sit past the ORB ones of each view, and the tracks name them
    /// there: the right image shows the left one moved by 8 px, so a track's two pixels do too.
    #[test]
    fn sift_tracks_point_past_the_orb_keypoints() {
        let shift = -8.0;
        let folder = std::env::temp_dir().join(format!("sift-tracks-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let samples = [0.0, shift].map(|x| {
            let image_path = folder.join(format!("{x}.png"));
            let gray = blobs([x, 0.0]);
            let rgb = gray.as_slice().iter().flat_map(|&v| [v; 3]).collect();
            let rgb = Image::<u8, 3>::new(gray.size(), rgb).unwrap();
            write_image_png_rgb8(&image_path, &rgb).unwrap();
            vec![DatasetSample {
                timestamp_sec: 0.0,
                timestamp_ns: 0,
                image_path,
            }]
        });
        let camera = || LamariaCamera {
            model: Camera::Pinhole(view(Pose3d::IDENTITY, &[], &[]).camera),
            width: 320,
            height: 240,
            camera_to_body: Pose3d::IDENTITY,
        };
        let dataset = LamariaDataset {
            calibration: LamariaCalibration {
                cameras: [camera(), camera()],
                imu_noise: ImuNoise {
                    gyro_noise: 0.0,
                    accel_noise: 0.0,
                    gyro_bias_noise: 0.0,
                    accel_bias_noise: 0.0,
                },
            },
            cameras: samples,
            imu_samples: Vec::new(),
            imu_rectified: true,
        };
        // Two ORB keypoints on the left and three on the right, so the two shifts differ.
        let points = [0.0, 0.5, 1.0].map(|x| Vec3F64::new(x, -0.2, 4.0));
        let orb = [2, 3];
        let mut views: Vec<View> = orb
            .iter()
            .map(|&n| view(Pose3d::IDENTITY, &points[..n], &[0x0f, 0xf0, 0xff][..n]))
            .collect();
        let before: Vec<Vec<Vec2F64>> = views.iter().map(|v| v.pixels.clone()).collect();

        let tracks = sift_tracks(&dataset, &[(0, Pose3d::IDENTITY)], &mut views).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();

        assert!(tracks.len() >= 100, "{}", tracks.len());
        for (t, track) in tracks.iter().enumerate() {
            assert_eq!(*track, [(0, orb[0] + t), (1, orb[1] + t)]);
        }
        for ((view, before), n) in views.iter().zip(&before).zip(orb) {
            assert_eq!(view.pixels[..n], before[..]);
            assert_eq!(view.pixels.len(), n + tracks.len());
            assert_eq!(view.features.keypoints_xy.len(), view.pixels.len());
            assert_eq!(view.features.octaves.len(), view.pixels.len());
        }
        // The RANSAC cannot see a wrong match along the epipolar line, so a few may stay.
        let moved = tracks
            .iter()
            .filter(|track| {
                let [p, q] = [track[0], track[1]].map(|(image, i)| views[image].pixels[i]);
                (q.x - p.x - shift).hypot(q.y - p.y) < 0.5
            })
            .count();
        assert!(
            moved * 100 >= tracks.len() * 95,
            "{moved} of {}",
            tracks.len()
        );
    }

    #[test]
    fn raw_fisheye_images_are_refused() {
        assert!(pinhole_only(&LamariaImages::Pinhole).is_ok());
        let raw = LamariaImages::RawFisheye {
            calib: "calib.json".into(),
            root: "asl".into(),
        };
        let error = pinhole_only(&raw).unwrap_err().to_string();
        assert!(error.contains("Pinhole"), "{error}");
    }

    /// A pose that names no image is dropped; two poses on one image, or
    /// out of time order, are refused.
    #[test]
    fn keyframe_poses_name_distinct_images_in_order() {
        let stamps = [0, 100_000_000, 200_000_000];
        let at = |ns: &[i64]| -> Vec<(i64, Pose3d)> {
            ns.iter().map(|&ns| (ns, Pose3d::IDENTITY)).collect()
        };
        let frames = |ns: &[i64]| {
            keyframe_frames(&stamps, &at(ns)).map(|k| k.iter().map(|f| f.0).collect::<Vec<_>>())
        };
        assert_eq!(
            frames(&[-500_000, 150_000_000, 200_000_900]).unwrap(),
            [0, 2]
        );
        assert!(frames(&[100_000_000, 100_400_000]).is_err());
        assert!(frames(&[200_000_000, 100_000_000]).is_err());
    }

    /// Each edge's `b_ns` names `i`, its `a_ns` names `j` (within 1 ms), the
    /// row-major `b_from_a` is the edge's pose; a stamp naming no keyframe
    /// is refused.
    #[test]
    fn revisit_edges_map_stamps_to_keyframes() {
        let stamps = [0, 100_000_000, 200_000_000];
        let frames = [3, 7, 11];
        let b_from_a = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.3)).matrix(),
            Vec3F64::new(1.0, -2.0, 0.5),
        );
        let row_major: Vec<f64> = (0..3)
            .flat_map(|r| {
                let row = b_from_a.rotation.row(r).to_array();
                [row[0], row[1], row[2], b_from_a.translation.to_array()[r]]
            })
            .chain([0.0, 0.0, 0.0, 1.0])
            .collect();
        let arrays = |a: i64| {
            HashMap::from([
                (
                    "a_ns".to_string(),
                    NpyArray::I64 {
                        shape: vec![1],
                        values: vec![a],
                    },
                ),
                (
                    "b_ns".to_string(),
                    NpyArray::I64 {
                        shape: vec![1],
                        values: vec![400_000],
                    },
                ),
                (
                    "b_from_a".to_string(),
                    NpyArray::F64 {
                        shape: vec![1, 4, 4],
                        values: row_major.clone(),
                    },
                ),
            ])
        };
        let edges = revisit_edges(&stamps, &frames, &arrays(200_000_900)).unwrap();
        assert_eq!((edges[0].kf_i, edges[0].kf_j), (3, 11));
        let pose = edges[0].i_from_j.to_pose();
        assert!((pose.translation - b_from_a.translation).length() < 1e-12);
        assert!(
            (pose.rotation - b_from_a.rotation)
                .to_cols_array()
                .iter()
                .all(|d| d.abs() < 1e-12)
        );
        assert!(revisit_edges(&stamps, &frames, &arrays(150_000_000)).is_err());
    }
}
