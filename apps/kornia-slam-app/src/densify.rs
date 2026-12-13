//! `densify`: a pose at every tracker frame from a keyframe-only offline
//! solve, so the refined trajectory can be scored and submitted at every
//! image. Each keyframe's correction `C_k = T_refined_k · T_tracker_k⁻¹`
//! is interpolated between keyframes and applied to the tracker's pose; no
//! IMU (ORB-SLAM3 `SaveTrajectoryEuRoC` chains frames to their reference
//! keyframe; here both neighbours count).

use std::path::Path;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{SO3F64, Vec3F64};

use crate::session_build::read_poses;
use crate::trajectory::format_line;

type Error = Box<dyn std::error::Error>;

/// Poses every tracker frame in the frame of refined keyframes; the run
/// file is not read.
#[derive(argh::FromArgs)]
#[argh(subcommand, name = "densify")]
pub struct DensifyArgs {
    /// refined keyframe poses, `timestamp_ns tx ty tz qx qy qz qw` per line
    /// (world from body); each stamp must be a stamp of --frames
    #[argh(option)]
    pub keyframes: String,

    /// tracker poses at every frame, same format
    #[argh(option)]
    pub frames: String,

    /// write one pose per tracker frame here, same format
    #[argh(option)]
    pub out: String,
}

/// `densify`: reads both trajectories, writes the densified one.
pub fn run(args: &DensifyArgs) -> Result<(), Error> {
    let keyframes = read_poses(Path::new(&args.keyframes))?;
    let frames = read_poses(Path::new(&args.frames))?;
    let (dense, extrapolated) = densify(&keyframes, &frames)?;
    let mut text = String::new();
    for (ns, pose) in &dense {
        text.push_str(&format_line(*ns, pose));
        text.push('\n');
    }
    std::fs::write(&args.out, text)?;
    eprintln!(
        "[densify] keyframes={} frames={} extrapolated={extrapolated} -> {}",
        keyframes.len(),
        dense.len(),
        args.out
    );
    Ok(())
}

/// One keyframe: its stamp, correction and tracker position.
struct Anchor {
    ns: i64,
    correction: Pose3d,
    rotation: SO3F64,
    tracker_position: Vec3F64,
}

/// Every frame posed as `C(t) · T_tracker(t)`, with the frames outside the
/// keyframes' span counted. Stamps must increase in both inputs and every
/// keyframe stamp must be a frame stamp: the correction is only defined
/// where both poses describe the same image.
pub fn densify(
    keyframes: &[(i64, Pose3d)],
    frames: &[(i64, Pose3d)],
) -> Result<(Vec<(i64, Pose3d)>, usize), Error> {
    if keyframes.is_empty() {
        return Err("no keyframe poses".into());
    }
    for (name, poses) in [("keyframe", keyframes), ("frame", frames)] {
        if let Some(w) = poses.windows(2).find(|w| w[1].0 <= w[0].0) {
            return Err(format!("{name} stamps do not increase at {}", w[1].0).into());
        }
    }
    let mut anchors = Vec::with_capacity(keyframes.len());
    for &(ns, refined) in keyframes {
        let Ok(i) = frames.binary_search_by_key(&ns, |&(t, _)| t) else {
            return Err(format!("keyframe stamp {ns} is not a frame stamp").into());
        };
        let tracker = frames[i].1;
        let correction = refined.compose(&tracker.inverse());
        anchors.push(Anchor {
            ns,
            correction,
            rotation: SO3F64::from_matrix(&correction.rotation),
            tracker_position: tracker.translation,
        });
    }
    let (first, last) = (&anchors[0], &anchors[anchors.len() - 1]);
    let mut extrapolated = 0;
    let dense = frames
        .iter()
        .map(|&(ns, tracker)| {
            let j = anchors.partition_point(|a| a.ns <= ns);
            // Before the first or after the last keyframe: held rigid.
            let rigid = match j {
                0 => Some(first),
                j if j == anchors.len() && ns > last.ns => Some(last),
                _ => None,
            };
            if let Some(anchor) = rigid {
                extrapolated += 1;
                return (ns, anchor.correction.compose(&tracker));
            }
            (
                ns,
                interpolate(&anchors[j - 1], anchors.get(j), ns, &tracker),
            )
        })
        .collect();
    Ok((dense, extrapolated))
}

/// `C(t) · T_tracker(t)` between keyframes `a` and `b` (`a` alone at its
/// own stamp or the last one). The correction's translation is about the
/// world origin, over 100 m away on a long walk, so a small rotation
/// change swings it by metres: it is interpolated as the corrected image
/// of the tracker's interpolated position instead.
fn interpolate(a: &Anchor, b: Option<&Anchor>, ns: i64, tracker: &Pose3d) -> Pose3d {
    let Some(b) = b.filter(|_| ns > a.ns) else {
        return a.correction.compose(tracker);
    };
    let alpha = (ns - a.ns) as f64 / (b.ns - a.ns) as f64;
    let rotation = a.rotation.rplus(a.rotation.rminus(&b.rotation) * alpha);
    let pivot = a.tracker_position * (1.0 - alpha) + b.tracker_position * alpha;
    let image = a.correction.transform_point(&pivot) * (1.0 - alpha)
        + b.correction.transform_point(&pivot) * alpha;
    let rotation = rotation.matrix();
    Pose3d::new(
        rotation * tracker.rotation,
        rotation * (tracker.translation - pivot) + image,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Mat3F64;

    fn pose(yaw: f64, x: f64, y: f64) -> Pose3d {
        Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.01 * x, -0.02, yaw)).matrix(),
            Vec3F64::new(x, y, 0.1 * x),
        )
    }

    /// A walk 150 m from the origin, one frame every 50 ms.
    fn tracker() -> Vec<(i64, Pose3d)> {
        (0..200)
            .map(|i| {
                let s = i as f64 * 0.05;
                (
                    1_000 + i * 50_000_000,
                    pose(0.3 * s, 150.0 + 1.4 * s, 0.2 * s * s),
                )
            })
            .collect()
    }

    fn distance(a: &Pose3d, b: &Pose3d) -> (f64, f64) {
        let dr = SO3F64::from_matrix(&(a.rotation.transpose() * b.rotation))
            .log()
            .length();
        ((a.translation - b.translation).length(), dr)
    }

    /// Keyframes that are tracker rows give the tracker back.
    #[test]
    fn seed_keyframes_return_the_tracker() {
        let frames = tracker();
        let keyframes: Vec<_> = frames[10..190].iter().step_by(7).copied().collect();
        let (dense, extrapolated) = densify(&keyframes, &frames).unwrap();
        assert_eq!(dense.len(), frames.len());
        assert_eq!(extrapolated, 10 + (199 - 185));
        for ((t, d), (s, f)) in dense.iter().zip(&frames) {
            assert_eq!(t, s);
            let (dt, dr) = distance(d, f);
            assert!(dt <= 1e-9 && dr <= 1e-9, "{t}: {dt} m {dr} rad");
        }
    }

    /// One correction for every keyframe moves every frame by it, between
    /// and outside the keyframes, and keyframes land on their refined pose.
    #[test]
    fn a_constant_correction_moves_every_frame() {
        let frames = tracker();
        let c = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.002, -0.001, 0.03)).matrix(),
            Vec3F64::new(-3.0, 4.5, 0.2),
        );
        let keyframes: Vec<_> = frames[20..180]
            .iter()
            .step_by(9)
            .map(|&(t, p)| (t, c.compose(&p)))
            .collect();
        let (dense, _) = densify(&keyframes, &frames).unwrap();
        for ((t, d), (_, f)) in dense.iter().zip(&frames) {
            let (dt, dr) = distance(d, &c.compose(f));
            assert!(dt <= 1e-9 && dr <= 1e-9, "{t}: {dt} m {dr} rad");
        }
        for (t, k) in &keyframes {
            let i = frames.iter().position(|(s, _)| s == t).unwrap();
            let (dt, dr) = distance(&dense[i].1, k);
            assert!(dt <= 1e-9 && dr <= 1e-9, "keyframe {t}: {dt} m {dr} rad");
        }
    }

    /// Frames before the first and after the last keyframe take that
    /// keyframe's correction rigidly; between two keyframes with different
    /// corrections the frame lies between their corrected images.
    #[test]
    fn ends_extrapolate_rigidly() {
        let frames = tracker();
        let (ca, cb) = (
            Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1.0, 0.0, 0.0)),
            Pose3d::new(
                SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.01)).matrix(),
                Vec3F64::new(0.0, 2.0, 0.0),
            ),
        );
        let (a, b) = (50, 150);
        let keyframes = [
            (frames[a].0, ca.compose(&frames[a].1)),
            (frames[b].0, cb.compose(&frames[b].1)),
        ];
        let (dense, extrapolated) = densify(&keyframes, &frames).unwrap();
        assert_eq!(extrapolated, a + (199 - b));
        for i in (0..a).chain(b + 1..200) {
            let c = if i < a { ca } else { cb };
            let (dt, dr) = distance(&dense[i].1, &c.compose(&frames[i].1));
            assert!(dt <= 1e-9 && dr <= 1e-9, "frame {i}: {dt} m {dr} rad");
        }
        // Halfway, the shift is near the mean of the two corrections' shifts
        // at that point: a lever-arm swing of 0.01 rad x 150 m would be 1.5 m.
        let mid = (a + b) / 2;
        let p = frames[mid].1.translation;
        let half = (ca.transform_point(&p) + cb.transform_point(&p)) * 0.5;
        let off = (dense[mid].1.translation - half).length();
        assert!(off < 1e-3, "midpoint off by {off} m");
    }

    #[test]
    fn a_keyframe_off_the_frames_is_refused() {
        let frames = tracker();
        let keyframes = [(frames[3].0 + 1, frames[3].1)];
        assert!(densify(&keyframes, &frames).is_err());
    }
}
