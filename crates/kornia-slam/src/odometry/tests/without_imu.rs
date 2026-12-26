//! The window on the synthetic stereo walk from the images alone.

use faer::Mat;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64, Vec6F64};
use kornia_sensors::imu::ImuBias;

use super::super::synthetic::Gauss;
use super::Ledger;
use crate::odometry::config::{VioTuning, VisualJacobians};
use crate::odometry::linearize::VarKind;
use crate::odometry::motion::{MotionEdge, align_newest, landmarks_holding, scaled_motion};
use crate::odometry::state::PoseWithLin;
use crate::odometry::synthetic::{StereoWalk, gravity, stereo_views};
use crate::odometry::window::{FrameInput, FrameReport, Window};

/// Runs `frames` of `walk` without an IMU, calling `each` after every frame.
fn drive(
    walk: &StereoWalk,
    tuning: &VioTuning,
    frames: impl Iterator<Item = usize>,
    pixel_noise: Option<f64>,
    ledger: bool,
    mut each: impl FnMut(usize, &Window, &FrameReport),
) -> Window {
    let mut window = Window::new(tuning, stereo_views(), Pose3d::IDENTITY, gravity());
    window.ledger = ledger.then(Ledger::default);
    let mut gauss = Gauss(0x5eed);
    for k in frames {
        let id = StereoWalk::id(k);
        if window.newest().is_none() {
            window.initialize_without_imu(id);
        }
        let observations = walk.observations(k, pixel_noise.map(|s| (&mut gauss, s)));
        let report = window
            .add_frame(FrameInput {
                id,
                imu: None,
                observations: &observations,
            })
            .unwrap();
        each(k, &window, &report);
    }
    window
}

/// Position (m) and attitude (deg) error of the newest pose at frame `k`, the
/// world being the first camera.
fn error_at(window: &Window, walk: &StereoWalk, k: usize) -> (f64, f64) {
    let estimate = window.frame_pose(window.newest().unwrap()).unwrap();
    let truth = walk
        .truth(k)
        .pose_cw
        .compose(&walk.truth(0).pose_cw.inverse());
    let position = estimate.inverse().translation - truth.inverse().translation;
    let turn = SO3F64::from_matrix(&(estimate.rotation * truth.rotation.transpose())).log();
    (position.length(), turn.length().to_degrees())
}

fn largest(h: &Mat<f64>) -> f64 {
    (0..h.nrows()).map(|d| h[(d, d)].abs()).fold(0.0, f64::max)
}

/// Exact pixels: the images alone hold the path, and no prior row reaches a
/// world transform, roll and pitch included. The bound is wider than with an
/// IMU: few landmarks can leave a dropped pose rank-deficient, and its
/// elimination then adds round-off.
#[test]
fn the_images_alone_recover_the_path() {
    let walk = StereoWalk::new(20.0, ImuBias::default(), None);
    for arm in [
        VisualJacobians::FirstEstimate,
        VisualJacobians::BasaltHybrid,
    ] {
        let tuning = VioTuning {
            visual_jacobians: arm,
            ..VioTuning::default()
        };
        let (mut worst, mut worst_nullspace, mut failed) = ((0.0f64, 0.0f64), 0.0f64, 0);
        drive(
            &walk,
            &tuning,
            0..walk.frames(),
            None,
            false,
            |k, window, report| {
                let (position, turn) = error_at(window, &walk, k);
                worst = (worst.0.max(position), worst.1.max(turn));
                failed += report.solve.map_or(0, |s| usize::from(s.failed));
                assert_eq!(report.optimized, k > 0);
                assert!(report.imu_chi2_nav.is_none() && report.imu_chi2_marg.is_empty());
                // Before the first motion the prior can hold round-off only.
                if largest(&window.twin.h) > 1e-6 * largest(&window.prior.h) {
                    for n in report.nullspace.into_iter().flatten() {
                        worst_nullspace = worst_nullspace.max(n);
                    }
                }
            },
        );
        eprintln!("{arm:?}: {worst:?} m, deg; nullspace {worst_nullspace:.2e}");
        assert!(worst.0 <= 0.02 && worst.1 <= 0.1, "{arm:?}: {worst:?}");
        assert!(worst_nullspace <= 1e-8, "{arm:?}: {worst_nullspace:.3e}");
        assert_eq!(failed, 0, "{arm:?}");
    }
}

/// 0.5 px pixel noise (bounds written before the first run).
#[test]
fn the_images_alone_hold_a_noisy_path() {
    let walk = StereoWalk::new(20.0, ImuBias::default(), None);
    let last = walk.frames() - 1;
    let window = drive(
        &walk,
        &VioTuning::default(),
        0..walk.frames(),
        Some(0.5),
        false,
        |_, _, _| {},
    );
    let (position, turn) = error_at(&window, &walk, last);
    eprintln!("noisy walk without an IMU: {position:.4} m, {turn:.3} deg at 20 s");
    assert!(position <= 0.5, "position {position}");
    assert!(turn <= 1.5, "attitude {turn}");
}

/// The newest poses and the keyframes are the window's only variables, and the
/// prior reads linearized poses only.
#[test]
fn a_window_without_an_imu_holds_poses_only() {
    let walk = StereoWalk::new(6.0, ImuBias::default(), None);
    let tuning = VioTuning {
        max_keyframes: 4,
        keyframe_tracked_share: 0.95,
        ..VioTuning::default()
    };
    let mut dropped = 0;
    let mut keyframes = 0;
    drive(&walk, &tuning, 0..120, Some(0.5), false, |_, w, report| {
        assert!(w.states.is_empty() && w.imu.is_empty());
        assert!(
            w.poses
                .keys()
                .all(|id| w.recent.contains(id) || w.keyframes.contains(id))
        );
        for (_, lm) in w.landmarks.iter() {
            assert!(w.poses.contains_key(&lm.host));
            assert!(lm.observations.keys().all(|(f, _)| w.poses.contains_key(f)));
        }
        keyframes += usize::from(report.keyframe);
        if report.marginalized {
            assert!(w.recent.len() <= 2, "{} newest frames", w.recent.len());
            for entry in &w.prior.order {
                assert_eq!(entry.kind, VarKind::Pose);
                assert!(
                    w.poses
                        .get(&entry.id)
                        .is_some_and(PoseWithLin::is_linearized)
                );
            }
            dropped = keyframes - w.keyframes.len();
        }
    });
    assert!(dropped > 0, "no keyframe was dropped");
}

/// The prior after many marginalizations is the one-shot Schur complement of
/// every factor the window absorbed, and a single missing factor shows.
#[test]
fn the_pose_prior_is_the_one_shot_schur_complement_of_its_ledger() {
    let walk = StereoWalk::new(3.2, ImuBias::default(), None);
    let mut window = drive(
        &walk,
        &VioTuning::default(),
        0..60,
        Some(0.5),
        true,
        |_, _, _| {},
    );
    let ledger = window.ledger.as_mut().unwrap();
    assert!(ledger.priors > 40, "{} marginalizations", ledger.priors);
    let (dh, db) = ledger.compare(&window.prior);
    eprintln!("ledger: {} priors, H {dh:.2e}, b {db:.2e}", ledger.priors);
    assert!(dh <= 1e-9, "H {dh:.3e}");
    assert!(db <= 1e-6, "b {db:.3e}");
    let middle = ledger.entries.len() / 2;
    ledger.entries.remove(middle);
    let (_, db) = ledger.compare(&window.prior);
    assert!(db > 1e-3, "a missing factor moves b by {db:.3e} only");
}

/// The prediction holds the last motion over the time that passed, so missing
/// frames do not end the window.
#[test]
fn missing_frames_keep_the_window() {
    let walk = StereoWalk::new(6.0, ImuBias::default(), None);
    let mut last = 0;
    let window = drive(
        &walk,
        &VioTuning::default(),
        (0..walk.frames()).filter(|k| k % 7 != 3 && k % 11 != 5),
        None,
        false,
        |k, _, _| last = k,
    );
    let (position, turn) = error_at(&window, &walk, last);
    assert!(position <= 0.02 && turn <= 0.1, "{position} m, {turn} deg");
}

/// The edge predicts the last motion again, scaled to the new interval, and is
/// looser the longer it reaches.
#[test]
fn a_motion_edge_predicts_the_last_motion_again() {
    let tuning = VioTuning::default();
    let motion = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.02, -0.05, 0.01)).matrix(),
        Vec3F64::new(0.05, 0.01, -0.03),
    );
    let before = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.4, 0.3, -0.2)).matrix(),
        Vec3F64::new(1.0, -2.0, 0.5),
    );
    let from = motion.compose(&before);
    let (short, next) = MotionEdge::predict(&from, Some((before, 0.05)), 1, 0.05, &tuning);
    let (long, after_two) = MotionEdge::predict(&from, Some((before, 0.05)), 1, 0.1, &tuning);
    let (unknown, stays) = MotionEdge::predict(&from, None, 1, 0.05, &tuning);
    for (pose, expected) in [
        (next, motion.compose(&from)),
        (after_two, motion.compose(&motion).compose(&from)),
        (stays, from),
    ] {
        let off = pose.compose(&expected.inverse());
        assert!(off.translation.length() < 1e-12, "{off:?}");
        assert!(SO3F64::from_matrix(&off.rotation).log().length() < 1e-12);
    }
    for d in [0, 3] {
        assert!(short.omega()[(d, d)] > long.omega()[(d, d)]);
        assert!(short.omega()[(d, d)] > unknown.omega()[(d, d)]);
    }
}

/// A poor prediction moves onto the landmarks before new ones are made from it.
#[test]
fn a_new_pose_aligns_with_the_landmarks_it_sees() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let last = 20;
    let tuning = VioTuning::default();
    let mut window = drive(&walk, &tuning, 0..=last, None, false, |_, _, _| {});
    let newest = window.newest().unwrap();
    let push = [0.03, -0.02, 0.04, 0.01, -0.02, 0.015];
    let pose = window.poses.get_mut(&newest).unwrap();
    pose.apply_increment(&Vec6F64::from_column_slice(&push));
    assert!(error_at(&window, &walk, last).0 > 0.02);
    align_newest(&mut window, StereoWalk::id(last - 1));
    let (position, turn) = error_at(&window, &walk, last);
    assert!(position < 1e-3 && turn < 0.02, "{position} m, {turn} deg");
}

/// Tracks go on when the pose is predicted past their landmarks, but they do
/// not hold it.
#[test]
fn landmarks_behind_the_camera_do_not_hold_a_pose() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let tuning = VioTuning::default();
    let mut window = drive(&walk, &tuning, 0..10, None, false, |_, _, _| {});
    let newest = window.newest().unwrap();
    let connected: usize = window.counts.connected.values().sum();
    assert_eq!(landmarks_holding(&window, newest), connected);
    assert!(connected > 10);
    let past = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.0, 0.0, -1e3));
    let pose = past.compose(&window.frame_pose(newest).unwrap());
    window.poses.insert(newest, PoseWithLin::new(pose));
    assert_eq!(landmarks_holding(&window, newest), 0);
}

/// The shortest window drops the frame before the newest one, but not the
/// speed: a keyframe it keeps gives that.
#[test]
fn a_two_frame_window_keeps_its_speed() {
    let walk = StereoWalk::new(3.0, ImuBias::default(), None);
    let tuning = VioTuning {
        max_states: 2,
        ..VioTuning::default()
    };
    let last = 40;
    let mut window = drive(&walk, &tuning, 0..=last, None, false, |_, _, _| {});
    assert_eq!(window.recent.len(), 1);
    let position = |w: &Window| {
        let pose = w.frame_pose(w.newest().unwrap()).unwrap();
        pose.inverse().translation
    };
    let before = position(&window);
    let blind = FrameInput {
        id: StereoWalk::id(last + 1),
        imu: None,
        observations: &[],
    };
    window.add_frame(blind).unwrap();
    let step = position(&window) - before;
    let to_first = walk.truth(0).pose_cw;
    let truth = |k| {
        to_first
            .compose(&walk.truth(k).pose_cw.inverse())
            .translation
    };
    let true_step = truth(last + 1) - truth(last);
    let off = (step - true_step).length() / true_step.length();
    assert!(off < 0.3, "off by {off} of the true step");
}

#[test]
fn a_motion_scales_with_its_duration() {
    let motion = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.05)).matrix(),
        Vec3F64::new(0.3, 0.1, -0.2),
    );
    let twice = scaled_motion(&motion, 2.0);
    for (scaled, expected) in [
        (scaled_motion(&motion, 1.0), motion),
        (twice, motion.compose(&motion)),
        (scaled_motion(&twice, 0.5), motion),
        (scaled_motion(&motion, 0.0), Pose3d::IDENTITY),
    ] {
        let off = scaled.compose(&expected.inverse());
        assert!(off.translation.length() < 1e-12, "{off:?}");
        assert!(SO3F64::from_matrix(&off.rotation).log().length() < 1e-12);
    }
}
