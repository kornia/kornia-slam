//! The first state of a window that starts in motion: against the simulated
//! walk's true states and against motions written down in closed form.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_sensors::imu::{GRAVITY_MAGNITUDE, ImuBias, ImuMeasurement};

use super::estimator::{estimator, feed as add};
use super::window::{biased, datasheet, r_wb, tilt_deg};
use crate::inertial::nav_state::FrameNavState;
use crate::odometry::config::{VioInitialization, VioTuning};
use crate::odometry::moving_start::{MovingStart, SolvedStart, StartError, StartFrame};
use crate::odometry::synthetic::{
    BodyState, Gauss, HEAD_WALK_IMU_DT, StereoWalk, camera_to_body, stereo_views,
};
use crate::odometry::{OdometryError, SlidingWindowOdometry, WindowStart};

const PIXEL_NOISE: f64 = 0.5;
/// Frames the solver's own tests give it, 0.7 s.
const FRAMES: usize = 15;
/// `VioInitialization::START_FRAMES`: the estimator's first solve and its last.
const LEAST: usize = 10;
const MOST: usize = 30;

/// `n` frames of `walk` from frame `first`, with pixel noise when given.
fn frames(walk: &StereoWalk, first: usize, n: usize, noise: Option<f64>) -> Vec<StartFrame> {
    let mut gauss = Gauss(0x5eed);
    (first..first + n)
        .map(|k| StartFrame {
            id: StereoWalk::id(k),
            timestamp_sec: StereoWalk::time(k),
            observations: walk.observations(k, noise.map(|sigma| (&mut gauss, sigma))),
        })
        .collect()
}

/// The same frames with the left image's tracks alone.
fn left_only(mut frames: Vec<StartFrame>) -> Vec<StartFrame> {
    for frame in &mut frames {
        frame.observations.retain(|o| o.camera == 0);
    }
    frames
}

fn solve(walk: &StereoWalk, frames: &[StartFrame]) -> Result<SolvedStart, StartError> {
    MovingStart {
        frames,
        imu: &walk.readings,
        noise: datasheet(),
        cameras: &stereo_views(),
        t_bc: camera_to_body(),
        tuning: &VioTuning::default(),
        window_velocity: Vec3F64::ZERO,
    }
    .solve(frames.len() >= MOST)
}

/// Error of the velocity in the body frame, m/s: the yaw is a free gauge.
fn velocity_error(estimate: &FrameNavState, truth: &FrameNavState) -> f64 {
    let body = |s: &FrameNavState| r_wb(s).transpose() * s.velocity;
    (body(estimate) - body(truth)).length()
}

/// Two seconds of a body turning at `omega` (body frame, rad/s) from
/// attitude `attitude` while its origin moves at `velocity` (world, m/s):
/// the only specific force is gravity's reaction, so every state and reading
/// is written down, not integrated. Points fill a box in front of the
/// camera, `depth` metres away.
fn steady(attitude: Mat3F64, omega: Vec3F64, velocity: Vec3F64, depth: [f64; 2]) -> StereoWalk {
    let state = |t: f64| BodyState {
        r_wb: attitude * SO3F64::exp(omega * t).matrix(),
        position: velocity * t,
        velocity,
    };
    let steps = 2000;
    let time = |i: usize| i as f64 * HEAD_WALK_IMU_DT;
    let readings = (1..=steps)
        .map(|i| {
            let sample = state(time(i));
            ImuMeasurement {
                timestamp: time(i),
                gyro: omega,
                accel: sample.r_wb.transpose() * Vec3F64::new(0.0, 0.0, GRAVITY_MAGNITUDE),
            }
        })
        .collect();
    let mut gauss = Gauss(0xb0c5);
    let front = attitude * camera_to_body().rotation;
    let points = (0..300)
        .map(|_| {
            let z = depth[0] + (depth[1] - depth[0]) * gauss.uniform();
            let mut side = || (2.0 * gauss.uniform() - 1.0) * z;
            front * Vec3F64::new(side(), side(), z)
        })
        .collect();
    StereoWalk {
        states: (0..=steps).map(|i| state(time(i))).collect(),
        readings,
        points,
        bias: ImuBias::default(),
    }
}

/// Independent of the preintegrator. Position and roll are sinusoids, so
/// the accelerometer and gyro at each sample are their exact derivatives.
fn turning() -> StereoWalk {
    let mut walk = steady(tilted(), Vec3F64::ZERO, Vec3F64::ZERO, [2.0, 8.0]);
    walk.readings.clear();
    for (i, body) in walk.states.iter_mut().enumerate() {
        let t = i as f64 * HEAD_WALK_IMU_DT;
        let (s, c) = (8.0 * t).sin_cos();
        body.r_wb = tilted() * SO3F64::exp(Vec3F64::new(0.25 * s, 0.0, 0.0)).matrix();
        body.position = Vec3F64::new(0.6 * t, 0.08 * s, 0.03 * c);
        body.velocity = Vec3F64::new(0.6, 0.64 * c, -0.24 * s);
        if i % 5 == 0 {
            walk.readings.push(ImuMeasurement {
                timestamp: t,
                gyro: Vec3F64::new(2.0 * c, 0.0, 0.0),
                accel: body.r_wb.transpose()
                    * Vec3F64::new(0.0, -5.12 * s, GRAVITY_MAGNITUDE - 1.92 * c),
            });
        }
    }
    walk
}

#[test]
fn a_turn_sampled_at_200_hz_recovers_motion_and_velocity_uncertainty() {
    let walk = turning();
    let truth = walk.truth(0);
    let clean = frames(&walk, 0, FRAMES, None);
    for input in [clean.clone(), left_only(clean.clone())] {
        let result = solve(&walk, &input).unwrap();
        let error = velocity_error(&result.state, &truth);
        assert!(error < 0.05, "{error} m/s");
        assert!(tilt_deg(&result.state, &truth) < 1.0);
    }
    let mut squared = 0.0;
    for seed in 1..=12 {
        let mut rng = Gauss(seed);
        let mut input = clean.clone();
        for frame in &mut input {
            for o in &mut frame.observations {
                for x in &mut o.pixel {
                    *x += PIXEL_NOISE * rng.normal();
                }
            }
        }
        let result = solve(&walk, &input).unwrap();
        let error = velocity_error(&result.state, &truth);
        assert!(error < 0.05, "seed {seed}: {error} m/s");
        assert!(tilt_deg(&result.state, &truth) < 1.0);
        squared += (error / result.velocity_sigma).powi(2);
    }
    let rms = (squared / 12.0).sqrt();
    assert!(
        (0.5..1.5).contains(&rms),
        "{rms} times the estimated deviation"
    );
}

fn tilted() -> Mat3F64 {
    SO3F64::exp(Vec3F64::new(0.2, -0.1, 0.4)).matrix()
}

/// Fifteen frames (0.7 s) of a walk at 1.2 m/s with a gyro bias of 4.6 °/s,
/// noise on every reading and pixel: from any phase of the gait.
#[test]
fn a_start_in_motion_recovers_velocity_gravity_and_gyro_bias() {
    let bias = ImuBias {
        accel: Vec3F64::ZERO,
        ..biased()
    };
    let walk = StereoWalk::new(6.0, bias, Some((datasheet(), 7)));
    for first in [5, 20, 33, 60, 100] {
        let solved = solve(&walk, &frames(&walk, first, FRAMES, Some(PIXEL_NOISE))).unwrap();
        let truth = walk.truth(first);
        let velocity = velocity_error(&solved.state, &truth);
        let tilt = tilt_deg(&solved.state, &truth);
        let gyro = (solved.state.bias.gyro - bias.gyro).length();
        assert!(velocity < 0.02, "frame {first}: {velocity} m/s");
        assert!(tilt < 0.5, "frame {first}: {tilt} deg");
        assert!(gyro < 2e-3, "frame {first}: {gyro} rad/s");
    }
}

/// An accelerometer bias of 0.16 m/s² is one sum with gravity in so short a
/// time: it tilts the start by at most `0.16 / 9.81` rad, 0.93°, and leaves
/// the velocity.
#[test]
fn an_accelerometer_bias_costs_tilt_and_not_velocity() {
    let walk = StereoWalk::new(6.0, biased(), Some((datasheet(), 7)));
    for first in [5, 20, 60] {
        let solved = solve(&walk, &frames(&walk, first, FRAMES, Some(PIXEL_NOISE))).unwrap();
        let truth = walk.truth(first);
        let velocity = velocity_error(&solved.state, &truth);
        let tilt = tilt_deg(&solved.state, &truth);
        assert!(velocity < 0.05, "frame {first}: {velocity} m/s");
        assert!(tilt < 1.2, "frame {first}: {tilt} deg");
    }
}

/// Motions the accelerometer cannot tell from rest, and rest itself: known
/// scale leaves none of them open.
#[test]
fn constant_velocity_pure_rotation_and_rest_are_determined() {
    let (still, turn) = (Vec3F64::ZERO, Vec3F64::new(0.1, -0.5, 0.2));
    let forward = Vec3F64::new(0.7, -0.4, 0.5);
    for (name, omega, velocity) in [
        ("constant velocity", still, forward),
        ("pure rotation", turn, still),
        ("rest", still, still),
        ("both", turn, forward),
    ] {
        let walk = steady(tilted(), omega, velocity, [2.0, 8.0]);
        for noise in [None, Some(PIXEL_NOISE)] {
            let solved = solve(&walk, &frames(&walk, 4, FRAMES, noise))
                .unwrap_or_else(|e| panic!("{name}, noise {noise:?}: {e}"));
            let r = r_wb(&solved.state);
            let turned = tilted() * SO3F64::exp(omega * StereoWalk::time(4)).matrix();
            let expected = turned.transpose() * velocity;
            let up = turned.transpose() * Vec3F64::new(0.0, 0.0, 1.0);
            let v = (r.transpose() * solved.state.velocity - expected).length();
            let tilt = (r.transpose() * Vec3F64::new(0.0, 0.0, 1.0))
                .cross(up)
                .length();
            // With noise an accelerometer bias of the prior's 0.1 m/s²
            // may stand for a tilt of 0.1 / 9.81.
            let (max_v, max_tilt) = match noise {
                Some(_) => (0.02, 1e-2),
                None => (1e-3, 5e-4),
            };
            assert!(v < max_v, "{name} {noise:?}: {v} m/s");
            assert!(tilt < max_tilt, "{name} {noise:?}: {tilt} rad");
        }
    }
}

/// Without one right pixel the accelerometer alone gives the scale: a second
/// and a half of a walk that turns and bobs is enough.
#[test]
fn the_left_image_alone_recovers_the_velocity() {
    let walk = StereoWalk::new(6.0, ImuBias::default(), Some((datasheet(), 7)));
    for first in [5, 20, 33, 60] {
        let frames = left_only(frames(&walk, first, MOST, Some(PIXEL_NOISE)));
        let solved = solve(&walk, &frames).unwrap();
        let velocity = velocity_error(&solved.state, &walk.truth(first));
        assert!(velocity < 0.05, "frame {first}: {velocity} m/s");
    }
}

/// At constant velocity the scene and the speed scale together, whatever the
/// number of frames, unless a stereo pair measures a depth. The left image
/// alone and a scene at 3 km (0.016 px of disparity) measure none.
#[test]
fn a_motion_without_scale_gives_no_start() {
    let velocity = Vec3F64::new(0.7, -0.4, 0.5);
    let near = steady(tilted(), Vec3F64::ZERO, velocity, [2.0, 8.0]);
    let far = steady(tilted(), Vec3F64::ZERO, velocity, [2500.0, 3500.0]);
    let noise = Some(PIXEL_NOISE);
    for (walk, frames) in [
        (&near, left_only(frames(&near, 0, MOST, noise))),
        (&far, frames(&far, 0, MOST, noise)),
    ] {
        let result = solve(walk, &frames);
        assert!(
            matches!(result, Err(StartError::Unobservable { .. })),
            "{result:?}"
        );
    }
}

/// Nine points are one short, and one frame holds no track of three pixels.
#[test]
fn too_few_tracks_give_no_start() {
    let mut walk = steady(tilted(), Vec3F64::ZERO, Vec3F64::ZERO, [2.0, 8.0]);
    let (tracks, needed) = (0, 10);
    assert_eq!(
        solve(&walk, &frames(&walk, 0, 1, None)).unwrap_err(),
        StartError::TooFewTracks { tracks, needed }
    );
    let seen = frames(&walk, 0, 1, None).remove(0).observations;
    let inside = |id: usize| {
        seen.iter()
            .any(|o| o.camera == 1 && o.landmark == id as u64)
    };
    let points: Vec<_> = (0..walk.points.len()).filter(|&id| inside(id)).collect();
    walk.points = points.iter().take(9).map(|&id| walk.points[id]).collect();
    let (tracks, needed) = (9, 10);
    assert_eq!(
        solve(&walk, &frames(&walk, 0, FRAMES, None)).unwrap_err(),
        StartError::TooFewTracks { tracks, needed }
    );
}

/// A scene 6 to 12 m away at 2.8 m/s, where a pixel moves a stereo depth by
/// up to a third: the speed keeps its scale.
#[test]
fn a_deep_scene_keeps_its_scale() {
    let velocity = Vec3F64::new(2.1, -1.2, 1.5);
    let turn = Vec3F64::new(0.1, -0.5, 0.2);
    let walk = steady(tilted(), turn, velocity, [6.0, 12.0]);
    let solved = solve(&walk, &frames(&walk, 4, FRAMES, Some(PIXEL_NOISE))).unwrap();
    let share = solved.state.velocity.length() / velocity.length();
    assert!((share - 1.0).abs() < 0.02, "{share} of the speed");
}

/// Every frame's tracks slid by another amount: no motion explains them.
#[test]
fn frames_that_disagree_give_no_start() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let mut frames = frames(&walk, 0, FRAMES, None);
    let mut gauss = Gauss(0xd15a);
    for frame in &mut frames {
        let slide = gauss.vec3(40.0);
        for o in &mut frame.observations {
            o.pixel[0] += slide.x;
            o.pixel[1] += slide.y;
        }
    }
    let result = solve(&walk, &frames);
    assert!(
        matches!(result, Err(StartError::Inconsistent { .. })),
        "{result:?}"
    );
}

/// What a tracker gets wrong stays under the kernel: one frame whose tracks
/// all slid 30 px, as on a repeated texture, and a tenth of the tracks each
/// lost to another point 20 px away halfway through.
#[test]
fn wrong_tracks_do_not_pull_the_start() {
    let walk = StereoWalk::new(6.0, ImuBias::default(), Some((datasheet(), 7)));
    let clean = frames(&walk, 20, FRAMES, Some(PIXEL_NOISE));
    let mut slid = clean.clone();
    for o in &mut slid[6].observations {
        o.pixel[0] += 30.0;
    }
    let mut lost = clean;
    for frame in &mut lost[7..] {
        for o in frame
            .observations
            .iter_mut()
            .filter(|o| o.landmark % 10 == 0)
        {
            o.pixel[1] += 20.0;
        }
    }
    for frames in [slid, lost] {
        let solved = solve(&walk, &frames).unwrap();
        let velocity = velocity_error(&solved.state, &walk.truth(20));
        assert!(velocity < 0.05, "{velocity} m/s");
    }
}

fn inertial(tuning: &VioTuning) -> SlidingWindowOdometry {
    let mut odo = estimator(tuning);
    odo.initialization = VioInitialization::Inertial;
    odo
}

/// Adds frame `k` and gives what `process_pair` makes of it: no estimate
/// while the frames wait.
fn feed(odo: &mut SlidingWindowOdometry, walk: &StereoWalk, k: usize) -> Result<(), OdometryError> {
    add(odo, walk, k)?;
    held(odo)
}

/// The starts that have been checked.
fn checked(odo: &SlidingWindowOdometry) -> u64 {
    odo.counters.inertial_starts + odo.counters.inertial_fallbacks
}

fn held(odo: &SlidingWindowOdometry) -> Result<(), OdometryError> {
    match odo.waiting.len() {
        0 => Ok(()),
        frames => Err(OdometryError::Initializing { frames }),
    }
}

fn newest(odo: &SlidingWindowOdometry) -> FrameNavState {
    odo.window.newest_state().unwrap().value()
}

/// The first nine frames give no estimate and say so; the tenth ends the
/// wait, and the estimate has the body's velocity from there on, whether the
/// window found it by itself or started again.
#[test]
fn the_estimator_waits_until_its_start_is_checked() {
    let walk = StereoWalk::new(4.0, biased(), None);
    let mut odo = inertial(&VioTuning::default());
    odo.push_imu(&walk.readings);
    for k in 20..29 {
        let Err(OdometryError::Initializing { frames }) = feed(&mut odo, &walk, k) else {
            panic!("frame {k} gave an estimate or another error");
        };
        assert_eq!(frames, k - 19);
    }
    feed(&mut odo, &walk, 29).unwrap();
    assert_eq!(checked(&odo), 1);
    assert_eq!((odo.segment, odo.counters.resets), (0, 0));
    assert!(odo.waiting.is_empty());
    for k in 30..60 {
        let velocity = velocity_error(&newest(&odo), &walk.truth(k - 1));
        assert!(velocity < 0.05, "frame {k}: {velocity} m/s");
        feed(&mut odo, &walk, k).unwrap();
    }
}

/// `walk` as the left camera alone sees it, frame `k`.
fn feed_left(
    odo: &mut SlidingWindowOdometry,
    walk: &StereoWalk,
    k: usize,
) -> Result<(), OdometryError> {
    let t = StereoWalk::time(k);
    let imu = odo.preintegrate(t);
    let mut left = walk.observations(k, None);
    left.retain(|o| o.camera == 0);
    odo.add_frame(t, imu, &left)?;
    held(odo)
}

/// Without the right image the wait lasts until the motion has shown the
/// scale, and the window then keeps it.
#[test]
fn a_start_without_the_right_image_waits_for_the_scale() {
    let walk = StereoWalk::new(6.0, ImuBias::default(), None);
    let mut odo = inertial(&VioTuning::default());
    odo.push_imu(&walk.readings);
    let first = (20..20 + MOST).find(|&k| feed_left(&mut odo, &walk, k).is_ok());
    let first = first.expect("a start");
    assert!(first > 18 + LEAST, "at frame {first}");
    assert!(matches!(
        odo.counters.last_start,
        Some(WindowStart::Inertial { .. })
    ));
    for k in first + 1..100 {
        feed_left(&mut odo, &walk, k).unwrap();
        let velocity = velocity_error(&newest(&odo), &walk.truth(k));
        assert!(velocity < 0.05, "frame {k}: {velocity} m/s");
    }
}

/// `Rest` and `Inertial` on the same frames and readings: `Inertial` holds
/// back `waits` frames, and its window equals `Rest`'s all along, to the bit.
/// Returns how it started.
fn starts_as_rest(
    feed: impl Fn(&mut SlidingWindowOdometry, usize) -> Result<(), OdometryError>,
    readings: &[ImuMeasurement],
    waits: usize,
) -> WindowStart {
    let mut rest = estimator(&VioTuning::default());
    let mut odo = inertial(&VioTuning::default());
    for k in 0..36 {
        // As a recording gives them: with each frame, the samples up to it
        // and one or two more.
        let until = |k: usize| StereoWalk::time(k) + 2.0 * HEAD_WALK_IMU_DT;
        let of = |k: usize| readings.partition_point(|r| r.timestamp <= until(k));
        let new = &readings[if k == 0 { 0 } else { of(k - 1) }..of(k)];
        rest.push_imu(new);
        odo.push_imu(new);
        feed(&mut rest, k).unwrap();
        let result = feed(&mut odo, k);
        assert_eq!(result.is_ok(), k >= waits, "frame {k}: {result:?}");
        let (a, b) = (newest(&rest), newest(&odo));
        assert_eq!(a.pose_cw.rotation, b.pose_cw.rotation, "frame {k}");
        assert_eq!(a.pose_cw.translation, b.pose_cw.translation, "frame {k}");
        assert_eq!(a.velocity, b.velocity, "frame {k}");
    }
    let c = &odo.counters;
    assert_eq!((c.inertial_starts, c.inertial_fallbacks), (0, 1));
    c.last_start.unwrap()
}

/// At the last frame a velocity known to 0.13 m/s only still refutes a window
/// that is wrong by 1 m/s, whether the body or the window is the one that
/// moves, and not one that may as well be right.
#[test]
fn the_last_frames_refute_a_window_that_is_clearly_wrong() {
    let turn = Vec3F64::new(0.1, -0.5, 0.2);
    let direction = Vec3F64::new(0.7, -0.4, 0.6);
    for (body, window, starts) in [(1.0, 0.0, true), (0.05, 0.0, false), (0.05, 1.0, true)] {
        let mut walk = steady(tilted(), turn, direction * body, [12.0, 16.0]);
        walk.points.truncate(150);
        let frames = frames(&walk, 4, 8, Some(2.0 * PIXEL_NOISE));
        let start = MovingStart {
            frames: &frames,
            imu: &walk.readings,
            noise: datasheet(),
            cameras: &stereo_views(),
            t_bc: camera_to_body(),
            tuning: &VioTuning::default(),
            window_velocity: r_wb(&walk.truth(11)).transpose() * (direction * window),
        };
        let waiting = start.solve(false);
        assert!(matches!(waiting, Err(StartError::Unobservable { .. })));
        let last = start.solve(true).map(|s| s.refutes_window);
        assert_eq!(last.unwrap_or(false), starts, "{body} {window}");
    }
}

/// The last frame that determines no state starts the window as `Rest` does
/// at the first: with too few tracks, and with a constant velocity seen by
/// the left image alone.
#[test]
fn a_failed_solve_starts_as_rest_does() {
    let mut walk = StereoWalk::new(2.0, ImuBias::default(), None);
    walk.points.truncate(20);
    let few = |odo: &mut _, k| feed(odo, &walk, k);
    let reason = starts_as_rest(few, &walk.readings, MOST - 1);
    assert!(
        matches!(reason, WindowStart::Rest(StartError::TooFewTracks { .. })),
        "{reason:?}"
    );
    let velocity = Vec3F64::new(0.7, -0.4, 0.5);
    let walk = steady(tilted(), Vec3F64::ZERO, velocity, [2.0, 8.0]);
    let left = |odo: &mut _, k| feed_left(odo, &walk, k);
    let reason = starts_as_rest(left, &walk.readings, MOST - 1);
    assert!(
        matches!(reason, WindowStart::Rest(StartError::Unobservable { .. })),
        "{reason:?}"
    );
}

/// Frames on both sides of a gap in the IMU share no known motion, so the
/// wait ends at the gap. An IMU too slow for any interval ends it at once.
#[test]
fn a_gap_in_the_imu_starts_as_rest_does() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let gap = StereoWalk::time(3)..StereoWalk::time(5);
    let gapped = |r: &&ImuMeasurement| !gap.contains(&r.timestamp);
    let once: Vec<_> = walk.readings.iter().filter(gapped).copied().collect();
    let slow: Vec<_> = walk.readings.iter().step_by(33).copied().collect();
    let feed = |odo: &mut _, k| feed(odo, &walk, k);
    for (readings, waits) in [(once, 4), (slow, 1)] {
        let gap = WindowStart::Rest(StartError::ImuGap);
        assert_eq!(starts_as_rest(feed, &readings, waits), gap);
    }
}

/// Frames from before the IMU's first reading are refused one by one, as by
/// `Rest`; the wait begins with the first that has one.
#[test]
fn frames_before_the_imu_do_not_wait() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let mut odo = inertial(&VioTuning::default());
    let since = |r: &&ImuMeasurement| r.timestamp > StereoWalk::time(4) - 0.01;
    let readings: Vec<_> = walk.readings.iter().filter(since).copied().collect();
    odo.push_imu(&readings);
    for k in 0..4 {
        let result = feed(&mut odo, &walk, k);
        assert!(
            matches!(result, Err(OdometryError::NoGravity)),
            "{result:?}"
        );
    }
    for k in 4..4 + LEAST {
        let result = feed(&mut odo, &walk, k);
        assert_eq!(result.is_ok(), k == 3 + LEAST, "frame {k}: {result:?}");
    }
    assert_eq!(checked(&odo), 1);
}

/// A restart in motion waits again and starts the next segment right.
#[test]
fn a_restart_waits_again() {
    let walk = StereoWalk::new(4.0, ImuBias::default(), None);
    let mut odo = inertial(&VioTuning::default());
    odo.push_imu(&walk.readings);
    for k in 0..17 {
        let _ = feed(&mut odo, &walk, k);
    }
    odo.window.prior.order[0].id = -7;
    let mut k = 17;
    while odo.counters.resets == 0 {
        let _ = feed(&mut odo, &walk, k);
        k += 1;
    }
    assert_eq!(odo.waiting.len(), 1);
    for k in k..k + LEAST - 1 {
        let _ = feed(&mut odo, &walk, k);
    }
    assert_eq!(odo.segment, 1);
    assert_eq!(checked(&odo), 2);
    let velocity = velocity_error(&newest(&odo), &walk.truth(k + LEAST - 2));
    assert!(velocity < 0.02, "{velocity} m/s");
}

/// The body starts at the world origin with zero yaw freedom taken by the
/// shortest rotation, as `Rest` places it.
#[test]
fn the_solved_state_sits_at_the_world_origin() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let solved = solve(&walk, &frames(&walk, 10, FRAMES, None)).unwrap();
    let body: Pose3d = camera_to_body().compose(&solved.state.pose_cw).inverse();
    assert!(body.translation.length() < 1e-6, "{:?}", body.translation);
}

/// A window that refuses a replayed frame restarts at the newest one, as
/// after any frame it refuses, and the wait begins again.
#[test]
fn a_refused_replay_does_not_count_as_a_start() {
    let walk = StereoWalk::new(4.0, ImuBias::default(), None);
    let mut odo = inertial(&VioTuning::default());
    odo.push_imu(&walk.readings);
    for k in 20..19 + LEAST {
        assert!(feed(&mut odo, &walk, k).is_err());
    }
    // An id out of order means nothing to the solve; the window refuses it.
    odo.waiting[3].id = StereoWalk::id(0);
    assert!(feed(&mut odo, &walk, 19 + LEAST).is_err());
    let c = &odo.counters;
    assert_eq!(
        (c.resets, c.inertial_starts, c.inertial_fallbacks),
        (1, 0, 0)
    );
    assert!(c.last_start.is_none());
    assert_eq!((odo.waiting.len(), odo.window.states.len()), (1, 1));
}

/// A body at rest: the solve agrees with the window, which goes on untouched.
#[test]
fn a_window_that_is_right_goes_on_as_rest_does() {
    let walk = steady(tilted(), Vec3F64::ZERO, Vec3F64::ZERO, [2.0, 8.0]);
    let feed = |odo: &mut _, k| feed(odo, &walk, k);
    let start = starts_as_rest(feed, &walk.readings, LEAST - 1);
    assert_eq!(start, WindowStart::Confirmed);
}
