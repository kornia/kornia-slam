use std::sync::Arc;

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

use super::tests::{BEAMS, CORRIDOR, Drive, ROOM, error, motion, scan_of};
use super::*;
use crate::fusion::{EdgeKind, Health, KeyframeId, SourceId};

/// Half a metre and 40 degrees: past the matcher's window on every axis.
const SLIP: [f64; 3] = [0.4, 0.3, 40.0 * std::f64::consts::PI / 180.0];
const STEP: [f64; 3] = [0.03, 0.0, 0.02];
const STILL: [f64; 3] = [0.0; 3];

/// A drive in `walls` that has tracked a metre.
fn driven(walls: [[f64; 2]; 2], config: PlanarConfig) -> Drive {
    let mut drive = Drive::new(walls, [0.0; 3], config);
    drive.step(STILL, STILL);
    for _ in 0..20 {
        let update = drive.step([0.05, 0.0, 0.02], [0.052, 0.0, 0.021]);
        assert_eq!(update.status, PlanarStatus::Tracked);
    }
    drive
}

fn is_right(update: &PlanarUpdate, drive: &Drive) -> bool {
    let (distance, turn) = error(update.pose, drive.truth.delta);
    distance < 0.03 && turn < 1f64.to_radians()
}

/// Moves the base by `truth` while the wheels report `reported`, drives on,
/// and returns which scan since then is the first tracked one.
fn scans_to_recover(drive: &mut Drive, truth: [f64; 3], reported: [f64; 3]) -> Option<usize> {
    let mut update = drive.step(truth, reported);
    for scan in 1..=12 {
        if update.status == PlanarStatus::Tracked {
            assert!(is_right(&update, drive), "{update:?}");
            return Some(scan);
        }
        assert!(!update.added);
        update = drive.step(STEP, STEP);
    }
    None
}

#[test]
fn a_slip_past_the_window_is_recovered_within_five_scans() {
    // The wheels spin while the base stands, and the base is pushed while the
    // wheels stand.
    for (truth, reported) in [(STILL, SLIP), (SLIP, STILL)] {
        let mut drive = driven(ROOM, PlanarConfig::default());
        let scans = scans_to_recover(&mut drive, truth, reported);
        assert!(scans.is_some_and(|n| (2..=5).contains(&n)), "{scans:?}");
        for _ in 0..10 {
            let update = drive.step(STEP, STEP);
            assert!(is_right(&update, &drive), "{update:?}");
        }

        let narrow = PlanarConfig {
            recovery_linear_window: 0.0,
            recovery_angular_window: 0.0,
            ..Default::default()
        };
        let mut drive = driven(ROOM, narrow);
        assert_eq!(scans_to_recover(&mut drive, truth, reported), None);
    }
}

/// A prior that says how wrong it may be is searched that far at once.
#[test]
fn the_window_follows_the_covariance_of_the_prior() {
    let run = |variance: [f64; 3]| {
        let mut drive = driven(ROOM, PlanarConfig::default());
        drive.truth = drive.truth.compose(&motion(SLIP));
        let prior = PlanarMotion {
            delta: STILL,
            covariance: Mat3F64::from_diagonal(Vec3F64::from_array(variance)),
        };
        let scan = scan_of(ROOM, drive.truth.delta, drive.time + 0.1);
        let update = drive.odometry.process(&scan, &prior).unwrap();
        (update, drive)
    };
    let (update, drive) = run([0.03, 0.03, 0.06]);
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(update.added && is_right(&update, &drive), "{update:?}");
    assert_eq!(run([1e-6; 3]).0.status, PlanarStatus::HoldingPrior);
}

#[test]
fn a_place_out_of_reach_is_lost_until_a_reset() {
    let mut drive = driven(ROOM, PlanarConfig::default());
    let kept = drive.odometry.keyframes().len();
    // Another room, which is nowhere in the map.
    drive.walls = [[-1.2, 0.9], [-0.7, 1.9]];
    drive.truth = PlanarMotion::IDENTITY;
    let statuses: Vec<_> = (0..8)
        .map(|_| {
            let update = drive.step(STEP, STEP);
            assert!(!update.added, "{update:?}");
            assert_eq!(update.keyframe, None);
            update.status
        })
        .collect();
    assert_eq!(statuses[..3], [PlanarStatus::HoldingPrior; 3]);
    assert_eq!(statuses[3..], [PlanarStatus::Lost; 5]);
    assert_eq!(drive.odometry.keyframes().len(), kept);

    drive.odometry.reset(drive.truth.delta).unwrap();
    for _ in 0..10 {
        let update = drive.step(STEP, STEP);
        assert!(is_right(&update, &drive), "{update:?}");
    }
    let indices: Vec<u64> = drive
        .odometry
        .keyframes()
        .map(|keyframe| keyframe.id.index)
        .collect();
    assert!(indices.len() > kept);
    assert!(indices.iter().copied().eq(0..indices.len() as u64));
}

/// The base may be anywhere: a scan that cannot say where is lost at once.
#[test]
fn an_uncertain_prior_without_a_match_is_lost() {
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    odometry
        .process(&scan_of(ROOM, STILL, 0.0), &PlanarMotion::IDENTITY)
        .unwrap();
    let mut prior = motion(STEP);
    prior.covariance = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, 10.0));
    let empty = PlanarScan::new(0.1, Vec::new(), BEAMS);
    let update = odometry.process(&empty, &prior).unwrap();
    assert_eq!(update.status, PlanarStatus::Lost);
    let truth = motion(STEP).compose(&motion(STEP)).delta;
    let update = odometry
        .process(&scan_of(ROOM, truth, 0.2), &motion(STEP))
        .unwrap();
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(update.added, "the anchor's certainty is back");
    assert!(error(update.pose, truth).0 < 0.02);
}

/// The wheels slide along one wall of the room: the others still match, so
/// the match looks fine but for the direction it leaves open.
#[test]
fn a_slide_that_keeps_half_of_the_match_is_found() {
    let mut drive = driven(ROOM, PlanarConfig::default());
    let update = drive.step(STILL, [0.0, 0.35, 0.0]);
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(is_right(&update, &drive), "{update:?}");
}

/// Along a corridor every place is as good, so a wide search has no answer.
#[test]
fn a_wide_match_that_is_not_unique_is_refused() {
    let mut drive = driven_along_a_corridor();
    drive.truth = drive.truth.compose(&motion([0.3, 0.0, 0.0]));
    let mut prior = motion(STILL);
    prior.covariance = Mat3F64::from_diagonal(Vec3F64::new(0.04, 0.04, 0.01));
    let scan = scan_of(CORRIDOR, drive.truth.delta, drive.time + 0.1);
    let update = drive.odometry.process(&scan, &prior).unwrap();
    assert!(update.response.unwrap() > 0.5, "{update:?}");
    assert_eq!(update.status, PlanarStatus::HoldingPrior);
    assert!(!update.added);
}

/// Wheels that stand still report noise. While the scans match it must not add
/// up: a corridor has no answer for a search that wide.
#[test]
fn a_base_that_stands_in_a_corridor_stays_tracked() {
    let mut drive = driven_along_a_corridor();
    let kept = drive.odometry.keyframes().len();
    let mut prior = motion(STILL);
    prior.covariance = Mat3F64::from_diagonal(Vec3F64::new(1e-4, 1e-4, 1e-4));
    for i in 1..=100 {
        let scan = scan_of(CORRIDOR, drive.truth.delta, drive.time + 0.1 * f64::from(i));
        let update = drive.odometry.process(&scan, &prior).unwrap();
        assert_eq!(update.status, PlanarStatus::Tracked, "scan {i}");
    }
    assert_eq!(drive.odometry.keyframes().len(), kept);
}

/// The base is pushed along a corridor while its view is blocked. The first
/// clear scan matches at the prior as well as anywhere else.
#[test]
fn a_pose_lost_in_a_corridor_stays_lost_until_a_reset() {
    let mut drive = driven_along_a_corridor();
    for _ in 0..8 {
        drive.truth = drive.truth.compose(&motion([0.1, 0.0, 0.0]));
        drive.time += 0.1;
        let speck = PlanarScan::new(drive.time, vec![[0.01, 0.0]], BEAMS);
        drive.odometry.process(&speck, &motion(STILL)).unwrap();
    }
    for _ in 0..5 {
        let update = drive.step(STEP, STEP);
        assert_eq!(update.status, PlanarStatus::Lost);
        assert!(!update.added);
    }
    drive.odometry.reset(drive.truth.delta).unwrap();
    let update = drive.step(STEP, STEP);
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(is_right(&update, &drive), "{update:?}");
}

/// A covered lidar, or part of a first revolution.
#[test]
fn a_poor_first_scan_gives_way_to_a_fuller_one() {
    for returns in [1, 10, 30, 40, 60, 90] {
        let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
        let mut first = scan_of(ROOM, STILL, 0.0);
        first.points.truncate(returns);
        let update = odometry.process(&first, &PlanarMotion::IDENTITY).unwrap();
        assert_eq!(update.status, PlanarStatus::Tracked);
        for i in 1..=10 {
            let scan = scan_of(ROOM, STILL, f64::from(i));
            let update = odometry.process(&scan, &motion(STILL)).unwrap();
            assert_eq!(update.status, PlanarStatus::Tracked, "{returns} returns");
            assert!(error(update.pose, STILL).0 < 0.02, "{update:?}");
        }
    }
    // A scan that no grid can hold does not cost the map it would replace.
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    let speck = PlanarScan::new(0.0, vec![[2.0, 1.0]], BEAMS);
    odometry.process(&speck, &PlanarMotion::IDENTITY).unwrap();
    let mut wide = scan_of(ROOM, STILL, 1.0);
    wide.points[0] = [1e3, 1e3];
    assert!(odometry.process(&wide, &motion(STILL)).is_err());
    let again = PlanarScan::new(2.0, vec![[2.0, 1.0]], BEAMS);
    let update = odometry.process(&again, &motion(STILL)).unwrap();
    assert!(update.response.is_some(), "{update:?}");
}

fn driven_along_a_corridor() -> Drive {
    let mut drive = Drive::new(CORRIDOR, [0.0; 3], PlanarConfig::default());
    drive.step(STILL, STILL);
    for _ in 0..60 {
        drive.step([0.05, 0.0, 0.0], [0.05, 0.0, 0.0]);
    }
    drive
}

/// A covered lidar on a base that stands is no sign of a wrong pose.
#[test]
fn empty_scans_at_a_standstill_are_never_lost() {
    let mut drive = driven(ROOM, PlanarConfig::default());
    for i in 1..=20 {
        let empty = PlanarScan::new(drive.time + 0.1 * i as f64, Vec::new(), BEAMS);
        let update = drive.odometry.process(&empty, &motion(STILL)).unwrap();
        assert_eq!(update.status, PlanarStatus::HoldingPrior);
    }
}

#[test]
fn every_added_scan_is_a_keyframe_in_the_laser_frame() {
    let mount = [0.3, -0.1, 0.4];
    let mut config = PlanarConfig::new(mount);
    config.source = SourceId(7);
    config.buffer_scans = 2;
    let mut drive = Drive::new(ROOM, mount, config);
    drive.step(STILL, STILL);
    let mut made = 0;
    for _ in 0..40 {
        let update = drive.step([0.05, 0.0, 0.03], [0.05, 0.0, 0.03]);
        let front_end = drive.odometry.front_end_update(&update);
        assert_eq!(front_end.health, Health::Tracked);
        assert_eq!(front_end.time, drive.time);
        assert_eq!(front_end.keyframe.is_some(), update.added);
        let Some(keyframe) = front_end.keyframe else {
            continue;
        };
        made += 1;
        let id = KeyframeId {
            source: SourceId(7),
            index: made,
        };
        assert_eq!((keyframe.id, keyframe.time), (id, drive.time));
        let edge = front_end.edge.unwrap();
        assert_eq!((edge.from.index, edge.to), (made - 1, id));
        assert_eq!(edge.kind, EdgeKind::Odometry);
        // Body in world, planar.
        let pose = keyframe.pose;
        let [x, y, yaw] = update.pose;
        assert!((pose.translation - Vec3F64::new(x, y, 0.0)).length() < 1e-12);
        let forward = pose.rotation * Vec3F64::new(1.0, 0.0, 0.0);
        assert!((forward - Vec3F64::new(yaw.cos(), yaw.sin(), 0.0)).length() < 1e-12);
        let laser = drive.truth.compose(&motion(mount)).delta;
        let scan = scan_of(ROOM, laser, drive.time);
        assert_eq!(*keyframe.data, scan);
        let stored = drive.odometry.keyframe(id).unwrap();
        assert!(Arc::ptr_eq(&stored.data, &keyframe.data), "one copy");
    }
    // Past the map buffer they are still stored.
    assert!(made > 4);
    let odometry = &mut drive.odometry;
    assert_eq!(odometry.keyframes().len() as u64, made + 1);

    let id = |source, index| KeyframeId {
        source: SourceId(source),
        index,
    };
    odometry.forget_keyframes_before(3);
    assert!(odometry.keyframe(id(7, 2)).is_none());
    assert_eq!(odometry.keyframe(id(7, 3)).unwrap().id, id(7, 3));
    assert!(odometry.keyframe(id(7, made + 1)).is_none());
    assert!(odometry.keyframe(id(0, 3)).is_none());
    odometry.forget_keyframes_before(u64::MAX);
    assert_eq!(odometry.keyframes().len(), 0);
}

#[test]
fn a_reset_starts_at_the_pose_given_and_refuses_a_bad_one() {
    let mut drive = driven(ROOM, PlanarConfig::default());
    let last = drive.time;
    for (pose, error) in [
        ([f64::NAN, 0.0, 0.0], PlanarError::NonFinite),
        ([0.0, 0.0, f64::INFINITY], PlanarError::NonFinite),
        (
            [1e300, 0.0, 0.0],
            kornia_3d::registration::CorrelativeError::TooFar.into(),
        ),
    ] {
        assert_eq!(drive.odometry.reset(pose), Err(error));
    }
    let update = drive.step(STEP, STEP);
    assert!(is_right(&update, &drive), "a refused reset changes nothing");

    let pose = [10.0, -20.0, 3.0];
    drive.odometry.reset(pose).unwrap();
    let step = motion(STEP);
    let old = scan_of(ROOM, STILL, last);
    let result = drive.odometry.process(&old, &step);
    assert!(matches!(result, Err(PlanarError::OutOfOrder { .. })));
    let scan = scan_of(ROOM, STILL, last + 1.0);
    let update = drive.odometry.process(&scan, &step).unwrap();
    assert!(update.added, "the map starts again");
    assert!(error(update.pose, motion(pose).compose(&step).delta).0 < 1e-12);
}

/// xorshift64.
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    /// Mostly a plausible value within `±scale`, now and then a hostile one.
    fn value(&mut self, scale: f64) -> f64 {
        const HOSTILE: [f64; 9] = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            1e150,
            -1e9,
            -0.0,
        ];
        match self.below(60) {
            0 => HOSTILE[self.below(HOSTILE.len() as u64) as usize],
            _ => scale * (self.below(2001) as f64 / 1000.0 - 1.0),
        }
    }
}

/// Whatever comes in, there is a finite pose or a named error, and after a
/// reset the next good scan is tracked.
#[test]
fn hostile_inputs_never_panic_nor_stick() {
    let (mut refused, mut taken) = (0, 0);
    for seed in 1..=60 {
        let mut random = Random(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(seed));
        let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
        let mut time = 0.0;
        let mut index = 0;
        for _ in 0..40 {
            time += 0.1;
            let mut scan = match random.below(3) {
                0 => scan_of(ROOM, [0.2, 0.1, random.value(0.3).clamp(-1.0, 1.0)], time),
                _ => {
                    let n = random.below(40);
                    let points = (0..n).map(|_| [random.value(8.0), random.value(8.0)]);
                    PlanarScan::new(time, points.collect(), 0)
                }
            };
            scan.beam_count = [0, 1, BEAMS, usize::MAX][random.below(4) as usize];
            if random.below(12) == 0 {
                scan.time = random.value(time);
            }
            let prior = PlanarMotion {
                delta: std::array::from_fn(|_| random.value(0.3)),
                covariance: Mat3F64::from_cols_array(&std::array::from_fn(|_| random.value(0.01))),
            };
            if random.below(20) == 0 {
                let _ = odometry.reset(std::array::from_fn(|_| random.value(5.0)));
            }
            match odometry.process(&scan, &prior) {
                Ok(update) => {
                    taken += 1;
                    time = scan.time;
                    assert!(update.pose.iter().all(|v| v.is_finite()), "{update:?}");
                    assert_eq!(update.added, update.keyframe.is_some());
                    if let Some(id) = update.keyframe {
                        assert_eq!(id.index, index);
                        index += 1;
                    }
                }
                Err(_) => refused += 1,
            }
        }
        odometry.reset(STILL).unwrap();
        for i in 1..=2 {
            let scan = scan_of(ROOM, STILL, time + f64::from(i));
            let update = odometry.process(&scan, &PlanarMotion::IDENTITY).unwrap();
            assert_eq!(update.status, PlanarStatus::Tracked, "seed {seed}");
        }
    }
    assert!(refused > 100 && taken > 100, "{refused} {taken}");
}

/// Misses count in a row only: a scan that matches ends the count.
#[test]
fn a_match_starts_the_count_of_misses_again() {
    let mut drive = driven(ROOM, PlanarConfig::default());
    for _ in 0..4 {
        for _ in 0..2 {
            drive.truth = drive.truth.compose(&motion(STEP));
            drive.time += 0.1;
            let speck = PlanarScan::new(drive.time, vec![[0.01, 0.0]], BEAMS);
            let update = drive.odometry.process(&speck, &motion(STEP)).unwrap();
            assert_eq!(update.status, PlanarStatus::HoldingPrior);
        }
        let update = drive.step(STEP, STEP);
        assert_eq!(update.status, PlanarStatus::Tracked);
    }
}
