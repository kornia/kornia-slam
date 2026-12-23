use kornia_3d::registration::CorrelativeError;
use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

use super::*;

pub(super) const BEAMS: usize = 360;
const MAX_RANGE: f64 = 12.0;

/// Axis-aligned walls around the origin: `x` in `[-4, 6]`, `y` in `[-3, 5]`.
pub(super) const ROOM: [[f64; 2]; 2] = [[-4.0, 6.0], [-3.0, 5.0]];
/// Two walls 2 m apart, their ends out of range.
pub(super) const CORRIDOR: [[f64; 2]; 2] = [[-1e3, 1e3], [-1.0, 1.0]];

/// Scan of `walls` by a laser at `(x, y, yaw)`.
pub(super) fn scan_of(walls: [[f64; 2]; 2], [x, y, yaw]: [f64; 3], time: f64) -> PlanarScan {
    let hit =
        |[lo, hi]: [f64; 2], at: f64, d: f64| (if d > 0.0 { hi - at } else { at - lo }) / d.abs();
    let points = (0..BEAMS)
        .filter_map(|i| {
            let beam = (i as f64 - 180.0).to_radians();
            let (dy, dx) = (yaw + beam).sin_cos();
            let range = hit(walls[0], x, dx).min(hit(walls[1], y, dy));
            (range < MAX_RANGE).then(|| [range * beam.cos(), range * beam.sin()])
        })
        .collect();
    PlanarScan {
        time,
        points,
        beam_count: BEAMS,
    }
}

pub(super) fn motion(delta: [f64; 3]) -> PlanarMotion {
    PlanarMotion {
        delta,
        covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-6, 1e-6, 1e-6)),
    }
}

/// Distance (m) and turn (rad) between two poses.
pub(super) fn error(a: [f64; 3], b: [f64; 3]) -> (f64, f64) {
    let turn = a[2] - b[2];
    (
        (a[0] - b[0]).hypot(a[1] - b[1]),
        turn.sin().atan2(turn.cos()).abs(),
    )
}

pub(super) struct Drive {
    pub odometry: PlanarOdometry,
    pub walls: [[f64; 2]; 2],
    mount: PlanarMotion,
    pub truth: PlanarMotion,
    wheels: PlanarMotion,
    pub time: f64,
}

impl Drive {
    /// A base at the origin with the laser at `mount`, whose odometry is
    /// configured by `config`.
    pub fn new(walls: [[f64; 2]; 2], mount: [f64; 3], config: PlanarConfig) -> Self {
        Self {
            odometry: PlanarOdometry::new(config).unwrap(),
            walls,
            mount: motion(mount),
            truth: PlanarMotion::IDENTITY,
            wheels: PlanarMotion::IDENTITY,
            time: 0.0,
        }
    }

    /// Moves the base by `step`, which the wheels report as `reported`, and
    /// processes the scan taken there.
    pub fn step(&mut self, step: [f64; 3], reported: [f64; 3]) -> PlanarUpdate {
        let prior = motion(reported);
        self.truth = self.truth.compose(&motion(step));
        self.wheels = self.wheels.compose(&prior);
        self.time += 0.1;
        let laser = self.truth.compose(&self.mount).delta;
        let scan = scan_of(self.walls, laser, self.time);
        self.odometry.process(&scan, &prior).unwrap()
    }
}

/// Largest error of a lap of 1.25 m radius under 10 % slip in distance and
/// 8 % in turn.
fn slipping_lap(mount: [f64; 3], configured_mount: [f64; 3]) -> ((f64, f64), Drive) {
    let config = PlanarConfig {
        laser_mount: configured_mount,
        ..Default::default()
    };
    let mut drive = Drive::new(ROOM, mount, config);
    drive.step([0.0; 3], [0.0; 3]);
    let mut worst = (0.0f64, 0.0f64);
    for _ in 0..157 {
        let update = drive.step([0.05, 0.0, 0.04], [1.1 * 0.05, 0.0, 1.08 * 0.04]);
        let (distance, turn) = error(update.pose, drive.truth.delta);
        worst = (worst.0.max(distance), worst.1.max(turn));
    }
    (worst, drive)
}

#[test]
fn tracks_a_room_with_slipping_wheels() {
    let ((distance, turn), drive) = slipping_lap([0.0; 3], [0.0; 3]);
    assert!(distance < 0.03, "{distance} m");
    assert!(turn < 1f64.to_radians(), "{} deg", turn.to_degrees());
    let (_, wheel_turn) = error(drive.wheels.delta, drive.truth.delta);
    assert!(wheel_turn > 20f64.to_radians());
}

#[test]
fn a_displaced_laser_still_gives_the_base_pose() {
    let mount = [0.335, -0.1, 0.6];
    let ((distance, turn), _) = slipping_lap(mount, mount);
    assert!(distance < 0.03, "{distance} m");
    assert!(turn < 1f64.to_radians(), "{} deg", turn.to_degrees());

    let ((ignored, _), _) = slipping_lap(mount, [0.0; 3]);
    assert!(ignored > 0.3, "{ignored} m with the mount left out");
}

#[test]
fn only_scans_past_the_travel_gate_are_added() {
    let mut drive = Drive::new(ROOM, [0.0; 3], PlanarConfig::default());
    let added: Vec<bool> = (0..9)
        .map(|i| {
            let step = [if i == 0 { 0.0 } else { 0.06 }, 0.0, 0.0];
            let update = drive.step(step, step);
            assert_eq!(update.status, PlanarStatus::Tracked);
            assert_eq!(update.gate_open, update.added);
            update.added
        })
        .collect();
    assert_eq!(
        added,
        [true, false, false, false, true, false, false, false, true]
    );
}

#[test]
fn holds_the_prior_on_an_empty_scan() {
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    let empty = |time| PlanarScan {
        time,
        beam_count: BEAMS,
        ..Default::default()
    };
    let (first, second) = (motion([0.1, 0.0, 0.2]), motion([0.3, 0.0, 0.1]));

    // No map yet, then a map started where the prior leads.
    let update = odometry.process(&empty(0.0), &first).unwrap();
    assert_eq!(update.status, PlanarStatus::HoldingPrior);
    assert!(!update.added);
    let there = first.compose(&second);
    let update = odometry
        .process(&scan_of(ROOM, there.delta, 0.1), &second)
        .unwrap();
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(update.added);
    assert!(error(update.pose, there.delta).0 < 1e-12);

    let update = odometry.process(&empty(0.2), &second).unwrap();
    let expected = there.compose(&second);
    assert_eq!(update.status, PlanarStatus::HoldingPrior);
    assert_eq!((update.response, update.added), (None, false));
    assert!(error(update.pose, expected.delta).0 < 1e-12);
    let spread = update.covariance - expected.covariance;
    assert!(spread.to_cols_array().iter().all(|v| v.abs() < 1e-15));
}

/// Returns at one range all around, where the map has nothing: no candidate
/// pose explains them.
#[test]
fn holds_the_prior_on_a_featureless_scan_and_recovers() {
    let featureless = |time| PlanarScan {
        time,
        points: (0..BEAMS)
            .map(|i| (i as f64).to_radians().sin_cos())
            .map(|(s, c)| [1.2 * c, 1.2 * s])
            .collect(),
        beam_count: BEAMS,
    };
    let step = motion([0.3, 0.0, 0.1]);
    let run = |config| {
        let mut odometry = PlanarOdometry::new(config).unwrap();
        odometry
            .process(&scan_of(ROOM, [0.0; 3], 0.0), &PlanarMotion::IDENTITY)
            .unwrap();
        let update = odometry.process(&featureless(0.1), &step).unwrap();
        (odometry, update)
    };

    let (mut odometry, held) = run(PlanarConfig::default());
    assert_eq!(held.status, PlanarStatus::HoldingPrior);
    assert!(held.gate_open && !held.added);
    assert!(error(held.pose, step.delta).0 < 1e-12);

    let truth = step.compose(&step).delta;
    let update = odometry.process(&scan_of(ROOM, truth, 0.2), &step).unwrap();
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(update.added);
    assert!(error(update.pose, truth).0 < 0.02);

    let (_, forced) = run(PlanarConfig {
        hold_weak_matches: false,
        ..Default::default()
    });
    assert!(forced.added, "every match is taken with the check off");
}

/// A scan of scattered clutter with ranges from 0.4 to 1 m, a different one
/// for each `seed`.
fn clutter(seed: usize, time: f64) -> PlanarScan {
    let points = (0..BEAMS)
        .map(|i| {
            let range = 0.4 + 0.6 * ((i * i * 31 + seed * i * 17) % 101) as f64 / 101.0;
            let (s, c) = (i as f64).to_radians().sin_cos();
            [range * c, range * s]
        })
        .collect();
    PlanarScan {
        time,
        points,
        beam_count: BEAMS,
    }
}

/// Some beams land on the map of another place by chance, so a response above
/// the matcher's band is not enough.
#[test]
fn holds_the_prior_on_a_chance_match() {
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    odometry
        .process(&clutter(1, 0.0), &PlanarMotion::IDENTITY)
        .unwrap();
    let step = motion([0.3, 0.0, 0.1]);
    let update = odometry.process(&clutter(2, 0.1), &step).unwrap();
    assert!(update.response.unwrap() > 0.1, "{update:?}");
    assert_eq!(update.status, PlanarStatus::HoldingPrior);
    assert!(!update.added);
    assert!(error(update.pose, step.delta).0 < 1e-12);
}

/// A scan keeps matching when three quarters of its beams are blocked, and
/// when more than half of them see something the map does not have.
#[test]
fn tracks_through_a_blocked_and_a_mostly_new_view() {
    let step = motion([0.3, 0.0, 0.1]);
    let truth = [0.33, 0.02, 0.13];
    let mut blocked = scan_of(ROOM, truth, 0.1);
    blocked.points.truncate(BEAMS / 4);
    let mut mostly_new = scan_of(ROOM, truth, 0.1);
    for p in &mut mostly_new.points[..BEAMS * 11 / 20] {
        let scale = 1.2 / p[0].hypot(p[1]);
        *p = p.map(|v| v * scale);
    }
    for scan in [blocked, mostly_new] {
        let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
        odometry
            .process(&scan_of(ROOM, [0.0; 3], 0.0), &PlanarMotion::IDENTITY)
            .unwrap();
        let update = odometry.process(&scan, &step).unwrap();
        assert_eq!(update.status, PlanarStatus::Tracked, "{update:?}");
        assert!(error(update.pose, truth).0 < 0.02, "{update:?}");
        // Out of all beams, returned or not.
        let returned = scan.points.len() as f64 / BEAMS as f64;
        assert!(update.response.unwrap() <= returned, "{update:?}");
    }
}

/// Nothing marks the position along a corridor: the prior sets it and the
/// covariance says so, while the walls still correct the rest.
#[test]
fn a_corridor_constrains_all_but_the_way_along_it() {
    let mut drive = Drive::new(CORRIDOR, [0.0; 3], PlanarConfig::default());
    drive.step([0.0; 3], [0.0; 3]);
    let mut update = None;
    for _ in 0..40 {
        update = Some(drive.step([0.05, 0.0, 0.0], [0.05, 0.0, 0.01]));
    }
    let update = update.unwrap();
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!((update.pose[0] - drive.truth.delta[0]).abs() < 0.1);
    assert!(update.pose[1].abs() < 0.03);
    assert!(update.pose[2].abs() < 1f64.to_radians());
    assert!(drive.wheels.delta[2] > 20f64.to_radians());
    assert!(update.covariance.x_axis.x > 10.0 * update.covariance.y_axis.y);
}

/// The returns of one scan lie between those of the last: along the walls a
/// shift that puts them on each other matches better, and means nothing.
#[test]
fn a_turn_in_a_bare_corridor_moves_nothing() {
    let mut drive = Drive::new(CORRIDOR, [0.0; 3], PlanarConfig::default());
    for _ in 0..12 {
        let turn = [0.0, 0.0, 0.204];
        let update = drive.step(turn, turn);
        assert!(update.added);
        let (distance, _) = error(update.pose, drive.truth.delta);
        assert!(distance < 0.005, "{distance} m");
    }
}

#[test]
fn rejects_an_invalid_config() {
    type Change = fn(&mut PlanarConfig);
    let invalid: [(&str, Change); 5] = [
        ("laser_mount", |c| c.laser_mount[1] = f64::NAN),
        ("min_travel", |c| c.min_travel = -0.1),
        ("min_turn", |c| c.min_turn = f64::INFINITY),
        ("buffer_scans", |c| c.buffer_scans = 0),
        ("buffer_length", |c| c.buffer_length = f64::NAN),
    ];
    for (name, change) in invalid {
        let mut config = PlanarConfig::default();
        change(&mut config);
        let result = PlanarOdometry::new(config).map(|_| ());
        assert_eq!(result, Err(PlanarError::InvalidConfig(name)));
    }

    let by_matcher: [Change; 5] = [
        |c| c.resolution = 0.0,
        |c| c.sigma = -1.0,
        |c| c.matcher.linear_window = 1e6,
        |c| c.matcher.angle_variance = 0.0,
        |c| c.between_matcher.fine_angle_step = 0.0,
    ];
    for change in by_matcher {
        let mut config = PlanarConfig::default();
        change(&mut config);
        let result = PlanarOdometry::new(config).map(|_| ());
        assert!(matches!(result, Err(PlanarError::Matcher(_))), "{result:?}");
    }
}

#[test]
fn a_rejected_scan_changes_nothing() {
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    let still = PlanarMotion::IDENTITY;
    let start = scan_of(ROOM, [0.0; 3], 1.0);
    odometry.process(&start, &still).unwrap();

    let step = motion([0.1, 0.0, 0.0]);
    let mut broken = scan_of(ROOM, step.delta, 1.1);
    broken.points[3][0] = f64::NAN;
    assert_eq!(
        odometry.process(&broken, &step),
        Err(PlanarError::NonFinite)
    );
    broken.points[3][0] = 1e300;
    assert_eq!(
        odometry.process(&broken, &step),
        Err(PlanarError::Matcher(CorrelativeError::TooFar))
    );
    assert_eq!(
        odometry.process(&start, &step),
        Err(PlanarError::OutOfOrder {
            time: 1.0,
            last: 1.0
        })
    );

    let update = odometry
        .process(&scan_of(ROOM, step.delta, 1.1), &step)
        .unwrap();
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(!update.gate_open, "the prior of a rejected scan was kept");
    assert!(error(update.pose, step.delta).0 < 0.02);
}

/// One return that no grid can hold together with the room: in the map it
/// would make every later match fail.
#[test]
fn a_scan_too_wide_for_the_grid_stays_out_of_the_map() {
    let with_far_return = |pose, time, range: f64| {
        let mut scan = scan_of(ROOM, pose, time);
        let p = &mut scan.points[225];
        *p = p.map(|v| v * range / p[0].hypot(p[1]));
        scan
    };
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    let still = PlanarMotion::IDENTITY;
    let step = motion([0.3, 0.0, 0.1]);
    for range in [1e300, 1e3] {
        let first = with_far_return([0.0; 3], 0.0, range);
        assert!(odometry.process(&first, &still).is_err(), "{range} m");
    }
    odometry
        .process(&scan_of(ROOM, [0.0; 3], 0.0), &still)
        .unwrap();
    let wide = with_far_return(step.delta, 0.1, 1e3);
    let result = odometry.process(&wide, &step);
    let too_large = matches!(
        result,
        Err(PlanarError::Matcher(CorrelativeError::GridTooLarge(_)))
    );
    assert!(too_large, "{result:?}");
    let update = odometry
        .process(&scan_of(ROOM, step.delta, 0.2), &step)
        .unwrap();
    assert!(update.added);
    assert!(error(update.pose, step.delta).0 < 0.02);
}

/// The base turns on the spot: the angle opens the gate, or the way the laser
/// goes around the base.
#[test]
fn a_turn_on_the_spot_opens_the_gate() {
    let turn = [0.0, 0.0, 0.2];
    let without_turn_gate = |mount| PlanarConfig {
        laser_mount: mount,
        min_turn: 10.0,
        ..Default::default()
    };
    let ahead = [1.5, 0.0, 0.0];
    for (mount, config, opens) in [
        ([0.0; 3], PlanarConfig::default(), true),
        ([0.0; 3], without_turn_gate([0.0; 3]), false),
        (ahead, without_turn_gate(ahead), true),
    ] {
        let mut drive = Drive::new(ROOM, mount, config);
        drive.step([0.0; 3], [0.0; 3]);
        assert_eq!(drive.step(turn, turn).gate_open, opens, "{mount:?}");
    }
}

/// The first scan sees one half of the room, the second the other. A third
/// one of the first half matches only while the first is still in the map.
#[test]
fn old_scans_leave_the_map() {
    let run = |buffer_scans, buffer_length| {
        let mut odometry = PlanarOdometry::new(PlanarConfig {
            min_travel: 0.0,
            hold_weak_matches: false,
            buffer_scans,
            buffer_length,
            ..Default::default()
        })
        .unwrap();
        let step = motion([0.1, 0.0, 0.0]);
        let mut pose = PlanarMotion::IDENTITY;
        let mut response = 0.0;
        for (i, half) in [0..BEAMS / 2, BEAMS / 2..BEAMS, 0..BEAMS / 2]
            .into_iter()
            .enumerate()
        {
            let mut scan = scan_of(ROOM, pose.delta, i as f64);
            scan.points = scan.points[half].to_vec();
            let prior = if i == 0 { PlanarMotion::IDENTITY } else { step };
            let update = odometry.process(&scan, &prior).unwrap();
            assert!(update.added);
            response = update.response.unwrap_or(0.0);
            pose = pose.compose(&step);
        }
        response
    };
    let kept = run(70, 20.0);
    assert!(kept > 0.3, "{kept}");
    for (scans, length) in [(1, 20.0), (70, 0.05)] {
        let dropped = run(scans, length);
        assert!(dropped < 0.1, "{scans} scans, {length} m: {dropped}");
    }
}
