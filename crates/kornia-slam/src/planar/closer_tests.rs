use std::sync::Arc;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Mat6F64, Vec3F64, Vec6F64};
use kornia_sensors::wheel::PlanarMotion;

use super::information::{planar_of, planar_part, squared_error};
use super::world::{Normal, World, motion, steps_along};
use super::*;
use crate::fusion::{Keyframe, KeyframeId, SourceId};

const MOUNT: [f64; 3] = [0.2, -0.05, 0.3];

fn at(pose: [f64; 3]) -> Pose3d {
    motion(pose, 0.0, 0.0).delta_pose()
}

/// A room with a few things in it that make every place in it another one.
fn room(x: f64) -> World {
    World::default()
        .with_box([x - 3.0, -2.0], [x + 3.0, 3.0])
        .with_box([x + 1.5, 1.0], [x + 2.2, 1.8])
        .with_box([x - 2.0, -2.0], [x - 1.2, -1.4])
        .with_box([x - 3.0, 1.0], [x - 2.7, 2.2])
}

/// Keyframes along a line through each of `rooms`, then a drive elsewhere, long
/// enough for the closer to look back.
struct Visit {
    keyframes: Vec<Keyframe<Arc<PlanarScan>>>,
    noise: Normal,
    world: World,
}

impl Visit {
    fn new(world: World) -> Self {
        Self {
            keyframes: Vec::new(),
            noise: Normal(3),
            world,
        }
    }

    fn keyframe(&mut self, pose: [f64; 3]) -> Keyframe<Arc<PlanarScan>> {
        let index = self.keyframes.len();
        let laser = planar_of(&at(pose).compose(&at(MOUNT)));
        let scan = self.world.scan(laser, index as f64, 0.01, &mut self.noise);
        let id = KeyframeId {
            source: SourceId(0),
            index: index as u64,
        };
        Keyframe::new(id, scan.time, at(pose), Arc::new(scan))
    }

    fn pass(&mut self, x: f64) {
        for i in 0..11 {
            let keyframe = self.keyframe([x - 1.0 + 0.2 * f64::from(i), 0.0, 0.0]);
            self.keyframes.push(keyframe);
        }
    }

    /// Scans a robot without a view, far away.
    fn detour(&mut self) {
        let id = KeyframeId {
            source: SourceId(0),
            index: self.keyframes.len() as u64,
        };
        let blind = Arc::new(PlanarScan::new(id.index as f64, Vec::new(), 360));
        let far = at([1000.0, 0.0, 0.0]);
        self.keyframes
            .push(Keyframe::new(id, id.index as f64, far, blind));
    }

    /// The search for the scan taken at `truth` by a robot that thinks it is at
    /// `pose`, with this standard deviation on each axis.
    fn search(&mut self, truth: [f64; 3], pose: [f64; 3], sigma: [f64; 2]) -> LoopSearch {
        let current = self.keyframe(truth);
        self.search_for(&current, pose, sigma)
    }

    fn search_for(
        &self,
        current: &Keyframe<Arc<PlanarScan>>,
        pose: [f64; 3],
        sigma: [f64; 2],
    ) -> LoopSearch {
        let [m, r] = sigma;
        self.search_with(LoopConfig::new(MOUNT), current, pose, [m, m, r], 0)
    }

    /// With a standard deviation ahead, to the left and of the yaw, where the
    /// front end holds the last `held` keyframes.
    fn search_with(
        &self,
        config: LoopConfig,
        current: &Keyframe<Arc<PlanarScan>>,
        pose: [f64; 3],
        sigma: [f64; 3],
        held: usize,
    ) -> LoopSearch {
        let [x, y, r] = sigma.map(|v| v * v);
        let uncertainty = Mat6F64::from_diagonal(&Vec6F64::new(x, y, 0.0, 0.0, 0.0, r));
        let old: Vec<LoopView> = self
            .keyframes
            .iter()
            .map(|keyframe| LoopView {
                keyframe,
                pose: keyframe.pose,
                uncertainty: Some(uncertainty),
            })
            .collect();
        LoopCloser::new(config, 0.01, 0.03)
            .unwrap()
            .search(current, at(pose), &old, old.len() - held)
            .unwrap()
    }
}

fn refusal(search: LoopSearch) -> LoopRefusal {
    match search {
        LoopSearch::Refused(reason) => reason,
        LoopSearch::Closed(found) => panic!("closed: {found:?}"),
    }
}

#[test]
fn a_known_room_is_found_from_a_wrong_pose() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    let truth = [0.3, 0.4, 1.9];
    let thought = [0.9, -0.3, 1.6];
    let LoopSearch::Closed(found) = visit.search(truth, thought, [0.4, 0.15]) else {
        panic!("not found");
    };
    let from = visit.keyframes[found.edge.from.index as usize].pose;
    let off = at(truth)
        .inverse()
        .compose(&from.compose(&found.edge.relative));
    let [x, y, yaw] = planar_of(&off);
    assert!(x.hypot(y) < 0.01 && yaw.abs() < 0.005, "{x} {y} {yaw}");

    // As sure of the wrong pose as the scans are of theirs.
    let refused = refusal(visit.search(truth, [0.4, 0.4, 1.9], [0.01, 0.01]));
    assert!(
        matches!(refused, LoopRefusal::Inconsistent(e) if e > 50.0),
        "{refused:?}"
    );
    let refused = refusal(visit.search(truth, thought, [2.0, 0.15]));
    assert_eq!(refused, LoopRefusal::TooUncertain);
}

/// Two rooms alike, and a robot that may be in either.
#[test]
fn a_second_room_like_it_makes_a_match_ambiguous() {
    let mut world = room(0.0);
    world.0.extend(room(6.0).0);
    let mut visit = Visit::new(world);
    visit.pass(0.0);
    visit.detour();
    visit.pass(6.0);
    visit.detour();
    let sigma = [1.3, 0.05];
    let refused = refusal(visit.search([0.3, 0.4, 0.2], [2.9, 0.4, 0.2], sigma));
    assert_eq!(refused, LoopRefusal::Ambiguous);
}

#[test]
fn another_room_is_refused() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    visit.world = World::default()
        .with_box([-1.4, -1.0], [2.4, 1.1])
        .with_box([0.9, 0.3], [1.5, 1.1]);
    let refused = refusal(visit.search([0.3, 0.0, 0.2], [0.3, 0.0, 0.2], [0.1, 0.05]));
    assert!(
        matches!(
            refused,
            LoopRefusal::LowResponse(_) | LoopRefusal::OnBorder | LoopRefusal::Ambiguous
        ),
        "{refused:?}"
    );
}

#[test]
fn scans_that_the_front_end_holds_close_no_loop() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    let all = visit.keyframes.len();
    let truth = [0.3, 0.4, 0.2];
    let (current, sigma) = (visit.keyframe(truth), [0.02; 3]);
    let search = |held| visit.search_with(LoopConfig::new(MOUNT), &current, truth, sigma, held);
    assert_eq!(refusal(search(all)), LoopRefusal::NoCandidate);
    let LoopSearch::Closed(found) = search(all - 3) else {
        panic!("not found");
    };
    assert!(found.edge.from.index < 3, "{found:?}");
}

/// However many returns fit, a loop is no better than the scan as a whole.
#[test]
fn a_loop_is_no_better_than_the_scan() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    let truth = [0.3, 0.4, 0.2];
    let current = visit.keyframe(truth);
    let sigmas = |scan_error| {
        let config = LoopConfig {
            scan_error,
            ..LoopConfig::new(MOUNT)
        };
        let found = visit.search_with(config, &current, truth, [0.02; 3], 0);
        let LoopSearch::Closed(found) = found else {
            panic!("{found:?}");
        };
        // The laser is off the base: a turn of it moves the base too.
        let covariance = planar_part(&found.edge.information).inverse();
        [covariance.x_axis.x.sqrt(), covariance.z_axis.z.sqrt()]
    };
    let ([far, turned], bare) = (sigmas([0.01, 0.005]), sigmas([0.0; 2]));
    assert!(bare[0] < 0.006 && bare[1] < 0.003, "{bare:?}");
    assert!((0.01..0.013).contains(&far), "{far}");
    assert!((0.005..0.006).contains(&turned), "{turned}");
}

/// A pose far from every keyframe is searched for by what it may be off by, and
/// on walls that only the old laser saw from the inside.
#[test]
fn the_search_reaches_as_far_as_the_pose_may_be_off() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    let config = LoopConfig {
        max_distance: 0.2,
        ..LoopConfig::new(MOUNT)
    };
    let current = visit.keyframe([2.3, 0.4, 1.9]);
    let outside = [3.4, 0.4, 1.9];
    let found = visit.search_with(config, &current, outside, [0.8, 0.8, 0.05], 0);
    assert!(matches!(found, LoopSearch::Closed(_)), "{found:?}");
    let sure = visit.search_with(config, &current, outside, [0.01; 3], 0);
    assert_eq!(refusal(sure), LoopRefusal::NoCandidate);
}

/// The best place inside the search is then only the one nearest to the right
/// one, whether the search is that of the last metres or of the scan alone.
#[test]
fn a_place_just_past_the_search_closes_no_loop() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    let far = visit.search([0.3, 0.4, 0.2], [0.68, 0.4, 0.2], [0.1, 0.05]);
    assert_eq!(refusal(far), LoopRefusal::OnBorder);

    // The base was pushed since the last keyframe: the scans before fit where
    // they are, the last one does not.
    visit.pass(0.0);
    let pushed = visit.keyframe([1.2, 0.0, 0.0]);
    let config = LoopConfig::new(MOUNT);
    let search = visit.search_with(config, &pushed, [1.03, 0.0, 0.0], [0.1, 0.1, 0.05], 11);
    assert_eq!(refusal(search), LoopRefusal::OnBorder);
}

/// Two walls that meet in a corner, and a pose behind both.
#[test]
fn a_pose_behind_the_walls_still_finds_them() {
    let corner = World::default()
        .with_wall([-3.0, 1.5], [1.8, 1.5])
        .with_wall([1.8, -3.0], [1.8, 1.5]);
    let mut visit = Visit::new(corner);
    visit.pass(0.0);
    visit.detour();
    let found = visit.search([0.3, 0.1, 0.2], [2.4, 2.3, 0.1], [1.3, 0.1]);
    assert!(matches!(found, LoopSearch::Closed(_)), "{found:?}");
}

/// The pose is sure to the side and not ahead, on the axes of a robot that is
/// also wrong about its heading.
#[test]
fn an_error_is_judged_on_the_axes_of_the_robot() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    let truth = [0.3, 0.4, 0.9];
    let current = visit.keyframe(truth);
    let search = |ahead: f64, left: f64| {
        let turned = at([truth[0], truth[1], truth[2] + 0.35]);
        let pose = planar_of(&turned.compose(&at([ahead, left, 0.0])));
        visit.search_with(LoopConfig::new(MOUNT), &current, pose, [0.3, 0.02, 0.15], 0)
    };
    assert!(matches!(search(0.4, 0.0), LoopSearch::Closed(_)));
    let aside = refusal(search(0.0, 0.4));
    assert!(matches!(aside, LoopRefusal::Inconsistent(_)), "{aside:?}");
}

/// A second visit to one place is not a second place.
#[test]
fn two_passes_over_one_place_are_not_ambiguous() {
    let mut visit = Visit::new(room(0.0));
    for _ in 0..2 {
        visit.pass(0.0);
        (0..=LoopConfig::default().neighbours).for_each(|_| visit.detour());
    }
    let found = visit.search([0.3, 0.4, 1.9], [0.9, -0.3, 1.6], [0.4, 0.15]);
    assert!(matches!(found, LoopSearch::Closed(_)), "{found:?}");
}

/// The last metres know the place, but the scan itself sees two metres of one
/// wall, or two walls that are parallel: then the way along them is open, on the
/// axes of the base however it stands.
#[test]
fn a_loop_holds_only_what_the_scan_itself_fixes() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    visit.pass(0.0);
    let truth = [1.1, 0.0, std::f64::consts::FRAC_PI_2];
    let whole = visit.keyframe(truth);
    let laser = at(truth).compose(&at(MOUNT));
    let search = |keep: fn(f64, f64) -> bool| {
        let mut points = whole.data.points.clone();
        points.retain(|&[x, y]| {
            let [x, y, _] = planar_of(&laser.compose(&at([x, y, 0.0])));
            keep(x, y)
        });
        assert!(points.len() > 30);
        let beams = points.len();
        let mut current = whole.clone();
        current.data = Arc::new(PlanarScan::new(whole.time, points, beams));
        visit.search_with(LoopConfig::new(MOUNT), &current, truth, [0.02; 3], 11)
    };
    let short = search(|x, y| x.abs() < 1.0 && y > 2.9);
    assert_eq!(refusal(short), LoopRefusal::NotFixed);
    let both = search(|x, y| x.abs() < 2.9 && (y > 2.9 || y < -1.9));
    let LoopSearch::Closed(found) = both else {
        panic!("{both:?}");
    };
    let information = planar_part(&found.edge.information);
    let (x, y) = (information.x_axis.x, information.y_axis.y);
    assert!(x > 1e4 && y < 1e-2 * x, "{information:?}");
}

/// The scan sees two parallel walls, each a row of separate returns. Its place
/// along them is the one that the last metres know, not where returns lie on
/// returns.
#[test]
fn a_loop_keeps_the_place_of_the_last_metres_along_a_wall() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    visit.pass(0.0);
    let config = LoopConfig {
        neighbours: 1,
        ..LoopConfig::new(MOUNT)
    };
    let mut worst = 0f64;
    for i in 0..10 {
        let truth = [0.9 + 0.013 * f64::from(i), 0.0, std::f64::consts::FRAC_PI_2];
        let mut current = visit.keyframe(truth);
        let laser = at(truth).compose(&at(MOUNT));
        let mut points = current.data.points.clone();
        points.retain(|&[x, y]| {
            let [x, y, _] = planar_of(&laser.compose(&at([x, y, 0.0])));
            x.abs() < 2.9 && (y > 2.9 || y < -1.9)
        });
        let beams = points.len();
        current.data = Arc::new(PlanarScan::new(current.time, points, beams));
        let search = visit.search_with(config, &current, truth, [0.02; 3], 11);
        let LoopSearch::Closed(found) = search else {
            panic!("{search:?}");
        };
        let from = visit.keyframes[found.edge.from.index as usize].pose;
        let place = planar_of(&from.compose(&found.edge.relative));
        worst = worst.max((place[0] - truth[0]).abs());
    }
    assert!(worst < 0.03, "{worst}");
}

/// Every place along a bare corridor is as good.
#[test]
fn a_bare_corridor_closes_no_loop_with_an_uncertain_pose() {
    let mut visit = Visit::new(World::default().with_box([-50.0, -1.0], [50.0, 1.0]));
    visit.pass(0.0);
    visit.detour();
    let refused = refusal(visit.search([0.3, 0.0, 0.1], [0.3, 0.0, 0.1], [0.3, 0.05]));
    assert!(
        matches!(refused, LoopRefusal::Ambiguous | LoopRefusal::OnBorder),
        "{refused:?}"
    );
}

/// The information of the edges says how far they are from the truth, and
/// nothing about the way along a corridor.
#[test]
fn edges_are_as_good_as_they_say() {
    let run = |world: World, corners: &[[f64; 2]], seed| {
        let mut odometry = PlanarOdometry::new(PlanarConfig::new(MOUNT)).unwrap();
        let (mut noise, mut truth) = (Normal(seed), PlanarMotion::IDENTITY);
        let (mut time, mut last, mut out) = (0.0, at([0.0; 3]), Vec::new());
        for step in steps_along(corners, 0.05, 0.05) {
            time += 0.1;
            truth = truth.compose(&motion(step, 0.0, 0.0));
            let laser = planar_of(&truth.delta_pose().compose(&at(MOUNT)));
            let scan = world.scan(laser, time, 0.01, &mut noise);
            let wheels = motion([1.04 * step[0], 0.0, 1.04 * step[2]], 0.01, 0.01);
            let update = odometry.process(&scan, &wheels).unwrap();
            let update = odometry.front_end_update(&update);
            if update.keyframe.is_none() {
                continue;
            }
            let now = truth.delta_pose();
            if let Some(edge) = update.edge {
                let off = edge
                    .relative
                    .inverse()
                    .compose(&last.inverse().compose(&now));
                let information = planar_part(&edge.information);
                assert!((edge.information.trace() - trace(&information)).abs() < 1e-9);
                let error = Vec3F64::from_array(planar_of(&off));
                out.push((
                    information,
                    squared_error(error, &information, &Mat3F64::ZERO),
                ));
            }
            last = now;
        }
        out
    };
    let square = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.8],
        [-0.8, 0.8],
        [-0.8, 0.0],
        [0.5, 0.0],
    ];
    let squares: Vec<f64> = (1..=2)
        .flat_map(|seed| run(room(0.0), &square, seed))
        .map(|(_, squared)| squared / 3.0)
        .collect();
    assert!(squares.len() > 50);
    let mean = squares.iter().sum::<f64>() / squares.len() as f64;
    println!(
        "squared error per direction {mean:.2} over {} edges",
        squares.len()
    );
    // A sigma within half and twice the real one.
    assert!((0.25..4.0).contains(&mean), "{mean}");

    let corridor = World::default().with_box([-50.0, -1.0], [50.0, 1.0]);
    let edges = run(corridor, &[[0.0, 0.0], [3.0, 0.0]], 1);
    assert!(edges.len() > 5);
    for (information, _) in edges {
        let [_, _, _, _, yy, y_yaw, _, _, yaw] = information.to_cols_array();
        // What is left of x once y and yaw are free too: the axes of the base
        // are not quite those of the corridor.
        let along = information.determinant() / (yy * yaw - y_yaw * y_yaw);
        assert!(along.abs() < 1e-6 * yy, "{information:?}");
        assert!(yy > 1e4 && yaw > 1e4, "{information:?}");
    }
}

fn trace(m: &Mat3F64) -> f64 {
    m.x_axis.x + m.y_axis.y + m.z_axis.z
}

/// The second room lies on the map of another pass than the first: only the
/// look at the other passes can tell that the scan fits there too.
#[test]
fn a_like_room_on_another_pass_makes_a_match_ambiguous() {
    let mut world = room(0.0);
    world.0.extend(room(6.0).0);
    let mut visit = Visit::new(world);
    let apart = LoopConfig::default().neighbours + 1;
    visit.pass(0.0);
    (0..apart).for_each(|_| visit.detour());
    visit.pass(6.0);
    (0..apart).for_each(|_| visit.detour());
    let sigma = [1.3, 0.05];
    let refused = refusal(visit.search([0.3, 0.4, 0.2], [2.9, 0.4, 0.2], sigma));
    assert_eq!(refused, LoopRefusal::Ambiguous);
}

/// In the right place, but with too few returns, or with half of them off the
/// map: other things may look like that too.
#[test]
fn a_scan_that_hardly_lies_on_the_map_closes_no_loop() {
    let mut visit = Visit::new(room(0.0));
    visit.pass(0.0);
    visit.detour();
    let truth = [0.3, 0.4, 0.2];
    let whole = visit.keyframe(truth);
    let sigma = [0.02, 0.02];
    let found = visit.search_for(&whole, truth, sigma);
    assert!(matches!(found, LoopSearch::Closed(_)), "{found:?}");

    let mut few = whole.clone();
    let sparse = whole.data.points.iter().step_by(12).copied().collect();
    few.data = Arc::new(PlanarScan::new(whole.time, sparse, whole.data.beam_count));
    let mut cluttered = whole.clone();
    let mut points = whole.data.points.clone();
    for point in points.iter_mut().step_by(2) {
        *point = point.map(|v| 0.4 * v);
    }
    cluttered.data = Arc::new(PlanarScan::new(whole.time, points, whole.data.beam_count));
    for scan in [few, cluttered] {
        let refused = refusal(visit.search_for(&scan, truth, sigma));
        assert!(
            matches!(refused, LoopRefusal::LowResponse(_)),
            "{refused:?}"
        );
    }
}
