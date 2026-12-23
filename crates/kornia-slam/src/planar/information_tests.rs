use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

use super::information::with_cell_rounding;
use super::tests::{ROOM, motion as exact, scan_of};
use super::world::{Normal, World, motion, steps_along};
use super::*;
use crate::graph::{EdgeFit, EdgeKernel, Manifold, PoseGraph};

/// Range noise, metres.
const NOISE: f64 = 0.01;
const STILL: [f64; 3] = [0.0; 3];

/// The edges of a drive through `world`, each in a graph whose keyframes stand
/// where the base truly was. `drive` holds the true steps.
fn edges_at_the_truth(world: &World, drive: &[[f64; 3]], seed: u64) -> Vec<EdgeFit> {
    let mut noise = Normal(seed);
    let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
    let mut graph = PoseGraph::new(Manifold::Planar).unwrap();
    let mut truth = PlanarMotion::IDENTITY;
    let mut fits = Vec::new();
    for (i, step) in std::iter::once(&STILL).chain(drive).enumerate() {
        truth = truth.compose(&exact(*step));
        let scan = world.scan(truth.delta, 0.1 * i as f64, NOISE, &mut noise);
        let mut slip = |v: f64| v * (1.0 + 0.02 * noise.next());
        let wheels = motion([slip(step[0]), 0.0, slip(step[2])], 2e-3, 2e-3);
        let update = odometry.process(&scan, &wheels).unwrap();
        assert_eq!(update.status, PlanarStatus::Tracked);
        let front_end = odometry.front_end_update(&update);
        let Some(keyframe) = front_end.keyframe else {
            continue;
        };
        graph.add_keyframe(keyframe.id, truth.delta_pose()).unwrap();
        if let Some(edge) = front_end.edge {
            let id = graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
            fits.push(graph.edge_fit(id).unwrap());
        }
    }
    fits
}

/// The error of an edge must be as large as its information says: one squared
/// standard deviation for each of the three directions.
#[test]
fn the_information_of_an_edge_matches_its_error() {
    let world = World::default()
        .with_box([-2.0, -2.5], [5.0, 2.5])
        .with_box([3.0, 0.8], [3.7, 1.9])
        .with_box([1.8, -2.5], [2.7, -1.7])
        .with_box([-1.9, 1.7], [-1.3, 2.5]);
    let corners = [
        [0.0, 0.0],
        [2.0, -0.5],
        [2.3, 0.3],
        [0.5, 1.2],
        [-1.0, 0.0],
        [0.0, 0.0],
    ];
    let drive = steps_along(&corners, 0.07, 0.07);
    let fits: Vec<EdgeFit> = (1..=4)
        .flat_map(|seed| edges_at_the_truth(&world, &drive, seed))
        .collect();
    assert!(fits.iter().all(|fit| fit.rank == 3));
    let mean = fits.iter().map(|fit| fit.squared_error).sum::<f64>() / fits.len() as f64;
    assert!(
        fits.len() > 200 && (2.0..4.0).contains(&mean),
        "{mean} over {} edges",
        fits.len()
    );
}

/// The walls of a corridor say nothing of the way along it.
#[test]
fn an_edge_along_a_corridor_leaves_the_way_open() {
    let corridor = World::default()
        .with_wall([-1e3, -1.0], [1e3, -1.0])
        .with_wall([1e3, 1.0], [-1e3, 1.0]);
    let fits = edges_at_the_truth(&corridor, &[[0.07, 0.0, 0.0]; 100], 1);
    assert!(
        fits.len() > 30 && fits.iter().all(|fit| fit.rank == 2),
        "{fits:?}"
    );
}

/// The prior starts the match and must not count in its information.
#[test]
fn the_information_does_not_depend_on_the_prior() {
    let truth = [0.3, 0.0, 0.1];
    let run = |variance: f64, off: f64| {
        let mut odometry = PlanarOdometry::new(PlanarConfig::default()).unwrap();
        let first = scan_of(ROOM, STILL, 0.0);
        odometry.process(&first, &PlanarMotion::IDENTITY).unwrap();
        let mut prior = exact([truth[0] + off, truth[1], truth[2]]);
        prior.covariance = Mat3F64::from_diagonal(Vec3F64::new(variance, variance, variance));
        let update = odometry
            .process(&scan_of(ROOM, truth, 1.0), &prior)
            .unwrap();
        update.information.unwrap().to_cols_array()
    };
    let expected = run(0.0, 0.0);
    let scale = expected[8].max(expected[0]);
    for (variance, off) in [(1e-6, 0.03), (1e-2, 0.03), (1e6, -0.03)] {
        for (a, b) in run(variance, off).into_iter().zip(expected) {
            assert!((a - b).abs() < 0.02 * scale, "{variance} {off}: {a} {b}");
        }
    }
}

/// Points without end know a position no better than the rounding of a cell,
/// and an open direction stays open.
#[test]
fn the_rounding_of_a_cell_bounds_the_information() {
    let known = Mat3F64::from_diagonal(Vec3F64::new(1e12, 0.0, 1e12));
    let [x, _, _, _, y, _, _, _, yaw] = with_cell_rounding(&known, 0.01).to_cols_array();
    let bound = 12.0 / 0.01f64.powi(2);
    assert!((x / bound - 1.0).abs() < 1e-3, "{x} {bound}");
    assert_eq!(y, 0.0);
    assert!((yaw / 1e12 - 1.0).abs() < 1e-9);
}
