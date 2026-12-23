//! The public pose graph on simulated drives. A test binary of its own,
//! because one test sets faer's process-wide thread count.

use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::{Mat6F64, SO3F64, Vec3F64, Vec6F64};
use kornia_slam::fusion::{Edge, EdgeKind, KeyframeId, SourceId};
use kornia_slam::graph::{EdgeKernel, Manifold, PoseGraph};

fn id(index: usize) -> KeyframeId {
    KeyframeId {
        source: SourceId(3),
        index: index as u64,
    }
}

fn planar(x: f64, y: f64, yaw: f64) -> Pose3d {
    Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)).matrix(),
        Vec3F64::new(x, y, 0.0),
    )
}

/// Standard normal samples from a fixed seed.
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

fn information(sigma_m: f64, sigma_rad: f64) -> Mat6F64 {
    let (metres, radians) = (sigma_m.powi(-2), sigma_rad.powi(-2));
    Mat6F64::from_diagonal(&Vec6F64::new(metres, metres, 0.0, 0.0, 0.0, radians))
}

fn error_m(a: &Pose3d, b: &Pose3d) -> f64 {
    (a.translation - b.translation).length()
}

/// Once around a rectangular corridor of `length × width` metres, a keyframe
/// every `step` metres, turning on the spot in the corners; ends at the start.
fn ring(length: f64, width: f64, step: f64) -> Vec<Pose3d> {
    let quarter = std::f64::consts::FRAC_PI_2;
    let mut pose = planar(0.0, 0.0, 0.0);
    let mut poses = vec![pose];
    for side in [length, width, length, width] {
        for _ in 0..(side / step).round() as usize {
            pose = pose.compose(&planar(step, 0.0, 0.0));
            poses.push(pose);
        }
        pose = pose.compose(&planar(0.0, 0.0, quarter));
        poses.push(pose);
    }
    poses
}

/// The ring as odometry saw it: each step with noise and a heading bias of
/// 0.02 deg per keyframe, chained from the start, closed by one loop edge.
struct Drive {
    truth: Vec<Pose3d>,
    odometry: Vec<Pose3d>,
    graph: PoseGraph,
}

fn drive(step_m: f64) -> Drive {
    const SIGMA_M: f64 = 0.005;
    const SIGMA_RAD: f64 = 0.001;
    let truth = ring(30.0, 12.0, step_m);
    let mut noise = Normal(17);
    let mut graph = PoseGraph::new(Manifold::Planar).unwrap();
    let mut odometry = vec![truth[0]];
    graph.add_keyframe(id(0), truth[0]).unwrap();
    for to in 1..truth.len() {
        let slip = planar(
            SIGMA_M * noise.next(),
            SIGMA_M * noise.next(),
            SIGMA_RAD * noise.next() + 0.02f64.to_radians(),
        );
        let step = truth[to - 1].inverse().compose(&truth[to]).compose(&slip);
        let pose = odometry[to - 1].compose(&step);
        odometry.push(pose);
        graph.add_keyframe(id(to), pose).unwrap();
        let information = information(SIGMA_M, SIGMA_RAD);
        let edge = Edge::new(id(to - 1), id(to), step, information, EdgeKind::Odometry);
        graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
    }
    let last = truth.len() - 1;
    let seen = truth[0].inverse().compose(&truth[last]).compose(&planar(
        0.01 * noise.next(),
        0.01 * noise.next(),
        0.0,
    ));
    let edge = Edge::new(
        id(0),
        id(last),
        seen,
        information(0.01, 0.002),
        EdgeKind::Loop,
    );
    let kernel = EdgeKernel::new(RobustKernelKind::Huber, 3.0);
    graph.add_edge(edge, kernel).unwrap();
    Drive {
        truth,
        odometry,
        graph,
    }
}

#[test]
fn graph_closes_a_ring_corridor() {
    let mut drive = drive(0.5);
    let last = drive.truth.len() - 1;
    let before = error_m(&drive.odometry[last], &drive.truth[last]);
    let report = drive.graph.solve(100).unwrap();
    let after = error_m(&drive.graph.pose(id(last)).unwrap(), &drive.truth[last]);
    let worst = |poses: &mut dyn Iterator<Item = Pose3d>| {
        poses
            .zip(&drive.truth)
            .map(|(pose, truth)| error_m(&pose, truth))
            .fold(0.0, f64::max)
    };
    let worst_before = worst(&mut drive.odometry.iter().copied());
    let worst_after = worst(&mut drive.graph.keyframes().iter().map(|&(_, pose)| pose));
    println!(
        "ring corridor, {} keyframes: end {before:.3} -> {after:.4} m, worst {worst_before:.3} -> {worst_after:.3} m, {report:?}",
        last + 1
    );
    assert!(before > 0.25, "the simulated drift is only {before} m");
    assert!(after <= 0.05, "{after} m");
    assert!(worst_after < worst_before);
}

/// A 1 km loop, 100 km from the world origin, with exact edges and a start that has drifted: the
/// solve must land on the truth.
#[test]
fn graph_solves_a_kilometre_loop_to_the_truth() {
    let truth: Vec<Pose3d> = ring(300.0, 200.0, 1.0)
        .iter()
        .map(|pose| planar(1e5, -1e5, 0.4).compose(pose))
        .collect();
    for manifold in [
        Manifold::Planar,
        Manifold::Gravity(Vec3F64::new(0.0, 0.0, 1.0)),
        Manifold::Se3,
    ] {
        let information = match manifold {
            Manifold::Planar => information(0.005, 0.001),
            _ => Mat6F64::from_diagonal(&Vec6F64::new(4e4, 4e4, 4e4, 1e6, 1e6, 1e6)),
        };
        let mut graph = PoseGraph::new(manifold).unwrap();
        let mut drifted = truth[0];
        graph.add_keyframe(id(0), drifted).unwrap();
        for to in 1..truth.len() {
            let step = truth[to - 1].inverse().compose(&truth[to]);
            drifted = drifted.compose(&step).compose(&planar(0.002, 0.001, 2e-4));
            graph.add_keyframe(id(to), drifted).unwrap();
            let edge = Edge::new(id(to - 1), id(to), step, information, EdgeKind::Odometry);
            graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
        }
        let last = truth.len() - 1;
        let closing = truth[0].inverse().compose(&truth[last]);
        let edge = Edge::new(id(0), id(last), closing, information, EdgeKind::Loop);
        graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
        let start = error_m(&drifted, &truth[last]);
        let started = std::time::Instant::now();
        let report = graph.solve(100).unwrap();
        let elapsed = started.elapsed();
        let worst = graph
            .keyframes()
            .iter()
            .zip(&truth)
            .map(|((_, pose), truth)| error_m(pose, truth))
            .fold(0.0, f64::max);
        println!(
            "1 km loop, {} keyframes, {manifold:?}: drift {start:.1} m, solved to {worst:.2e} m in {} iterations, {elapsed:?}",
            truth.len(),
            report.iterations
        );
        assert!(start > 10.0);
        assert!(worst < 1e-3, "{manifold:?}: {worst} m");
    }
}

#[test]
fn graph_gives_the_same_bits_on_one_and_two_threads() {
    // Enough fill for faer to split its work when it is allowed to.
    let solve = |threads: usize| {
        faer::set_global_parallelism(faer::Par::rayon(threads));
        let mut drive = drive(0.1);
        let nodes = drive.truth.len();
        for from in 0..nodes {
            let to = (from * 37 + 11) % nodes;
            if from == to {
                continue;
            }
            let relative = drive.truth[from].inverse().compose(&drive.truth[to]);
            let seen = relative.compose(&planar(0.01 * (from as f64).sin(), 0.0, 0.0));
            let edge = Edge::new(
                id(from),
                id(to),
                seen,
                information(0.02, 0.004),
                EdgeKind::Loop,
            );
            let kernel = EdgeKernel::new(RobustKernelKind::Cauchy, 3.0);
            drive.graph.add_edge(edge, kernel).unwrap();
        }
        drive.graph.solve(100).unwrap();
        let bits = |pose: &Pose3d| {
            let rotation = pose.rotation.to_cols_array().map(f64::to_bits);
            (rotation, pose.translation.to_array().map(f64::to_bits))
        };
        let poses = drive.graph.keyframes().iter();
        poses.map(|(_, pose)| bits(pose)).collect::<Vec<_>>()
    };
    let one = solve(1);
    assert_eq!(one, solve(2));
    assert_eq!(one, solve(1));
}
