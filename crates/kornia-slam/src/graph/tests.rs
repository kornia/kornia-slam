use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::{Mat3F64, Mat6F64, SO3F64, Vec3F64, Vec6F64};

use super::information::Whitening;
use super::manifold::Basis;
use super::solve::Constraint;
use super::{EdgeId, EdgeKernel, FreeMotion, GraphError, Manifold, PoseGraph};
use crate::fusion::{Edge, EdgeKind, KeyframeId, SourceId};

fn manifolds() -> [Manifold; 3] {
    [
        Manifold::Se3,
        Manifold::Gravity(Vec3F64::new(0.0, 0.3, -9.8)),
        Manifold::Planar,
    ]
}

fn up() -> Vec3F64 {
    Vec3F64::new(0.0, 0.0, 1.0)
}

/// Deterministic uniform samples in [-1, 1).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn below(&mut self, bound: usize) -> usize {
        ((self.next() * 0.5 + 0.5) * bound as f64) as usize
    }

    fn vec3(&mut self, scale: f64) -> Vec3F64 {
        Vec3F64::new(self.next(), self.next(), self.next()) * scale
    }

    fn pose(&mut self, metres: f64, radians: f64) -> Pose3d {
        Pose3d::new(SO3F64::exp(self.vec3(radians)).matrix(), self.vec3(metres))
    }

    /// Positive semidefinite of the given rank, in units of 1 cm and 1 mrad.
    fn information(&mut self, rank: usize) -> Mat6F64 {
        let mut rows = Mat6F64::zeros();
        for row in 0..rank {
            for col in 0..6 {
                rows[(row, col)] = self.next() * if col < 3 { 1e2 } else { 1e3 };
            }
        }
        let information = rows.transpose() * rows;
        (information + information.transpose()) * 0.5
    }
}

fn id(index: usize) -> KeyframeId {
    KeyframeId {
        source: SourceId(0),
        index: index as u64,
    }
}

fn planar(x: f64, y: f64, yaw: f64) -> Pose3d {
    Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)).matrix(),
        Vec3F64::new(x, y, 0.0),
    )
}

fn diagonal(entries: [f64; 6]) -> Mat6F64 {
    Mat6F64::from_diagonal(&Vec6F64::from_row_slice(&entries))
}

/// 1 cm and 1 mrad in x, y and yaw; nothing in the rest.
fn lidar() -> Mat6F64 {
    diagonal([1e4, 1e4, 0.0, 0.0, 0.0, 1e6])
}

fn between(from: usize, to: usize, truth: &[Pose3d], information: Mat6F64) -> Edge {
    let relative = truth[from].inverse().compose(&truth[to]);
    Edge::new(id(from), id(to), relative, information, EdgeKind::Odometry)
}

fn graph(manifold: Manifold, poses: &[Pose3d], edges: &[Edge]) -> PoseGraph {
    let mut graph = PoseGraph::new(manifold).unwrap();
    for (index, pose) in poses.iter().enumerate() {
        graph.add_keyframe(id(index), *pose).unwrap();
    }
    for edge in edges {
        graph.add_edge(*edge, EdgeKernel::LEAST_SQUARES).unwrap();
    }
    graph
}

fn largest_error(graph: &PoseGraph, truth: &[Pose3d]) -> f64 {
    graph
        .keyframes()
        .iter()
        .zip(truth)
        .map(|((_, pose), truth)| {
            let turn = (pose.rotation - truth.rotation).to_cols_array();
            let turn = turn.iter().fold(0.0, |max: f64, v| max.max(v.abs()));
            (pose.translation - truth.translation).length().max(turn)
        })
        .fold(0.0, f64::max)
}

/// `poses` moved off, inside the manifold, except the first.
fn disturbed(rng: &mut Lcg, manifold: Manifold, poses: &[Pose3d], size: f64) -> Vec<Pose3d> {
    let basis = Basis::new(manifold).unwrap();
    let mut disturbed = poses.to_vec();
    for pose in disturbed.iter_mut().skip(1) {
        let step: Vec<f64> = (0..basis.dof).map(|_| rng.next() * size).collect();
        *pose = basis.retract(pose, &step);
    }
    disturbed
}

#[test]
fn jacobians_match_central_differences_on_every_manifold() {
    const EPS: f64 = 1e-6;
    let mut rng = Lcg(5);
    for manifold in manifolds() {
        let basis = Basis::new(manifold).unwrap();
        for _ in 0..30 {
            let poses = [rng.pose(5.0, 1.0), rng.pose(5.0, 1.0)];
            let measured = poses[0].inverse().compose(&poses[1]);
            let constraint = Constraint {
                from: 0,
                to: 1,
                relative: measured.compose(&rng.pose(0.5, 0.5)),
                whitening: Whitening::new(
                    &diagonal([1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
                    &basis,
                    &poses[1].rotation,
                ),
                kernel: EdgeKernel::LEAST_SQUARES,
            };
            let error = constraint.error(&poses);
            for end in 0..2 {
                let body = basis.in_body(&poses[end].rotation, Vec3F64::ZERO);
                let exact = error.jacobians[end] * body;
                for col in 0..basis.dof {
                    let at = |eps: f64| {
                        let mut step = vec![0.0; basis.dof];
                        step[col] = eps;
                        let mut moved = poses;
                        moved[end] = basis.retract(&poses[end], &step);
                        constraint.error(&moved).whitened
                    };
                    let numeric = (at(EPS) - at(-EPS)) / (2.0 * EPS);
                    let miss = (exact.column(col) - numeric).abs().max();
                    assert!(miss < 1e-7, "{manifold:?} end {end} col {col}: {miss}");
                }
            }
        }
    }
}

#[test]
fn every_manifold_recovers_a_disturbed_graph() {
    let mut rng = Lcg(11);
    for manifold in manifolds() {
        let truth: Vec<Pose3d> = (0..12).map(|_| rng.pose(8.0, 2.0)).collect();
        let mut edges: Vec<Edge> = (1..12)
            .map(|to| between(to - 1, to, &truth, rng.information(6)))
            .collect();
        // Against the order of the keyframes too.
        edges.push(between(11, 0, &truth, rng.information(6)));
        edges.push(between(7, 2, &truth, rng.information(6)));
        let start = disturbed(&mut rng, manifold, &truth, 0.3);
        let mut graph = graph(manifold, &start, &edges);
        let report = graph.solve(100).unwrap();
        assert!(report.cost_after < 1e-9 && report.cost_before > 1.0);
        let error = largest_error(&graph, &truth);
        assert!(error < 1e-8, "{manifold:?}: {error}");
        assert_eq!(graph.keyframes()[0].1, truth[0]);
    }
}

#[test]
fn held_directions_keep_their_value() {
    let mut rng = Lcg(3);
    let truth: Vec<Pose3d> = (0..5).map(|_| rng.pose(3.0, 0.4)).collect();
    let edges: Vec<Edge> = (1..5)
        .map(|to| {
            let mut edge = between(to - 1, to, &truth, rng.information(6));
            edge.relative = edge.relative.compose(&rng.pose(0.2, 0.2));
            edge
        })
        .collect();
    let up = up();
    for manifold in [Manifold::Gravity(up * 9.8), Manifold::Planar] {
        let mut graph = graph(manifold, &truth, &edges);
        graph.solve(100).unwrap();
        for ((_, pose), before) in graph.keyframes().iter().zip(&truth) {
            let tilt = pose.rotation.transpose() * up - before.rotation.transpose() * up;
            assert!(tilt.length() < 1e-12);
            if manifold == Manifold::Planar {
                assert_eq!(pose.translation.z, before.translation.z);
            }
        }
    }
}

/// Two edges disagree; each is sure along another axis of the body at `to`,
/// which looks along world y.
#[test]
fn information_is_in_the_frame_of_the_edge_end() {
    let quarter = std::f64::consts::FRAC_PI_2;
    let edge = |x, y, along_x, along_y| {
        let information = diagonal([along_x, along_y, 0.0, 0.0, 0.0, 1e6]);
        let relative = planar(x, y, quarter);
        Edge::new(id(0), id(1), relative, information, EdgeKind::Odometry)
    };
    let poses = [Pose3d::IDENTITY, planar(1.5, 0.5, quarter)];
    // Sure along world y, then along world x.
    let edges = [edge(1.0, 0.0, 1e6, 1.0), edge(2.0, 1.0, 1.0, 1e6)];
    let mut graph = graph(Manifold::Planar, &poses, &edges);
    graph.solve(50).unwrap();
    let solved = graph.pose(id(1)).unwrap().translation;
    let expected = Vec3F64::new(2.0, 0.0, 0.0);
    assert!((solved - expected).length() < 1e-5, "{solved:?}");
}

/// A depth camera's edge on a planar graph: its height and tilt are not met by
/// any pose, and must neither move the pose nor count against the edge.
#[test]
fn errors_no_pose_can_meet_do_not_count() {
    // On a ramp at the end: what is held there is not what is held at the start.
    let ramp = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.3, 0.0)).matrix(),
        Vec3F64::ZERO,
    );
    let truth = [Pose3d::IDENTITY, planar(1.0, 0.2, 0.3).compose(&ramp)];
    let mut seen = truth;
    seen[1].translation.z += 0.3;
    let edge = between(0, 1, &seen, diagonal([1e4, 1e4, 1e4, 1e6, 1e6, 1e6]));
    let kernel = EdgeKernel::new(RobustKernelKind::Cauchy, 1.0);
    let mut graph = graph(Manifold::Planar, &truth, &[]);
    let edge = graph.add_edge(edge, kernel).unwrap();
    graph.solve(50).unwrap();
    assert!(largest_error(&graph, &truth) < 1e-9);
    let fit = graph.edge_fit(edge).unwrap();
    assert_eq!(fit.rank, 3);
    assert!(fit.squared_error < 1e-9 && fit.weight > 0.999, "{fit:?}");
}

#[test]
fn rank_three_edges_solve_on_the_plane_and_are_refused_in_space() {
    let truth: Vec<Pose3d> = (0..6)
        .map(|i| planar(i as f64, 0.3 * i as f64, 0.7 * i as f64))
        .collect();
    let edges: Vec<Edge> = (1..6)
        .map(|to| between(to - 1, to, &truth, lidar()))
        .collect();
    let start = disturbed(&mut Lcg(7), Manifold::Planar, &truth, 0.2);

    let mut on_plane = graph(Manifold::Planar, &start, &edges);
    on_plane.solve(50).unwrap();
    assert!(largest_error(&on_plane, &truth) < 1e-9);

    let mut in_space = graph(Manifold::Se3, &start, &edges);
    assert!(matches!(in_space.solve(50), Err(GraphError::Free { .. })));
    for ((_, pose), before) in in_space.keyframes().iter().zip(&start) {
        assert_eq!(pose, before, "a refused solve moves nothing");
    }
    // The other three directions from a second source.
    let height_and_tilt = diagonal([0.0, 0.0, 1e4, 1e6, 1e6, 0.0]);
    for to in 1..6 {
        let edge = between(to - 1, to, &truth, height_and_tilt);
        in_space.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
    }
    in_space.solve(50).unwrap();
    assert!(largest_error(&in_space, &truth) < 1e-9);
}

/// On a slope the plane of the lidar is not the plane of the floor: part of
/// what it measures is a height no solve may change. It still fixes the pose.
#[test]
fn edges_that_measure_no_height_or_tilt_fix_a_tilted_pose() {
    let height = diagonal([1e4, 1e4, 1e4, 0.0, 0.0, 1e6]);
    let gravity = Manifold::Gravity(up());
    for (manifold, information, rank) in [(Manifold::Planar, lidar(), 3), (gravity, height, 4)] {
        for tilt in [0.0, 1e-7, 3e-6, 1e-3, 0.1, 0.5] {
            let slope = SO3F64::exp(Vec3F64::new(0.6 * tilt, 0.8 * tilt, 0.0)).matrix();
            let slope = Pose3d::new(slope, Vec3F64::ZERO);
            let truth: Vec<Pose3d> = (0..5)
                .map(|i| slope.compose(&planar(i as f64, 0.2 * i as f64, 0.4 * i as f64)))
                .collect();
            let edges: Vec<Edge> = (1..5)
                .map(|to| between(to - 1, to, &truth, information))
                .collect();
            let start = disturbed(&mut Lcg(3), manifold, &truth, 0.1);
            let mut graph = graph(manifold, &start, &edges);
            graph.solve(50).unwrap();
            let error = largest_error(&graph, &truth);
            assert!(error < 1e-7, "{manifold:?} at {tilt}: {error}");
            assert!(graph.uncertainty_of(id(4)).unwrap()[0].is_some());

            let edge = between(0, 1, &truth, information);
            let edge = graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
            assert_eq!(graph.edge_fit(edge).unwrap().rank, rank);
        }
    }
}

/// A lidar in a long corridor sees the walls, not the way along them, whatever
/// the heading; rounding in the rotated information must not hide that.
#[test]
fn a_corridor_is_refused_until_the_wheels_measure_along_it() {
    for heading in [0.0, 0.4, 0.785, 2.0] {
        let along = Vec3F64::new(f64::cos(heading), f64::sin(heading), 0.0);
        let truth: Vec<Pose3d> = (0..200)
            .map(|i| {
                let place = along * (0.5 * i as f64);
                planar(place.x, place.y, heading + 0.3 * (i as f64).sin())
            })
            .collect();
        let edges: Vec<Edge> = (1..200)
            .map(|to| {
                let body = Pose3d::new(truth[to].rotation, Vec3F64::ZERO);
                let across = body.rotation.transpose() * up().cross(along);
                let mut information = Mat6F64::zeros();
                for i in 0..3 {
                    for j in 0..3 {
                        information[(i, j)] = 1e4 * across.to_array()[i] * across.to_array()[j];
                    }
                }
                information[(5, 5)] = 1e6;
                between(to - 1, to, &truth, information)
            })
            .collect();
        let mut graph = graph(Manifold::Planar, &truth, &edges);
        let Err(GraphError::Free { motion, .. }) = graph.solve(50) else {
            panic!("heading {heading}: the free direction was not refused");
        };
        let FreeMotion::Shift(direction) = motion else {
            panic!("{motion:?}");
        };
        assert!(direction.cross(along).length() < 1e-4, "{direction:?}");

        let wheels = diagonal([1e2, 1e2, 0.0, 0.0, 0.0, 1e2]);
        for to in 1..200 {
            let edge = between(to - 1, to, &truth, wheels);
            graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
        }
        graph.solve(50).unwrap();
        assert!(largest_error(&graph, &truth) < 1e-9);
    }
}

/// Every pair of four poses knows its yaw and one direction: no pair is rigid,
/// all six edges together are, and five are not.
#[test]
fn edges_that_only_fix_the_poses_together_are_accepted() {
    let mut rng = Lcg(29);
    let truth: Vec<Pose3d> = (0..4)
        .map(|_| planar(5.0 * rng.next(), 5.0 * rng.next(), rng.next()))
        .collect();
    let mut edges = Vec::new();
    for from in 0..4 {
        for to in from + 1..4 {
            let (sin, cos) = (3.0 * rng.next()).sin_cos();
            let mut information = diagonal([1e4 * cos * cos, 1e4 * sin * sin, 0.0, 0.0, 0.0, 1e6]);
            information[(0, 1)] = 1e4 * cos * sin;
            information[(1, 0)] = 1e4 * cos * sin;
            edges.push(between(from, to, &truth, information));
        }
    }
    let start = disturbed(&mut rng, Manifold::Planar, &truth, 0.05);
    let mut six = graph(Manifold::Planar, &start, &edges);
    six.solve(100).unwrap();
    let error = largest_error(&six, &truth);
    assert!(error < 1e-7, "{error}");
    let mut five = graph(Manifold::Planar, &start, &edges[..5]);
    assert!(matches!(five.solve(100), Err(GraphError::Free { .. })));
}

/// The information of a long chain is nearly singular although every pose is
/// fixed: the refusal must come from the edges, not from the length.
#[test]
fn a_long_chain_is_not_mistaken_for_a_free_one() {
    let truth: Vec<Pose3d> = (0..5000)
        .map(|i| planar(2.0 * i as f64, 0.0, 0.0))
        .collect();
    let mut edges: Vec<Edge> = (1..5000)
        .map(|to| between(to - 1, to, &truth, lidar()))
        .collect();
    graph(Manifold::Planar, &truth, &edges).solve(50).unwrap();

    edges.remove(2500);
    let mut cut = graph(Manifold::Planar, &truth, &edges);
    assert_eq!(cut.solve(50), Err(GraphError::Disconnected(id(2501))));
}

/// No two keyframes but the first are rigid by themselves: each is held by its
/// lidar edge to the one before and the height and tilt from the one before
/// that, so the fixed body grows by one keyframe at a time.
#[test]
fn a_body_that_grows_one_keyframe_at_a_time_is_fixed() {
    let truth: Vec<Pose3d> = (0..2000)
        .map(|i| planar(0.5 * i as f64, 0.0, 0.01 * i as f64))
        .collect();
    let height_and_tilt = diagonal([0.0, 0.0, 1e4, 1e6, 1e6, 0.0]);
    let lidar = (1..2000).map(|to| between(to - 1, to, &truth, lidar()));
    let height = (1..2000usize).map(|to| {
        let from = to.saturating_sub(2);
        between(from, to, &truth, height_and_tilt)
    });
    let mut edges: Vec<Edge> = lidar.chain(height).collect();
    graph(Manifold::Se3, &truth, &edges).solve(50).unwrap();

    edges.remove(1999 + 1000);
    let refused = graph(Manifold::Se3, &truth, &edges).solve(50);
    assert!(
        matches!(refused, Err(GraphError::Free { .. })),
        "{refused:?}"
    );
}

/// Far from the origin the cost has fewer digits than a last step gains: a
/// graph at its optimum must be taken as solved, not as failed.
#[test]
fn noisy_graphs_far_from_the_origin_converge() {
    let mut rng = Lcg(41);
    let truth: Vec<Pose3d> = (0..400)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / 400.0;
            planar(30.0 * angle.cos(), 30.0 * angle.sin(), angle)
        })
        .collect();
    let kernel = EdgeKernel::new(RobustKernelKind::Cauchy, 1.0);
    for round in 0..5 {
        let noisy = |rng: &mut Lcg, from: usize, to: usize| {
            let noise = planar(0.02 * rng.next(), 0.02 * rng.next(), 2e-3 * rng.next());
            let mut edge = between(from, to, &truth, lidar());
            edge.relative = edge.relative.compose(&noise);
            edge
        };
        let mut edges: Vec<Edge> = (1..400).map(|to| noisy(&mut rng, to - 1, to)).collect();
        edges.extend((0..40).map(|i| noisy(&mut rng, i, 360 + i)));
        let solved = [0.0, 1e5].map(|away| {
            let start: Vec<Pose3d> = truth
                .iter()
                .map(|pose| planar(away, -away, 0.0).compose(pose))
                .collect();
            let mut graph = graph(Manifold::Planar, &start, &[]);
            for edge in &edges {
                graph.add_edge(*edge, kernel).unwrap();
            }
            graph
                .solve(1000)
                .unwrap_or_else(|error| panic!("round {round}, {away} m away: {error}"));
            graph
        });
        let mut apart = 0.0f64;
        for ((_, near), (_, far)) in solved[0].keyframes().iter().zip(solved[1].keyframes()) {
            let far = planar(-1e5, 1e5, 0.0).compose(far);
            apart = apart.max((far.translation - near.translation).length());
        }
        // A hundredth of an edge's sigma.
        assert!(apart < 1e-4, "round {round}: {apart} m");
    }
}

fn straight() -> (Vec<Pose3d>, Vec<Edge>) {
    let truth: Vec<Pose3d> = (0..20).map(|i| planar(0.5 * i as f64, 0.0, 0.0)).collect();
    let edges = (1..20)
        .map(|to| between(to - 1, to, &truth, lidar()))
        .collect();
    (truth, edges)
}

#[test]
fn a_false_loop_is_held_back_by_its_kernel_and_gone_once_removed() {
    let (truth, edges) = straight();
    // Claims that the end is back at the start.
    let mut wrong = between(0, 19, &truth, lidar());
    wrong.relative = Pose3d::IDENTITY;
    wrong.kind = EdgeKind::Loop;

    let mut least_squares = graph(Manifold::Planar, &truth, &edges);
    let edge = least_squares
        .add_edge(wrong, EdgeKernel::LEAST_SQUARES)
        .unwrap();
    least_squares.solve(100).unwrap();
    assert!(largest_error(&least_squares, &truth) > 1.0);

    let mut robust = graph(Manifold::Planar, &truth, &edges);
    let kernel = EdgeKernel::new(RobustKernelKind::Cauchy, 3.0);
    let held = robust.add_edge(wrong, kernel).unwrap();
    robust.solve(100).unwrap();
    assert!(largest_error(&robust, &truth) < 0.05);
    assert!(robust.edge_fit(held).unwrap().weight < 1e-3);

    assert_eq!(least_squares.remove_edge(edge).unwrap().to, id(19));
    least_squares.solve(100).unwrap();
    assert!(largest_error(&least_squares, &truth) < 1e-9);
    assert_eq!(
        least_squares.remove_edge(edge).unwrap_err(),
        GraphError::UnknownEdge(edge)
    );
}

/// Tukey gives a far outlier no weight; when that edge alone holds a keyframe,
/// the keyframe is free.
#[test]
fn an_edge_its_kernel_rejects_does_not_hold_a_keyframe() {
    let (mut truth, edges) = straight();
    truth.push(planar(3.0, 3.0, 0.0));
    let mut graph = graph(Manifold::Planar, &truth, &edges);
    let mut far = between(4, 20, &truth, lidar());
    far.relative.translation.x += 5.0;
    graph
        .add_edge(far, EdgeKernel::new(RobustKernelKind::Tukey, 5.0))
        .unwrap();
    assert_eq!(graph.solve(50), Err(GraphError::Disconnected(id(20))));
    assert_eq!(graph.pose(id(20)), Some(truth[20]));
}

#[test]
fn unusable_inputs_are_named() {
    let nan = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(f64::NAN, 0.0, 0.0));
    let mirror = Pose3d::new(Mat3F64::IDENTITY * -1.0, Vec3F64::ZERO);
    for gravity in [Vec3F64::ZERO, Vec3F64::new(f64::NAN, 0.0, 1.0)] {
        assert_eq!(
            PoseGraph::new(Manifold::Gravity(gravity)).unwrap_err(),
            GraphError::InvalidGravity
        );
    }
    let mut graph = PoseGraph::new(Manifold::Se3).unwrap();
    assert_eq!(graph.solve(10), Err(GraphError::Empty));
    for pose in [nan, mirror] {
        assert_eq!(
            graph.add_keyframe(id(0), pose),
            Err(GraphError::InvalidPose(id(0)))
        );
    }
    graph.add_keyframe(id(0), Pose3d::IDENTITY).unwrap();
    assert_eq!(graph.solve(10).unwrap().iterations, 0);
    graph.add_keyframe(id(1), Pose3d::IDENTITY).unwrap();
    assert_eq!(
        graph.add_keyframe(id(1), Pose3d::IDENTITY),
        Err(GraphError::DuplicateKeyframe(id(1)))
    );
    assert_eq!(graph.solve(10), Err(GraphError::Disconnected(id(1))));

    let (from, to) = (id(0), id(1));
    let edge = Edge::new(from, to, Pose3d::IDENTITY, lidar(), EdgeKind::Loop);
    let add = |edge, kernel| graph.clone().add_edge(edge, kernel).map(|_: EdgeId| ());
    let plain = EdgeKernel::LEAST_SQUARES;
    assert_eq!(add(edge, plain), Ok(()));
    assert_eq!(
        add(Edge { to: id(2), ..edge }, plain),
        Err(GraphError::UnknownKeyframe(id(2)))
    );
    assert_eq!(
        add(Edge { to: from, ..edge }, plain),
        Err(GraphError::SelfEdge(from))
    );
    for relative in [nan, mirror] {
        assert_eq!(
            add(Edge { relative, ..edge }, plain),
            Err(GraphError::InvalidRelativePose { from, to })
        );
    }
    for scale in [0.0, -1.0, 1e-200, 1e200, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            add(edge, EdgeKernel::new(RobustKernelKind::Huber, scale)),
            Err(GraphError::InvalidKernelScale(_))
        ));
    }
    let changed = |row, col, value| {
        let mut information = lidar();
        information[(row, col)] = value;
        information
    };
    let mut indefinite = changed(0, 1, 2e4);
    indefinite[(1, 0)] = 2e4;
    for (information, expected) in [
        (changed(0, 0, f64::NAN), "it is not finite"),
        (changed(2, 2, f64::INFINITY), "it is not finite"),
        (changed(3, 3, -1.0), "it has a negative diagonal entry"),
        (changed(0, 1, 10.0), "it is not symmetric"),
        (indefinite, "it is not positive semidefinite"),
    ] {
        let Err(GraphError::InvalidInformation { reason, .. }) = add(
            Edge {
                information,
                ..edge
            },
            plain,
        ) else {
            panic!("accepted: {expected}");
        };
        assert_eq!(reason, expected);
    }
}

/// Any mix of ranks, scales and values gives finite poses or a named error.
#[test]
fn hostile_graphs_never_panic() {
    let mut rng = Lcg(101);
    let mut solved = 0;
    for _ in 0..400 {
        let manifold = manifolds()[rng.below(3)];
        let size = 10f64.powf(6.0 * rng.next());
        let nodes = 1 + rng.below(8);
        let poses: Vec<Pose3d> = (0..nodes).map(|_| rng.pose(size, 3.0)).collect();
        let mut graph = graph(manifold, &poses, &[]);
        for _ in 0..rng.below(20) {
            let rank = rng.below(7);
            let scale = 10f64.powf(200.0 * rng.next().powi(5));
            let edge = Edge::new(
                id(rng.below(nodes)),
                id(rng.below(nodes)),
                rng.pose(size, 3.0),
                rng.information(rank) * scale,
                EdgeKind::Loop,
            );
            let kind = [
                RobustKernelKind::Identity,
                RobustKernelKind::Huber,
                RobustKernelKind::Cauchy,
                RobustKernelKind::Tukey,
            ][rng.below(4)];
            let _ = graph.add_edge(edge, EdgeKernel::new(kind, 1.0 + rng.next()));
        }
        if graph.solve(60).is_ok() {
            solved += 1;
            for (_, pose) in graph.keyframes() {
                assert!(super::is_rigid(pose), "{pose:?}");
            }
        }
    }
    assert!(solved > 40, "only {solved} graphs were solvable");
}

/// An error in a held direction can explain part of one in a free direction
/// that the two are correlated in: what is left on the plane is the inverse of
/// the covariance's own part, not the part of the inverse.
#[test]
fn held_directions_are_marginalised_out() {
    let mut covariance = diagonal([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]);
    (covariance[(0, 2)], covariance[(2, 0)]) = (0.9e-4, 0.9e-4);
    let information = covariance.try_inverse().unwrap();
    let information = (information + information.transpose()) * 0.5;
    let truth = [planar(0.0, 0.0, 0.0), planar(1.0, 0.0, 0.0)];
    let moved = [truth[0], planar(1.05, 0.0, 0.0)];
    let mut graph = graph(Manifold::Planar, &moved, &[]);
    let edge = between(0, 1, &truth, information);
    let edge = graph.add_edge(edge, EdgeKernel::LEAST_SQUARES).unwrap();
    let fit = graph.edge_fit(edge).unwrap();
    // 5 cm at a sigma of 1 cm.
    assert!((fit.squared_error - 25.0).abs() < 1e-6, "{fit:?}");
}

#[test]
fn a_removed_edge_no_longer_makes_a_keyframe_certain() {
    let truth = [planar(0.0, 0.0, 0.0), planar(1.0, 0.0, 0.0)];
    let mut graph = graph(Manifold::Planar, &truth, &[between(0, 1, &truth, lidar())]);
    let along = |graph: &PoseGraph| graph.uncertainty_of(id(1)).unwrap()[0].unwrap()[(0, 0)];
    let before = along(&graph);
    assert!((before * lidar()[(0, 0)] - 1.0).abs() < 1e-9);
    let strong = between(0, 1, &truth, lidar() * 3.0);
    let strong = graph.add_edge(strong, EdgeKernel::LEAST_SQUARES).unwrap();
    assert!((along(&graph) / before - 0.25).abs() < 1e-9);
    graph.remove_edge(strong).unwrap();
    assert!((along(&graph) / before - 1.0).abs() < 1e-9);
}

/// Along a chain the variances add up, and an error in heading turns into one
/// across the way that grows with the distance.
#[test]
fn uncertainty_adds_up_along_a_chain() {
    let truth: Vec<Pose3d> = (0..3).map(|i| planar(f64::from(i), 0.0, 0.0)).collect();
    // 1 cm and 10 mrad.
    let information = diagonal([1e4, 1e4, 0.0, 0.0, 0.0, 1e4]);
    let edges = [0, 1].map(|i| between(i, i + 1, &truth, information));
    let graph = graph(Manifold::Planar, &truth, &edges);
    let seen = graph.uncertainty_of(id(2)).unwrap();
    assert_eq!(seen[2], Some(Mat6F64::zeros()));
    let first = seen[0].unwrap();
    let expected = [(0, 2e-4), (1, 2e-4 + 1e-4), (5, 2e-4)];
    for (axis, variance) in expected {
        let got = first[(axis, axis)];
        assert!((got / variance - 1.0).abs() < 1e-9, "{axis}: {got}");
    }
}

/// Rounds of a ring with noise, each keyframe tied to the one before it and, now
/// and then, to that of the round before.
fn rounds(rng: &mut Lcg, manifold: Manifold, per_round: usize, count: usize) -> PoseGraph {
    let truth: Vec<Pose3d> = (0..per_round * count)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / per_round as f64;
            planar(4.0 * angle.cos(), 4.0 * angle.sin(), angle)
        })
        .collect();
    let information = match manifold {
        Manifold::Planar => lidar(),
        _ => diagonal([1e4, 1e4, 1e4, 1e6, 1e6, 1e6]),
    };
    let mut graph = graph(manifold, &disturbed(rng, manifold, &truth, 0.01), &[]);
    let mut tie = |from: usize, to: usize, kernel: EdgeKernel| {
        let mut edge = between(from, to, &truth, information);
        let noise = planar(0.02 * rng.next(), 0.02 * rng.next(), 2e-3 * rng.next());
        edge.relative = edge.relative.compose(&noise);
        graph.add_edge(edge, kernel).unwrap();
    };
    for to in 1..truth.len() {
        tie(to - 1, to, EdgeKernel::LEAST_SQUARES);
        tie(to - 1, to, EdgeKernel::new(RobustKernelKind::Huber, 3.0));
        if to >= per_round && to % 5 == 0 {
            tie(
                to - per_round,
                to,
                EdgeKernel::new(RobustKernelKind::Cauchy, 3.0),
            );
        }
    }
    graph
}

fn farthest(from: &PoseGraph, to: &PoseGraph) -> f64 {
    from.keyframes()
        .iter()
        .map(|&(id, pose)| (pose.translation - to.pose(id).unwrap().translation).length())
        .fold(0.0, f64::max)
}

#[test]
fn a_keyframe_between_two_others_leaves_all_it_said() {
    let mut rng = Lcg(3);
    for manifold in manifolds() {
        let truth: Vec<Pose3d> = (0..3).map(|i| planar(f64::from(i), 0.1, 0.3)).collect();
        let information = diagonal([1e4, 2e4, 1e4, 1e5, 1e5, 1e5]);
        let edges = [0, 1].map(|i| {
            let mut edge = between(i, i + 1, &truth, information);
            edge.relative = edge
                .relative
                .compose(&planar(0.01, 0.02 * rng.next(), 1e-3));
            edge
        });
        let mut whole = graph(manifold, &truth, &edges);
        whole.solve(50).unwrap();
        let mut less = whole.clone();
        assert_eq!(less.remove_keyframes(&[id(1)]).unwrap(), [id(1)]);
        assert_eq!(less.keyframes().len(), 2);
        assert!(less.pose(id(1)).is_none());
        let kinds: Vec<EdgeKind> = less.edges().map(|(_, edge)| edge.kind).collect();
        assert_eq!(kinds, [EdgeKind::Condensed]);

        let seen = |graph: &PoseGraph| graph.uncertainty_of(id(2)).unwrap()[0].unwrap();
        let apart = (seen(&less) - seen(&whole)).abs().max() / seen(&whole).abs().max();
        assert!(apart < 1e-4, "{manifold:?}: {apart}");
        // A new edge between the ends bends both graphs alike.
        let across = between(0, 2, &truth, information);
        for graph in [&mut whole, &mut less] {
            graph.add_edge(across, EdgeKernel::LEAST_SQUARES).unwrap();
            graph.solve(50).unwrap();
        }
        let apart = farthest(&less, &whole);
        println!("{manifold:?}: {apart:e} m apart");
        // Of a bend of a centimetre: the rest is its square.
        assert!(apart < 1e-5, "{manifold:?}: {apart} m");
    }
}

#[test]
fn keyframes_that_go_leave_the_others_where_they_are() {
    let mut rng = Lcg(17);
    for manifold in manifolds() {
        let mut graph = rounds(&mut rng, manifold, 40, 4);
        graph.solve(100).unwrap();
        let before = graph.clone();
        let old: Vec<KeyframeId> = (1..90).map(id).collect();
        assert_eq!(graph.remove_keyframes(&old).unwrap(), old);
        assert_eq!(graph.keyframes().len(), 160 - 89);
        assert!(graph.edges().count() < before.edges().count() - 89);
        let condensed = graph.edges().map(|(_, edge)| edge);
        let mut pairs: Vec<_> = condensed
            .filter(|edge| edge.kind == EdgeKind::Condensed)
            .map(|edge| (edge.from.min(edge.to), edge.from.max(edge.to)))
            .collect();
        let all = pairs.len();
        pairs.sort_unstable();
        pairs.dedup();
        assert_eq!(pairs.len(), all, "one edge for each pair");
        assert_eq!(farthest(&graph, &before), 0.0);
        graph.solve(100).unwrap();
        let moved = farthest(&graph, &before);
        println!("{manifold:?}: {moved:e} m");
        assert!(moved < 1e-6, "{manifold:?}: {moved} m");
    }
}

#[test]
fn a_keyframe_that_holds_others_loosely_or_all_of_them_stays() {
    let truth: Vec<Pose3d> = (0..3).map(|i| planar(f64::from(i), 0.0, 0.0)).collect();
    // The way ahead is open, as in a corridor.
    let corridor = diagonal([0.0, 1e4, 0.0, 0.0, 0.0, 1e6]);
    let edges = [
        between(0, 1, &truth, corridor),
        between(1, 2, &truth, corridor),
    ];
    let mut open = graph(Manifold::Planar, &truth, &edges);
    assert_eq!(open.remove_keyframes(&[id(0), id(1)]).unwrap(), []);
    assert_eq!((open.keyframes().len(), open.edges().count()), (3, 2));
    // The other neighbour is tied in full: what is left leaves the way ahead open too.
    let tied = between(0, 1, &truth, lidar());
    open.add_edge(tied, EdgeKernel::LEAST_SQUARES).unwrap();
    assert_eq!(open.remove_keyframes(&[id(1)]).unwrap(), [id(1)]);
    assert!(matches!(open.solve(10), Err(GraphError::Free { .. })));

    let unknown = GraphError::UnknownKeyframe(id(7));
    let refused = open.remove_keyframes(&[id(2), id(7)]);
    assert_eq!(refused, Err(unknown));
    assert_eq!(open.keyframes().len(), 2);
}

/// Seen from a keyframe turned against a corridor, the open way ahead is a sum
/// that only rounding keeps from zero, on either side of it.
#[test]
fn a_way_that_stays_open_is_open_from_every_heading() {
    let corridor = diagonal([0.0, 1e4, 0.0, 0.0, 0.0, 1e6]);
    for turn in 0..64 {
        let yaw = f64::from(turn) * 0.1;
        let truth = [
            planar(0.0, 0.0, yaw),
            planar(yaw.cos(), yaw.sin(), yaw),
            planar(2.0 * yaw.cos(), 2.0 * yaw.sin(), 1.3 * yaw + 0.2),
        ];
        let edges = [
            between(0, 1, &truth, lidar()),
            between(1, 2, &truth, corridor),
        ];
        let mut open = graph(Manifold::Planar, &truth, &edges);
        let gone = open.remove_keyframes(&[id(1)]);
        assert_eq!(gone, Ok(vec![id(1)]), "heading {yaw}");
        assert_eq!(open.edges().count(), 1);
    }
}
