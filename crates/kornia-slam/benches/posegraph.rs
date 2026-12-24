//! Solve of a planar pose graph of 500 keyframes: laps of a corridor ring with
//! a loop edge every tenth keyframe from the second lap on.
//! Run with `cargo bench -p kornia-slam --bench posegraph`.

mod common;

use common::{Gauss, motion};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::{Mat6F64, SE3F64, SO3F64, Vec3F64, Vec6F64};
use kornia_sensors::wheel::PlanarMotion;
use kornia_slam::fusion::{Edge, EdgeKind, KeyframeId, SourceId};
use kornia_slam::graph::{EdgeKernel, Manifold, PoseGraph};

const KEYFRAMES: usize = 500;
/// Keyframes of one lap, 0.3 m apart, with a quarter turn at each corner.
const LAP: usize = 200;
const SIGMA_M: f64 = 0.005;
const SIGMA_RAD: f64 = 0.002;

fn id(index: usize) -> KeyframeId {
    KeyframeId {
        source: SourceId(0),
        index: index as u64,
    }
}

fn planar([x, y, yaw]: [f64; 3]) -> SE3F64 {
    SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)),
        Vec3F64::new(x, y, 0.0),
    )
}

fn pose3d(pose: &SE3F64) -> Pose3d {
    Pose3d::new(pose.r.matrix(), pose.t)
}

fn graph() -> PoseGraph {
    let mut truth = PlanarMotion::IDENTITY;
    let mut truths = vec![planar(truth.delta)];
    for i in 1..KEYFRAMES {
        let turn = if i % (LAP / 4) == 0 {
            std::f64::consts::FRAC_PI_2
        } else {
            0.0
        };
        truth = truth.compose(&motion(0.3, turn));
        truths.push(planar(truth.delta));
    }
    let (m, rad) = (SIGMA_M.powi(-2), SIGMA_RAD.powi(-2));
    let information = Mat6F64::from_diagonal(&Vec6F64::new(m, m, 0.0, 0.0, 0.0, rad));
    let mut gauss = Gauss(17);
    let mut measured = |from: usize, to: usize| {
        let noise = planar([
            SIGMA_M * gauss.sample(),
            SIGMA_M * gauss.sample(),
            SIGMA_RAD * gauss.sample(),
        ]);
        truths[from].inverse() * truths[to] * noise
    };
    let mut graph = PoseGraph::new(Manifold::Planar).expect("manifold");
    let mut pose = SE3F64::IDENTITY;
    graph.add_keyframe(id(0), pose3d(&pose)).expect("keyframe");
    for to in 1..KEYFRAMES {
        let step = measured(to - 1, to);
        pose *= step;
        graph.add_keyframe(id(to), pose3d(&pose)).expect("keyframe");
        let edge = Edge::new(
            id(to - 1),
            id(to),
            pose3d(&step),
            information,
            EdgeKind::Odometry,
        );
        graph
            .add_edge(edge, EdgeKernel::LEAST_SQUARES)
            .expect("edge");
        if to >= LAP && to % 10 == 0 {
            let from = to - LAP;
            let seen = pose3d(&measured(from, to));
            let edge = Edge::new(id(from), id(to), seen, information, EdgeKind::Loop);
            let kernel = EdgeKernel::new(RobustKernelKind::Huber, 3.0);
            graph.add_edge(edge, kernel).expect("edge");
        }
    }
    graph
}

fn solve(c: &mut Criterion) {
    let graph = graph();
    c.bench_function("posegraph/solve_500", |b| {
        b.iter_batched_ref(
            || graph.clone(),
            |graph| graph.solve(50).expect("solve"),
            BatchSize::LargeInput,
        )
    });
}

criterion_group!(benches, solve);
criterion_main!(benches);
