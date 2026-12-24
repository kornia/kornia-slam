//! One step of the planar lidar odometry with a full map of 70 scans of 500
//! beams, one iteration per scan.
//! Run with `cargo bench -p kornia-slam --bench planar`.

mod common;

use std::time::{Duration, Instant};

use common::{Gauss, motion};
use criterion::{Criterion, criterion_group, criterion_main};
use kornia_sensors::wheel::PlanarMotion;
use kornia_slam::planar::{PlanarConfig, PlanarOdometry, PlanarScan, PlanarStatus, PlanarUpdate};

const BEAMS: usize = 500;

/// Axis-aligned boxes, seen from the inside or the outside.
struct World(Vec<[[f64; 2]; 2]>);

impl World {
    /// A room of 7 x 5 m with furniture.
    fn room() -> Self {
        Self(vec![
            [[-2.0, -2.5], [5.0, 2.5]],
            [[3.0, 0.8], [3.7, 1.9]],
            [[1.8, -2.5], [2.7, -1.7]],
            [[-1.9, 1.7], [-1.3, 2.5]],
            [[-2.0, -1.2], [-1.4, 0.0]],
        ])
    }

    /// Two walls 2 m apart, their ends out of the lidar's range.
    fn corridor() -> Self {
        Self(vec![[[-1e3, -1.0], [1e3, 1.0]]])
    }

    /// A small space that looks like no part of [`Self::room`].
    fn closet() -> Self {
        Self(vec![[[-0.8, -0.7], [1.1, 0.9]], [[0.6, 0.3], [0.9, 0.7]]])
    }

    fn range(&self, origin: [f64; 2], ray: [f64; 2]) -> f64 {
        let mut nearest = f64::INFINITY;
        for [low, high] in &self.0 {
            let (mut enter, mut leave) = (f64::NEG_INFINITY, f64::INFINITY);
            for k in 0..2 {
                let [a, b] = [low, high].map(|corner| (corner[k] - origin[k]) / ray[k]);
                enter = enter.max(a.min(b));
                leave = leave.min(a.max(b));
            }
            if enter <= leave && leave > 0.0 {
                nearest = nearest.min(if enter > 0.0 { enter } else { leave });
            }
        }
        nearest
    }

    /// One turn of a small spinning lidar at `(x, y, yaw)`: 12 m, 1 cm of
    /// noise.
    fn scan(&self, [x, y, yaw]: [f64; 3], gauss: &mut Gauss) -> Vec<[f64; 2]> {
        // Off the round values, so that no ray is parallel to a wall.
        let origin = [x + 1e-7, y + 1e-7];
        (0..BEAMS)
            .filter_map(|i| {
                let beam = std::f64::consts::TAU * (i as f64 + 0.3) / BEAMS as f64;
                let (s, c) = (yaw + beam).sin_cos();
                let range = self.range(origin, [c, s]) + 0.01 * gauss.sample();
                (range < 12.0).then(|| [range * beam.cos(), range * beam.sin()])
            })
            .collect()
    }
}

/// The turn per step, and the poses of one lap on a circle from the origin,
/// each `along` ahead of the last.
fn lap(steps: usize, along: f64) -> (f64, Vec<[f64; 3]>) {
    let turn = std::f64::consts::TAU / steps as f64;
    let mut pose = PlanarMotion::IDENTITY;
    let poses = (0..steps)
        .map(|_| {
            let at = pose.delta;
            pose = pose.compose(&motion(along, turn));
            at
        })
        .collect();
    (turn, poses)
}

struct Drive {
    odometry: PlanarOdometry,
    scan: PlanarScan,
}

impl Drive {
    fn new() -> Self {
        Self {
            odometry: PlanarOdometry::new(PlanarConfig::default()).expect("config"),
            scan: PlanarScan::new(0.0, Vec::new(), BEAMS),
        }
    }

    fn step(&mut self, points: &[[f64; 2]], prior: &PlanarMotion) -> (PlanarUpdate, Duration) {
        self.scan.time += 0.1;
        self.scan.points.clear();
        self.scan.points.extend_from_slice(points);
        let start = Instant::now();
        let update = self.odometry.process(&self.scan, prior).expect("scan");
        let taken = start.elapsed();
        if let Some(id) = update.keyframe {
            self.odometry.forget_keyframes_before(id.index);
        }
        (update, taken)
    }
}

/// Laps of a room in steps that open the travel gate.
struct Laps {
    drive: Drive,
    scans: Vec<Vec<[f64; 2]>>,
    prior: PlanarMotion,
    next: usize,
}

impl Laps {
    fn new() -> Self {
        let (turn, poses) = lap(32, 0.21);
        let (world, mut gauss) = (World::room(), Gauss(5));
        let mut laps = Self {
            drive: Drive::new(),
            scans: poses.iter().map(|p| world.scan(*p, &mut gauss)).collect(),
            prior: motion(0.21, turn),
            next: 0,
        };
        for _ in 0..3 * laps.scans.len() {
            laps.step();
        }
        laps
    }

    fn step(&mut self) -> Duration {
        let points = &self.scans[self.next % self.scans.len()];
        let prior = if self.next == 0 {
            motion(0.0, 0.0)
        } else {
            self.prior
        };
        self.next += 1;
        let (update, taken) = self.drive.step(points, &prior);
        assert!(
            update.added && update.status == PlanarStatus::Tracked,
            "step {}: {update:?}",
            self.next
        );
        taken
    }
}

fn planar_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("planar/step");
    group.sample_size(20);

    let mut laps = Laps::new();
    group.bench_function("gate_open", |b| {
        b.iter_custom(|iters| (0..iters).map(|_| laps.step()).sum())
    });

    let mut laps = Laps::new();
    let still = motion(0.0, 0.0);
    let points = laps.scans[(laps.next - 1) % laps.scans.len()].clone();
    group.bench_function("gate_closed", |b| {
        b.iter_custom(|iters| {
            // The covariance of the prior adds up while the gate is closed.
            laps.drive.odometry.reset([0.0; 3]).expect("reset");
            laps.drive.step(&points, &still);
            let exact = PlanarMotion::IDENTITY;
            let step = |_| {
                let (update, taken) = laps.drive.step(&points, &exact);
                assert!(!update.gate_open && update.status == PlanarStatus::Tracked);
                taken
            };
            (0..iters).map(step).sum()
        })
    });

    // Only walls along the way: every scan is searched for twice, the second
    // time over the widest window.
    let (corridor, mut gauss) = (World::corridor(), Gauss(5));
    let scans: Vec<_> = (0..32)
        .map(|_| corridor.scan([0.0; 3], &mut gauss))
        .collect();
    let mut drive = Drive::new();
    for i in 0..96 {
        drive.step(&scans[i % 32], &motion(0.21, 0.0));
    }
    let mut next = 0;
    group.bench_function("corridor", |b| {
        b.iter_custom(|iters| {
            let step = |_| {
                next += 1;
                let (update, taken) = drive.step(&scans[next % 32], &motion(0.21, 0.0));
                assert!(update.added);
                taken
            };
            (0..iters).map(step).sum()
        })
    });

    // The laser sees another place: the widest search at every scan.
    let mut laps = Laps::new();
    let elsewhere = World::closet().scan([0.0; 3], &mut Gauss(5));
    let exact = PlanarMotion::IDENTITY;
    for _ in 0..5 {
        laps.drive.step(&elsewhere, &exact);
    }
    group.bench_function("lost", |b| {
        b.iter_custom(|iters| {
            let step = |_| {
                let (update, taken) = laps.drive.step(&elsewhere, &exact);
                assert_eq!(update.status, PlanarStatus::Lost);
                taken
            };
            (0..iters).map(step).sum()
        })
    });
    group.finish();
}

criterion_group!(benches, planar_step);
criterion_main!(benches);
