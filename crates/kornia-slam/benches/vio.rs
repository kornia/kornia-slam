//! Mean per-frame cost of the VIO window solve (at 80 and 150 window
//! landmarks) and flow step (at 80 and 150 corners). Each iteration is one
//! fixed cycle of frames, so every sample times the same work.
//! Run with `cargo bench -p kornia-slam --features bench --bench vio`.

use std::time::Duration;

use criterion::{BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main};
use kornia_slam::odometry::bench::{FLOW_ARMS, FlowBench, WINDOW_ARMS, WindowBench};

fn window_solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("vio/window_solve");
    // One cycle is a whole walk, one to three seconds.
    group
        .sampling_mode(SamplingMode::Flat)
        .sample_size(10)
        .measurement_time(Duration::from_secs(30));
    for (landmarks, points) in WINDOW_ARMS {
        let mut bench = WindowBench::new(points).expect("window fixture");
        group.bench_function(BenchmarkId::from_parameter(landmarks), |b| {
            b.iter_custom(|iters| {
                (0..iters)
                    .map(|_| bench.cycle().expect("window cycle"))
                    .sum::<Duration>()
            })
        });
    }
    group.finish();
}

fn flow_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("vio/flow_step");
    group.sampling_mode(SamplingMode::Flat);
    for corners in FLOW_ARMS {
        let mut bench = FlowBench::new(corners).expect("flow fixture");
        group.bench_function(BenchmarkId::from_parameter(corners), |b| {
            b.iter_custom(|iters| {
                (0..iters)
                    .map(|_| bench.cycle().expect("flow cycle"))
                    .sum::<Duration>()
            })
        });
    }
    group.finish();
}

criterion_group!(benches, window_solve, flow_step);
criterion_main!(benches);
