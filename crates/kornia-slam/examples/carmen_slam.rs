//! Planar lidar SLAM on a CARMEN log, scored against relations.
//!
//! `cargo run --release -p kornia-slam --example carmen_slam -- LOG [--relations FILE] [--out FILE]
//! [--no-loops] [--retire] [--buffer SCANS] [--verbose]`
//!
//! `LOG` holds `FLASER` lines: a 180 degree scan and the pose of the wheels. The relations are those
//! of Kümmerle et al., "On measuring the accuracy of SLAM algorithms" (2009): the error is the mean
//! over them, with its standard deviation. `--out` gets one `time x y yaw` line per scan. `--retire` takes old
//! keyframes out where the log comes by again (`FusionConfig::retire_covered`).

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::f64::consts::PI;
use std::fmt::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;
use kornia_slam::fusion::{EdgeKind, FusionConfig, FusionRunner, KeyframeId, Retired};
use kornia_slam::planar::{LoopRefusal, LoopSearch, PlanarScan, PlanarStatus};

type Res<T> = Result<T, Box<dyn Error>>;

/// Ranges from here on are no return, metres.
const MAX_RANGE: f64 = 40.0;
/// Wheel noise as a random walk: standard deviations over one metre, and over
/// one radian for the turn.
const WHEEL_DISTANCE: f64 = 0.05;
const WHEEL_TURN: f64 = 0.05;
const WHEEL_TURN_PER_METRE: f64 = 0.03;
/// Metres and radians, over any motion: the resolution of the log.
const WHEEL_FLOOR: f64 = 1e-4;

struct Args {
    log: PathBuf,
    relations: Option<PathBuf>,
    out: Option<PathBuf>,
    loops: bool,
    retire: bool,
    buffer: Option<usize>,
    verbose: bool,
}

fn args() -> Res<Args> {
    let mut out = Args {
        log: PathBuf::new(),
        relations: None,
        out: None,
        loops: true,
        retire: false,
        buffer: None,
        verbose: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--relations" => out.relations = Some(value()?.into()),
            "--out" => out.out = Some(value()?.into()),
            "--buffer" => out.buffer = Some(value()?.parse()?),
            "--no-loops" => out.loops = false,
            "--retire" => out.retire = true,
            "--verbose" => out.verbose = true,
            log if !log.starts_with("--") => out.log = log.into(),
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    if out.log.as_os_str().is_empty() {
        return Err("give a CARMEN log".into());
    }
    Ok(out)
}

/// One `FLASER n r1..rn x y th odom_x odom_y odom_th time ...` line. The scan
/// gets `order` as its time: the stamps of some logs jump back, while the lines
/// follow the drive.
fn parse(line: &str, order: usize) -> Option<(PlanarScan, [f64; 3], f64)> {
    let mut words = line.strip_prefix("FLASER ")?.split_whitespace();
    let beams: usize = words.next()?.parse().ok()?;
    let mut numbers = words.map_while(|word| word.parse::<f64>().ok());
    let ranges: Vec<f64> = numbers.by_ref().take(beams).collect();
    let rest: Vec<f64> = numbers.take(7).collect();
    if beams < 2 || ranges.len() < beams || !rest.get(3..7)?.iter().all(|v| v.is_finite()) {
        return None;
    }
    let points = ranges
        .iter()
        .enumerate()
        .filter(|(_, range)| **range > 0.05 && **range < MAX_RANGE)
        .map(|(beam, range)| {
            let (s, c) = (PI * (beam as f64 / (beams - 1) as f64 - 0.5)).sin_cos();
            [range * c, range * s]
        })
        .collect();
    let scan = PlanarScan::new(order as f64, points, beams);
    Some((scan, [rest[3], rest[4], rest[5]], rest[6]))
}

fn wheel_motion(from: [f64; 3], to: [f64; 3]) -> PlanarMotion {
    let (s, c) = from[2].sin_cos();
    let (x, y) = (to[0] - from[0], to[1] - from[1]);
    let turn = (to[2] - from[2]).sin().atan2((to[2] - from[2]).cos());
    let distance = x.hypot(y);
    let shift = WHEEL_DISTANCE.powi(2) * distance + WHEEL_FLOOR.powi(2);
    let yaw = WHEEL_TURN.powi(2) * turn.abs()
        + WHEEL_TURN_PER_METRE.powi(2) * distance
        + WHEEL_FLOOR.powi(2);
    PlanarMotion {
        delta: [c * x + s * y, c * y - s * x, turn],
        covariance: Mat3F64::from_diagonal(Vec3F64::new(shift, shift, yaw)),
    }
}

fn planar_of(pose: &Pose3d) -> [f64; 3] {
    let forward = pose.rotation.x_axis;
    [
        pose.translation.x,
        pose.translation.y,
        forward.y.atan2(forward.x),
    ]
}

/// Mean and standard deviation.
fn spread(values: &[f64]) -> (f64, f64) {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

/// Errors, metres and degrees, of the relations `t1 t2 x y z roll pitch yaw`
/// between scans of `trajectory`.
fn relation_errors(text: &str, trajectory: &[(f64, [f64; 3])]) -> (Vec<f64>, Vec<f64>) {
    let at = |time: f64| {
        let next = trajectory.partition_point(|(t, _)| *t < time);
        [next.wrapping_sub(1), next]
            .into_iter()
            .filter_map(|i| trajectory.get(i))
            .min_by(|a, b| (a.0 - time).abs().total_cmp(&(b.0 - time).abs()))
            .filter(|(t, _)| (t - time).abs() < 1e-3)
            .map(|&(_, pose)| pose)
    };
    let (mut metres, mut degrees) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let v: Vec<f64> = line
            .split_whitespace()
            .map_while(|word| word.parse().ok())
            .collect();
        let [t1, t2, x, y, _, _, _, yaw] = v[..] else {
            continue;
        };
        let (Some(a), Some(b)) = (at(t1), at(t2)) else {
            continue;
        };
        let [rx, ry, ryaw] = wheel_motion(a, b).delta;
        metres.push((rx - x).hypot(ry - y));
        let turn = ryaw - yaw;
        degrees.push(turn.sin().atan2(turn.cos()).abs().to_degrees());
    }
    (metres, degrees)
}

fn print_times(name: &str, mut times: Vec<Duration>) {
    times.sort_unstable();
    let at = |share: f64| times.get((share * times.len() as f64) as usize);
    let (Some(half), Some(most), Some(worst)) = (at(0.5), at(0.99), times.last()) else {
        return;
    };
    let total: Duration = times.iter().sum();
    println!(
        "{name}: {} runs, p50 {half:.1?}, p99 {most:.1?}, worst {worst:.1?}, total {total:.1?}",
        times.len()
    );
}

/// How well the edges agree with the graph: a squared error per direction of 1
/// is what their information promises.
fn print_fits(runner: &FusionRunner) -> Res<()> {
    let mut fits = BTreeMap::<&str, Vec<f64>>::new();
    for (id, edge) in runner.graph().edges() {
        // Wheels hold the height too.
        let name = match (edge.kind, edge.information[(2, 2)] > 0.0) {
            (EdgeKind::Loop, _) => "loops",
            (EdgeKind::Condensed, _) => "condensed",
            (_, true) => "wheels",
            _ => "scans",
        };
        let fit = runner.graph().edge_fit(id)?;
        let per_direction = fit.squared_error / fit.rank.max(1) as f64;
        fits.entry(name).or_default().push(per_direction);
    }
    for (name, mut fits) in fits {
        fits.sort_by(f64::total_cmp);
        println!(
            "squared error per direction, {name}: {} edges, median {:.2}, mean {:.2}, worst {:.1}",
            fits.len(),
            fits[fits.len() / 2],
            spread(&fits).0,
            fits[fits.len() - 1]
        );
    }
    Ok(())
}

fn name_of(search: &LoopSearch) -> &'static str {
    match search {
        LoopSearch::Closed(_) => "closed",
        LoopSearch::Refused(reason) => match reason {
            LoopRefusal::NoCandidate => "no candidate",
            LoopRefusal::TooUncertain => "too uncertain",
            LoopRefusal::LowResponse(_) => "low response",
            LoopRefusal::Ambiguous => "ambiguous",
            LoopRefusal::OnBorder => "on border",
            LoopRefusal::NotFixed => "not fixed",
            LoopRefusal::Inconsistent(_) => "inconsistent",
            _ => "other",
        },
    }
}

fn print_search(time: f64, id: KeyframeId, search: &LoopSearch) {
    match search {
        LoopSearch::Closed(found) => println!(
            "{time:.2}: {} closed to {}, response {:.2}, squared error {:.1}",
            id.index, found.edge.from.index, found.response, found.squared_error
        ),
        LoopSearch::Refused(LoopRefusal::NoCandidate) => {}
        LoopSearch::Refused(reason) => println!("{time:.2}: {} refused, {reason:?}", id.index),
    }
}

/// The poses of all scans, corrected with the keyframes they hang on.
struct Trajectory(Vec<(f64, KeyframeId, Pose3d)>);

impl Trajectory {
    fn corrected(&self, runner: &FusionRunner) -> Vec<(f64, [f64; 3])> {
        let pose = |&(time, keyframe, relative): &(f64, KeyframeId, Pose3d)| {
            let anchor = runner.graph().pose(keyframe)?;
            Some((time, planar_of(&anchor.compose(&relative))))
        };
        self.0.iter().filter_map(pose).collect()
    }

    /// Hangs what hung on keyframes that are gone on the ones in their place.
    fn rehang(&mut self, retired: &[Retired]) {
        let heirs: HashMap<_, _> = retired.iter().map(|r| (r.keyframe, r)).collect();
        for (_, keyframe, relative) in &mut self.0 {
            if let Some(retired) = heirs.get(keyframe) {
                *keyframe = retired.heir;
                *relative = retired.heir_from_keyframe.compose(relative);
            }
        }
    }
}

#[derive(Default)]
struct Counts {
    refused: usize,
    held: usize,
    lost: usize,
    closed: usize,
    dropped: usize,
    searches: BTreeMap<&'static str, usize>,
}

fn main() -> Res<()> {
    let args = args()?;
    let mut config = FusionConfig::default();
    config.retire_covered = args.retire;
    if let Some(buffer) = args.buffer {
        config.planar.buffer_scans = buffer;
    }
    if !args.loops {
        config.loops = None;
    }
    let mut runner = FusionRunner::new(config)?;

    let mut trajectory = Trajectory(Vec::new());
    let mut counts = Counts::default();
    let (mut scan_times, mut task_times) = (Vec::new(), Vec::new());
    let (mut last_wheels, mut last_keyframe) = (None, None);
    for (order, line) in std::fs::read_to_string(&args.log)?.lines().enumerate() {
        let Some((scan, wheels, stamp)) = parse(line, order) else {
            continue;
        };
        let motion = wheel_motion(last_wheels.unwrap_or(wheels), wheels);
        let started = Instant::now();
        let Ok(update) = runner.process_scan(&scan, &motion) else {
            counts.refused += 1;
            continue;
        };
        scan_times.push(started.elapsed());
        last_wheels = Some(wheels);
        match update.planar.status {
            PlanarStatus::Lost => counts.lost += 1,
            PlanarStatus::HoldingPrior => counts.held += 1,
            _ => {}
        }
        last_keyframe = update.planar.keyframe.or(last_keyframe);
        let Some(keyframe) = last_keyframe else {
            continue;
        };
        let anchor = runner.graph().pose(keyframe).ok_or("no keyframe pose")?;
        let relative = anchor.inverse().compose(&update.pose);
        trajectory.0.push((stamp, keyframe, relative));

        let Some(task) = runner.loop_task() else {
            continue;
        };
        let started = Instant::now();
        let result = match task.run() {
            Ok(result) => result,
            Err(error) => {
                println!("{stamp:.2}: {error}");
                continue;
            }
        };
        task_times.push(started.elapsed());
        for (id, search) in &result.searches {
            *counts.searches.entry(name_of(search)).or_default() += 1;
            if args.verbose {
                print_search(stamp, *id, search);
            }
        }
        if let Some(correction) = runner.apply(result)? {
            counts.closed += correction.closed;
            counts.dropped += correction.dropped;
            trajectory.rehang(runner.retired());
            if args.verbose {
                println!("{stamp:.2}: {correction:?}");
            }
        }
    }

    let mut trajectory = trajectory.corrected(&runner);
    trajectory.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!(
        "{} scans ({} refused, {} held, {} lost), {} keyframes, {} loops closed, {} dropped later, searches {:?}",
        trajectory.len(),
        counts.refused,
        counts.held,
        counts.lost,
        runner.keyframes().len(),
        counts.closed,
        counts.dropped,
        counts.searches
    );
    print_fits(&runner)?;
    print_times("scan step", scan_times);
    print_times("loop task", task_times);
    if let Some(path) = &args.out {
        let mut text = String::new();
        for (time, [x, y, yaw]) in &trajectory {
            writeln!(text, "{time:.6} {x:.9} {y:.9} {yaw:.9}")?;
        }
        std::fs::write(path, text)?;
    }
    if let Some(path) = &args.relations {
        let (metres, degrees) = relation_errors(&std::fs::read_to_string(path)?, &trajectory);
        let squared = |v: &[f64]| spread(&v.iter().map(|e| e * e).collect::<Vec<_>>());
        for (name, errors) in [("translation, m", &metres), ("rotation, deg", &degrees)] {
            let ((mean, deviation), (mean2, deviation2)) = (spread(errors), squared(errors));
            println!(
                "{name}: absolute {mean:.4} ± {deviation:.4}, squared {mean2:.4} ± {deviation2:.4}, {} relations",
                errors.len()
            );
        }
    }
    Ok(())
}
