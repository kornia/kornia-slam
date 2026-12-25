//! Fixtures for the criterion benches of the window solve and the flow step
//! (`benches/vio.rs`). Each replays a fixed synthetic stream through a live
//! window or frontend and times one frame's `Window::add_frame` or
//! `FlowFrontend::process`, the core of the odometry's `solve` and `flow`
//! intervals.

use std::time::{Duration, Instant};

use kornia_algebra::Mat3F64;
use kornia_image::{Image, ImageError, ImageSize};
use kornia_sensors::imu::{ImuBias, ImuNoise, PreintegratedImu};

use super::OdometryError;
use super::config::VioTuning;
use super::frontend::FlowFrontend;
use super::synthetic::{Gauss, HEIGHT, StereoWalk, WIDTH, camera_to_body, gravity, stereo_views};
use super::window::{FrameInput, FrameReport, ImuInterval, Observation, Window};

const IMU_SEED: u64 = 0x5eed;
const PIXEL_SEED: u64 = 0x9e37;
const WALK_SECONDS: f64 = 20.0;
/// Frames run untimed after each start, so every timed frame meets a full
/// window that marginalizes.
const WARM_UP_FRAMES: usize = 20;
const PIXEL_NOISE_PX: f64 = 0.5;

/// Frames in the flow loop: the texture moves on a circle and returns to
/// its start, so tracks survive the wrap.
const FLOW_FRAMES: usize = 32;
const FLOW_RADIUS_PX: f64 = 8.0;
const FLOW_DISPARITY_PX: f64 = 12.0;

/// Mean window landmarks and the scene points that give them on the walk.
pub const WINDOW_ARMS: [(usize, usize); 2] = [(80, 800), (150, 1500)];

/// The flow frontend's refill targets, in corners.
pub const FLOW_ARMS: [usize; 2] = [80, 150];

/// Why a bench fixture could not be built.
#[derive(Debug, thiserror::Error)]
pub enum BenchError {
    #[error(transparent)]
    Odometry(#[from] OdometryError),
    #[error(transparent)]
    Image(#[from] ImageError),
}

/// The window's per-frame work, `Window::add_frame`: prediction, landmark
/// creation, the LM solve and marginalization, on a noisy synthetic walk.
pub struct WindowBench {
    walk: StereoWalk,
    observations: Vec<Vec<Observation>>,
    tuning: VioTuning,
    window: Window,
}

impl WindowBench {
    /// The walk's scene cut to its first `points` points, which sets the
    /// window's landmark count.
    pub fn new(points: usize) -> Result<Self, BenchError> {
        let mut walk = StereoWalk::new(
            WALK_SECONDS,
            ImuBias::default(),
            Some((datasheet(), IMU_SEED)),
        );
        walk.points.truncate(points);
        let mut gauss = Gauss(PIXEL_SEED);
        let observations = (0..walk.frames())
            .map(|k| walk.observations(k, Some((&mut gauss, PIXEL_NOISE_PX))))
            .collect();
        let tuning = VioTuning::default();
        let mut bench = Self {
            window: Window::new(&tuning, stereo_views(), camera_to_body(), gravity()),
            walk,
            observations,
            tuning,
        };
        bench.cycle()?;
        Ok(bench)
    }

    /// Mean `add_frame` time over one walk. The window restarts and warms up
    /// untimed first, so every cycle times the same frames: single frames
    /// range several-fold with keyframes and marginalization.
    pub fn cycle(&mut self) -> Result<Duration, OdometryError> {
        self.restart()?;
        let timed = WARM_UP_FRAMES..self.observations.len();
        let frames = timed.len() as u32;
        let mut total = Duration::ZERO;
        for k in timed {
            total += self.add(k)?.0;
        }
        Ok(total / frames)
    }

    fn restart(&mut self) -> Result<(), OdometryError> {
        self.window = Window::new(&self.tuning, stereo_views(), camera_to_body(), gravity());
        for k in 0..WARM_UP_FRAMES {
            self.add(k)?;
        }
        Ok(())
    }

    fn add(&mut self, k: usize) -> Result<(Duration, FrameReport), OdometryError> {
        let imu = imu_into(&mut self.window, &self.walk, k, 0)?;
        let started = Instant::now();
        let report = self.window.add_frame(FrameInput {
            id: StereoWalk::id(k),
            imu: imu.map(|pim| ImuInterval {
                pim,
                measured: true,
            }),
            observations: &self.observations[k],
        })?;
        Ok((started.elapsed(), report))
    }
}

/// The frontend's per-frame work, `FlowFrontend::process`, on a textured
/// stereo pair moving in a loop.
pub struct FlowBench {
    frontend: FlowFrontend,
    pairs: Vec<[Image<u8, 1>; 2]>,
}

impl FlowBench {
    /// `corners` is the frontend's refill target per frame.
    pub fn new(corners: usize) -> Result<Self, BenchError> {
        let pairs = (0..FLOW_FRAMES)
            .map(|k| {
                let angle = std::f64::consts::TAU * k as f64 / FLOW_FRAMES as f64;
                let (dx, dy) = (FLOW_RADIUS_PX * angle.cos(), FLOW_RADIUS_PX * angle.sin());
                Ok([
                    textured_image(dx, dy)?,
                    textured_image(dx - FLOW_DISPARITY_PX, dy)?,
                ])
            })
            .collect::<Result<_, ImageError>>()?;
        let frontend = FlowFrontend::new(&VioTuning::default(), &stereo_views(), corners)
            .map_err(OdometryError::from)?;
        let mut bench = Self { frontend, pairs };
        bench.cycle()?;
        Ok(bench)
    }

    /// Mean `process` time over one loop of the pairs.
    pub fn cycle(&mut self) -> Result<Duration, OdometryError> {
        let mut total = Duration::ZERO;
        for k in 0..self.pairs.len() {
            total += self.step(k)?.0;
        }
        Ok(total / self.pairs.len() as u32)
    }

    /// Tracks pair `k`; returns the time `process` took and the left tracks.
    fn step(&mut self, k: usize) -> Result<(Duration, usize), OdometryError> {
        let [left, right] = &self.pairs[k];
        let started = Instant::now();
        // The texture only translates, so the gyro's rotation is identity.
        let observations = self
            .frontend
            .process(left, right, Some(Mat3F64::IDENTITY))?;
        let took = started.elapsed();
        Ok((took, observations.iter().filter(|o| o.camera == 0).count()))
    }
}

/// Datasheet-class IMU noise for the walk's readings.
fn datasheet() -> ImuNoise {
    ImuNoise {
        gyro_noise: 1.6968e-4,
        accel_noise: 2.0e-3,
        gyro_bias_noise: 1.9393e-5,
        accel_bias_noise: 3.0e-3,
    }
}

/// Frame `k`'s IMU interval at the newest state's bias, or `None` after
/// initializing `window` when `k` is the run's first frame `start`.
fn imu_into(
    window: &mut Window,
    walk: &StereoWalk,
    k: usize,
    start: usize,
) -> Result<Option<PreintegratedImu>, OdometryError> {
    let t = StereoWalk::time(k);
    if k == start {
        window.initialize(StereoWalk::id(k), walk.accel_at(t))?;
        return Ok(None);
    }
    let t0 = StereoWalk::time(k - 1);
    let newest = window.newest_state().ok_or(OdometryError::NotInitialized)?;
    Ok(Some(PreintegratedImu::from_measurements(
        newest.value().bias,
        datasheet(),
        walk.samples(t0, t),
        t0,
        t,
    )))
}

/// A smooth random texture as a pixel value: values on an 8 px grid,
/// bilinear between.
fn texture(x: f64, y: f64) -> u8 {
    let cell = |i: i64, j: i64| {
        let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (j as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (h >> 40) as f64 / (1u64 << 24) as f64
    };
    let (gx, gy) = (x / 8.0, y / 8.0);
    let (i, j) = (gx.floor() as i64, gy.floor() as i64);
    let (fx, fy) = (gx - i as f64, gy - j as f64);
    let top = cell(i, j) * (1.0 - fx) + cell(i + 1, j) * fx;
    let bottom = cell(i, j + 1) * (1.0 - fx) + cell(i + 1, j + 1) * fx;
    (30.0 + 200.0 * (top * (1.0 - fy) + bottom * fy)).round() as u8
}

/// The texture over the camera's image, seen shifted by `(dx, dy)` px.
fn textured_image(dx: f64, dy: f64) -> Result<Image<u8, 1>, ImageError> {
    let (width, height) = (WIDTH as usize, HEIGHT as usize);
    let data = (0..width * height)
        .map(|k| texture((k % width) as f64 - dx, (k / width) as f64 - dy))
        .collect();
    Image::new(ImageSize { width, height }, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Over the timed frames of a walk, each arm's mean landmark count is
    /// within 10 % of its label and no solve fails.
    #[test]
    fn window_arms_hold_their_landmark_counts() {
        for (landmarks, points) in WINDOW_ARMS {
            let mut bench = WindowBench::new(points).unwrap();
            bench.restart().unwrap();
            let timed = WARM_UP_FRAMES..bench.observations.len();
            let frames = timed.len() as f64;
            let mut total = 0;
            for k in timed {
                let (_, report) = bench.add(k).unwrap();
                assert!(!report.solve.is_some_and(|s| s.failed), "frame {k}");
                total += bench.window.landmark_count();
            }
            let mean = total as f64 / frames;
            let error = (mean - landmarks as f64).abs() / landmarks as f64;
            assert!(error < 0.1, "{landmarks} landmarks: mean {mean:.1}");
        }
    }

    /// Each arm keeps tracks near its refill target around the loop.
    #[test]
    fn flow_arms_hold_their_tracks() {
        for corners in FLOW_ARMS {
            let mut bench = FlowBench::new(corners).unwrap();
            for k in 0..FLOW_FRAMES {
                let tracks = bench.step(k).unwrap().1 as f64;
                assert!(tracks >= 0.9 * corners as f64, "{corners}: {tracks} tracks");
            }
        }
    }
}
