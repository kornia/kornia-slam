//! Sliding-window odometry: a Basalt-style fixed-lag smoother over the
//! rectified stereo pair, with or without an IMU.
//!
//! [`SlidingWindowOdometry`] owns its IMU queue, a two-camera flow frontend
//! and the window, and reads nothing but its inputs. [`VioSystem`] runs it
//! as the `pipeline: Vio(..)` of a system configuration.

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
mod config;
mod frontend;
mod init;
mod keyframes;
mod landmarks;
mod linearize;
mod marginalize;
mod motion;
mod moving_start;
mod solve;
mod state;
#[cfg(any(test, feature = "bench"))]
#[cfg_attr(not(test), allow(dead_code))]
mod synthetic;
mod system;
#[cfg(test)]
mod tests;
mod window;

pub use config::{
    OdometryImuNoise, VioInitialization, VioPipeline, VioTuning, VisualJacobians, corners_per_frame,
};
pub use moving_start::StartError;
pub use system::{VioError, VioSystem};

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use kornia_image::{Image, ImageSize};
use kornia_sensors::SensorRig;
use kornia_sensors::imu::{GRAVITY_MAGNITUDE, ImuBias, ImuMeasurement, ImuNoise, PreintegratedImu};

use crate::inertial::nav_state::FrameNavState;
use crate::tracking::flow_pool::FlowPoolError;
use crate::tracking::optical_flow::TrackSetError;
use frontend::FlowFrontend;
use motion::coast;
use moving_start::{MovingStart, SolvedStart, StartFrame};
use state::FrameId;
use window::{FrameInput, FrameReport, ImuInterval, Observation, StereoView, Window};

/// IMU samples kept behind the latest frame, s.
const IMU_KEEP_SEC: f64 = 1.0;

/// Farthest an IMU sample may be from a time it stands for, s: beyond is a gap.
const MAX_HOLD_SEC: f64 = 0.025;
/// Most IMU samples queued: 20 s at 1 kHz, so a stream without frames or
/// one far ahead of them stays bounded.
const MAX_IMU_SAMPLES: usize = 20_000;

/// Why a frame got no estimate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OdometryError {
    #[error("the frame timestamp is not finite")]
    NonFiniteTimestamp,
    #[error(
        "image is {}x{}, its calibration is {}x{}",
        image.width, image.height, calibrated.width, calibrated.height
    )]
    ImageSize {
        image: ImageSize,
        calibrated: ImageSize,
    },
    #[error("the window is not initialized")]
    NotInitialized,
    #[error("no finite accelerometer sample to start from")]
    NoGravity,
    /// `initialization: Inertial` holds the estimates back until the frames
    /// have checked the window's start.
    #[error("{frames} frames do not determine the first state yet")]
    Initializing { frames: usize },
    #[error("no IMU interval between the frames")]
    ImuGap,
    /// Without IMU samples, on the first frame or for longer than the motion
    /// model may carry the pose.
    #[error("too few landmarks in view to hold the pose without IMU samples")]
    TooFewLandmarks,
    #[error("a state or the prior is not finite")]
    NonFinite,
    #[error("a prior variable is not in the window")]
    PriorOutsideWindow,
    #[error("the marginal prior is not finite or not a marginal")]
    Marginalization,
    #[error(transparent)]
    Flow(#[from] FlowPoolError),
    #[error(transparent)]
    Tracks(#[from] TrackSetError),
}

/// How `initialization: Inertial` started the window.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum WindowStart {
    /// From the solved state. `velocity_sigma` is the standard deviation of
    /// its velocity, m/s, conditional on the IMU and independent pixel
    /// errors. Correlated tracks and integration errors can make it optimistic.
    Inertial { velocity_sigma: f64 },
    /// At rest, and the solved state agrees with where the window is by now.
    Confirmed,
    /// At rest, unchecked: the frames gave no state.
    Rest(StartError),
}

/// The estimate after one frame: the newest state of the window.
#[derive(Debug, Clone, Copy)]
pub struct OdometryOutput {
    pub timestamp_sec: f64,
    /// World to left camera. With an IMU the world is z-up and its origin is
    /// the first body position; without one the world is the first left camera
    /// frame, so its z axis is not up.
    pub pose_world_to_cam: Pose3d,
    /// World frame, m/s; `None` without an IMU.
    pub velocity_world: Option<Vec3F64>,
    /// `None` without an IMU.
    pub bias: Option<ImuBias>,
    pub keyframe: bool,
    pub optimized: bool,
    /// Counts the window's restarts: each starts a new world at the origin,
    /// so poses of different segments are not comparable.
    pub segment: u32,
    /// Landmarks in the window after the frame.
    pub landmarks: usize,
    /// The frame's flow observations, left and right camera.
    pub observations: [usize; 2],
    /// Visual rows of the last accepted linearization, left and right.
    pub rows: [usize; 2],
}

/// Count, sum and largest value of a per-frame duration, ms.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TimingStats {
    pub count: u64,
    pub sum_ms: f64,
    pub max_ms: f64,
}

impl TimingStats {
    fn add(&mut self, d: Duration) {
        let ms = d.as_secs_f64() * 1e3;
        self.count += 1;
        self.sum_ms += ms;
        self.max_ms = self.max_ms.max(ms);
    }

    pub fn mean_ms(&self) -> f64 {
        OdometryCounters::mean(self.sum_ms, self.count)
    }
}

/// Run totals of the estimator.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct OdometryCounters {
    pub frames: u64,
    pub poses: u64,
    pub keyframes: u64,
    pub solves: u64,
    pub solve_failures: u64,
    pub resets: u64,
    /// Frame intervals that the IMU samples do not cover.
    pub imu_gaps: u64,
    /// Windows `initialization: Inertial` started again from the solved state,
    /// and those it left as they started, at rest.
    pub inertial_starts: u64,
    pub inertial_fallbacks: u64,
    /// How the latest successful segment started under `initialization: Inertial`.
    pub last_start: Option<WindowStart>,
    pub attempts: u64,
    pub rejected_steps: u64,
    pub landmarks_sum: u64,
    pub rows_left_sum: u64,
    pub rows_right_sum: u64,
    pub stereo_links: u64,
    pub fb_rejects: u64,
    pub row_gate_rejects: u64,
    /// Forward solves or survivor-filter rejects (the 60 px cap among them).
    pub movement_rejects: u64,
    pub landmarks_fixed: u64,
    pub marg_pinv: u64,
    /// Marginalizations whose landmarks were left out because they made the
    /// marginalized block indefinite.
    pub marg_indefinite: u64,
    pub imu_chi2_nav_sum: f64,
    pub bias_walk_chi2_sum: f64,
    pub chi2_count: u64,
    /// Each IMU edge's `r_navᵀ Ω r_nav / 9` as it enters the prior
    /// (`imu_chi2_nav` reads the newest edge, which the newest state absorbs).
    pub imu_chi2_marg_sum: f64,
    pub imu_chi2_marg_count: u64,
    pub visual_chi2_sum: f64,
    pub visual_chi2_count: u64,
    /// Flow, of every frame that reached the window.
    pub flow: TimingStats,
    /// Window step, of every frame with an estimate.
    pub solve: TimingStats,
    /// Flow and window step, of every frame with an estimate.
    pub total: TimingStats,
}

impl OdometryCounters {
    fn mean(sum: f64, count: u64) -> f64 {
        if count == 0 { 0.0 } else { sum / count as f64 }
    }

    pub fn iterations_mean(&self) -> f64 {
        Self::mean(self.attempts as f64, self.solves)
    }

    pub fn landmarks_mean(&self) -> f64 {
        Self::mean(self.landmarks_sum as f64, self.frames)
    }

    pub fn rows_left_mean(&self) -> f64 {
        Self::mean(self.rows_left_sum as f64, self.solves)
    }

    pub fn rows_right_mean(&self) -> f64 {
        Self::mean(self.rows_right_sum as f64, self.solves)
    }

    pub fn imu_chi2_nav(&self) -> f64 {
        Self::mean(self.imu_chi2_nav_sum, self.chi2_count)
    }

    pub fn imu_chi2_marg(&self) -> f64 {
        Self::mean(self.imu_chi2_marg_sum, self.imu_chi2_marg_count)
    }

    pub fn bias_walk_chi2(&self) -> f64 {
        Self::mean(self.bias_walk_chi2_sum, self.chi2_count)
    }

    pub fn visual_chi2(&self) -> f64 {
        Self::mean(self.visual_chi2_sum, self.visual_chi2_count)
    }
}

/// The sliding-window odometry, run on the calling thread: feed IMU samples
/// with [`Self::push_imu`] and each rectified stereo pair with
/// [`Self::process_pair`].
pub struct SlidingWindowOdometry {
    noise: ImuNoise,
    /// `T_BC` of the left camera, `None` without an IMU.
    t_bc: Option<Pose3d>,
    imu: VecDeque<ImuMeasurement>,
    frontend: FlowFrontend,
    window: Window,
    initialization: VioInitialization,
    /// The window's frames so far while its start is unchecked, else empty.
    waiting: Vec<StartFrame>,
    /// Timestamp (s) of the newest frame in the window.
    last: Option<f64>,
    /// Restarts of the window after its first start.
    segment: u32,
    started: bool,
    observations: Vec<Observation>,
    counters: OdometryCounters,
}

impl SlidingWindowOdometry {
    /// The estimator for `rig`, `None` unless the rig is a rectified stereo
    /// pair (`SensorRig::rectified_stereo_baseline_m`). Camera 0 is the left
    /// (primary) camera. A rig without an IMU is estimated from the images
    /// alone.
    pub fn new(config: &VioPipeline, rig: &SensorRig) -> Result<Option<Self>, OdometryError> {
        if rig.rectified_stereo_baseline_m().is_none() {
            return Ok(None);
        }
        let [left, right] = rig.cameras() else {
            return Ok(None);
        };
        let view = |c: &kornia_sensors::RigCamera| StereoView {
            camera: c.pinhole(),
            // The size both images of a frame are checked against.
            size: left.size,
            camera_from_primary: c.primary_from_camera.inverse(),
        };
        let noise = match config.imu_noise {
            OdometryImuNoise::Rig => rig.imu_noise(),
            OdometryImuNoise::Explicit(noise) => noise,
        };
        let tuning = VioTuning {
            visual_jacobians: config.visual_jacobians,
            ..config.tuning
        };
        let corners = corners_per_frame(left.size, tuning.detection_grid_px);
        let mut odometry = Self::from_views(
            &tuning,
            [view(left), view(right)],
            rig.camera_to_body(),
            noise,
            corners,
        )?;
        odometry.initialization = config.initialization;
        Ok(Some(odometry))
    }

    fn from_views(
        tuning: &VioTuning,
        cameras: [StereoView; 2],
        t_bc: Option<Pose3d>,
        noise: ImuNoise,
        corners: usize,
    ) -> Result<Self, OdometryError> {
        let gravity = Vec3F64::new(0.0, 0.0, -GRAVITY_MAGNITUDE);
        Ok(Self {
            noise,
            t_bc,
            imu: VecDeque::new(),
            frontend: FlowFrontend::new(tuning, &cameras, corners)?,
            window: Window::new(tuning, cameras, t_bc.unwrap_or(Pose3d::IDENTITY), gravity),
            initialization: VioInitialization::default(),
            waiting: Vec::new(),
            last: None,
            segment: 0,
            started: false,
            observations: Vec::new(),
            counters: OdometryCounters::default(),
        })
    }

    /// Queues IMU samples (body frame, timestamps in s, increasing). Keeps
    /// one second behind the latest frame, or behind the first of those that
    /// check the window's start, and at most 20 000 samples. Over an
    /// interval without samples the window goes on at its last speed and turn
    /// rate, held by the images. Samples for a rig without an IMU are ignored.
    pub fn push_imu(&mut self, samples: &[ImuMeasurement]) {
        if self.t_bc.is_none() {
            return;
        }
        self.imu
            .extend(samples.iter().filter(|s| s.timestamp.is_finite()).copied());
        if let Some(last) = self.last {
            self.prune_imu(last);
        }
        let surplus = self.imu.len().saturating_sub(MAX_IMU_SAMPLES);
        self.imu.drain(..surplus);
    }

    pub fn counters(&self) -> &OdometryCounters {
        &self.counters
    }

    /// The first accelerometer reading at or after `t`, else the newest before
    /// it, if near enough to stand for `t`.
    fn accel_at(&self, t: f64) -> Option<Vec3F64> {
        let after = self.imu.iter().find(|s| s.timestamp >= t);
        after
            .into_iter()
            .chain(newest_sample(&self.imu, t))
            .find(|s| (s.timestamp - t).abs() <= MAX_HOLD_SEC)
            .map(|s| s.accel)
    }

    /// One rectified stereo pair at `timestamp_sec`: tracks it, adds it to
    /// the window and returns the newest state.
    pub fn process_pair(
        &mut self,
        timestamp_sec: f64,
        left: &Image<u8, 1>,
        right: &Image<u8, 1>,
    ) -> Result<OdometryOutput, OdometryError> {
        if !timestamp_sec.is_finite() {
            return Err(OdometryError::NonFiniteTimestamp);
        }
        let calibrated = self.window.cameras[0].size;
        for image in [left.size(), right.size()] {
            if image != calibrated {
                return Err(OdometryError::ImageSize { image, calibrated });
            }
        }
        let started = Instant::now();
        self.counters.frames += 1;
        let imu = self.preintegrate(timestamp_sec);
        // R_cur_prev of the left camera: R_cb ΔRᵀ R_bc.
        let rotation = imu.as_ref().zip(self.t_bc).map(|(imu, t_bc)| {
            t_bc.rotation.transpose() * imu.pim.delta_rotation.transpose() * t_bc.rotation
        });
        self.observations.clear();
        self.observations
            .extend_from_slice(self.frontend.process(left, right, rotation)?);
        let flow_done = Instant::now();
        self.counters.flow.add(flow_done - started);
        self.update_frontend_counts();

        let observations = std::mem::take(&mut self.observations);
        let result = self.add_frame(timestamp_sec, imu, &observations);
        self.observations = observations;
        let report = result?;
        let done = Instant::now();
        self.counters.solve.add(done - flow_done);
        self.counters.total.add(done - started);
        self.record(&report);
        if !self.waiting.is_empty() {
            let frames = self.waiting.len();
            return Err(OdometryError::Initializing { frames });
        }
        self.output(timestamp_sec, &report)
    }

    /// The IMU from the newest frame to `timestamp_sec`; `None` before the
    /// first frame and without an IMU. The window coasts over an interval that
    /// the samples do not cover (`from_measurements` would hold the last one).
    fn preintegrate(&mut self, timestamp_sec: f64) -> Option<ImuInterval> {
        let (t0, bias) = (self.last?, self.window.newest_state()?.value().bias);
        if longest_hold(&self.imu, t0, timestamp_sec) > MAX_HOLD_SEC {
            let pim = coast(&self.window, timestamp_sec - t0, self.noise)?;
            self.counters.imu_gaps += 1;
            return Some(ImuInterval {
                pim,
                measured: false,
            });
        }
        let samples = self.imu.make_contiguous();
        Some(ImuInterval {
            pim: integrate(samples, bias, self.noise, t0, timestamp_sec),
            measured: true,
        })
    }

    /// Adds a frame's observations with the IMU since the last one (`None` for
    /// the first frame and without an IMU), restarting the window at this
    /// frame whenever the window refuses it. A failed restart empties the
    /// window.
    fn add_frame(
        &mut self,
        timestamp_sec: f64,
        imu: Option<ImuInterval>,
        observations: &[Observation],
    ) -> Result<FrameReport, OdometryError> {
        let id = (timestamp_sec * 1e9).round() as FrameId;
        let result = if imu.is_some() || (self.t_bc.is_none() && self.last.is_some()) {
            let added = self.window.add_frame(FrameInput {
                id,
                imu,
                observations,
            });
            added.and_then(|report| self.check_start(id, timestamp_sec, observations, report))
        } else {
            self.start(id, timestamp_sec, observations)
        };
        let result = match result {
            Err(_) if self.last.is_some() => {
                self.counters.resets += 1;
                self.start(id, timestamp_sec, observations)
            }
            other => other,
        };
        self.counters.marg_indefinite = self.window.indefinite_marginals();
        let report = match result {
            Ok(report) => report,
            Err(error) => {
                self.window.clear();
                self.waiting.clear();
                self.last = None;
                return Err(error);
            }
        };
        self.last = Some(timestamp_sec);
        self.prune_imu(timestamp_sec);
        Ok(report)
    }

    /// Starts the window at this frame, at rest (`sqrt_keypoint_vio.cpp:185-220`).
    /// Under `Inertial` its estimates wait for [`Self::check_start`].
    fn start(
        &mut self,
        id: FrameId,
        timestamp_sec: f64,
        observations: &[Observation],
    ) -> Result<FrameReport, OdometryError> {
        if self.t_bc.is_some() {
            let accel = self
                .accel_at(timestamp_sec)
                .ok_or(OdometryError::NoGravity)?;
            self.window.initialize(id, accel)?;
        } else {
            self.window.initialize_without_imu(id);
        }
        let report = self.window.add_frame(FrameInput {
            id,
            imu: None,
            observations,
        })?;
        if self.started {
            self.segment += 1;
        }
        self.started = true;
        self.waiting.clear();
        if self.initialization == VioInitialization::Inertial && self.t_bc.is_some() {
            self.wait(id, timestamp_sec, observations);
        }
        Ok(report)
    }

    fn wait(&mut self, id: FrameId, timestamp_sec: f64, observations: &[Observation]) {
        self.waiting.push(StartFrame {
            id,
            timestamp_sec,
            observations: observations.to_vec(),
        });
    }

    /// Adds a frame to those that wait, if any do, and ends the wait once they
    /// determine the first state or never will. A window that they refute
    /// starts again from that state and runs through them; any other goes on
    /// as it is.
    fn check_start(
        &mut self,
        id: FrameId,
        timestamp_sec: f64,
        observations: &[Observation],
        report: FrameReport,
    ) -> Result<FrameReport, OdometryError> {
        if self.waiting.is_empty() {
            return Ok(report);
        }
        self.wait(id, timestamp_sec, observations);
        let Some(solved) = self.solve_start() else {
            return Ok(report);
        };
        let frames = std::mem::take(&mut self.waiting);
        let (start, report) = match solved {
            Ok(solved) if solved.refutes_window => (
                WindowStart::Inertial {
                    velocity_sigma: solved.velocity_sigma,
                },
                self.replay(&frames, solved.state)?,
            ),
            Ok(_) => (WindowStart::Confirmed, report),
            Err(reason) => (WindowStart::Rest(reason), report),
        };
        match start {
            WindowStart::Inertial { .. } => self.counters.inertial_starts += 1,
            _ => self.counters.inertial_fallbacks += 1,
        }
        self.counters.last_start = Some(start);
        Ok(report)
    }

    /// Starts the window from `state` at the first of `frames` and runs it
    /// through them all.
    fn replay(
        &mut self,
        frames: &[StartFrame],
        state: FrameNavState,
    ) -> Result<FrameReport, OdometryError> {
        self.window.initialize_at(frames[0].id, state);
        let mut report = self.window.add_frame(FrameInput {
            id: frames[0].id,
            imu: None,
            observations: &frames[0].observations,
        })?;
        for pair in frames.windows(2) {
            self.last = Some(pair[0].timestamp_sec);
            let imu = self.preintegrate(pair[1].timestamp_sec);
            report = self.window.add_frame(FrameInput {
                id: pair[1].id,
                imu,
                observations: &pair[1].observations,
            })?;
        }
        Ok(report)
    }

    /// The first state from the waiting frames, or why there is none once
    /// more of them would not help; `None` to wait for the next one.
    fn solve_start(&mut self) -> Option<Result<SolvedStart, StartError>> {
        let (frames, t_bc) = (&self.waiting, self.t_bc?);
        let window = self.window.newest_state()?.value();
        let [least, most] = VioInitialization::START_FRAMES;
        let gap = frames.windows(2).any(|pair| {
            longest_hold(&self.imu, pair[0].timestamp_sec, pair[1].timestamp_sec) > MAX_HOLD_SEC
        });
        if gap {
            return Some(Err(StartError::ImuGap));
        }
        if frames.len() < least {
            return None;
        }
        let last = frames.len() >= most;
        let solved = MovingStart {
            frames,
            imu: self.imu.make_contiguous(),
            noise: self.noise,
            cameras: &self.window.cameras,
            t_bc,
            tuning: &self.window.tuning,
            window_velocity: t_bc.rotation * (window.pose_cw.rotation * window.velocity),
        }
        .solve(last);
        (solved.is_ok() || last).then_some(solved)
    }

    /// Drops the samples that neither the frames after `newest` nor those that
    /// wait need.
    fn prune_imu(&mut self, newest: f64) {
        let first = self.waiting.first().map_or(newest, |f| f.timestamp_sec);
        let cutoff = first - IMU_KEEP_SEC;
        while self.imu.front().is_some_and(|s| s.timestamp < cutoff) {
            self.imu.pop_front();
        }
    }

    fn update_frontend_counts(&mut self) {
        let counts = self.frontend.counts();
        self.counters.stereo_links = counts.stereo_links;
        self.counters.fb_rejects = counts.fb_rejects;
        self.counters.row_gate_rejects = counts.row_gate_rejects;
        self.counters.movement_rejects = counts.flow_failures;
    }

    fn record(&mut self, report: &FrameReport) {
        let c = &mut self.counters;
        c.keyframes += u64::from(report.keyframe);
        c.landmarks_sum += self.window.landmark_count() as u64;
        c.marg_pinv += u64::from(report.pseudo_inverse);
        if let Some(solve) = report.solve {
            c.solves += 1;
            c.solve_failures += u64::from(solve.failed);
            c.attempts += solve.attempts as u64;
            c.rejected_steps += solve.rejected as u64;
            c.landmarks_fixed += solve.landmarks_fixed as u64;
            c.rows_left_sum += solve.rows[0] as u64;
            c.rows_right_sum += solve.rows[1] as u64;
            let rows = solve.rows[0] + solve.rows[1];
            if rows > 0 {
                c.visual_chi2_sum += solve.vision_cost / rows as f64;
                c.visual_chi2_count += 1;
            }
        }
        if let (Some(nav), Some(bias)) = (report.imu_chi2_nav, report.bias_walk_chi2) {
            c.imu_chi2_nav_sum += nav;
            c.bias_walk_chi2_sum += bias;
            c.chi2_count += 1;
        }
        c.imu_chi2_marg_sum += report.imu_chi2_marg.iter().sum::<f64>();
        c.imu_chi2_marg_count += report.imu_chi2_marg.len() as u64;
    }

    fn output(
        &mut self,
        timestamp_sec: f64,
        report: &FrameReport,
    ) -> Result<OdometryOutput, OdometryError> {
        let pose_world_to_cam = self
            .window
            .newest()
            .and_then(|id| self.window.frame_pose(id))
            .ok_or(OdometryError::NotInitialized)?;
        let state = self.window.newest_state().map(|state| state.value());
        self.counters.poses += 1;
        Ok(OdometryOutput {
            timestamp_sec,
            pose_world_to_cam,
            velocity_world: state.map(|s| s.velocity),
            bias: state.map(|s| s.bias),
            keyframe: report.keyframe,
            optimized: report.optimized,
            segment: self.segment,
            landmarks: self.window.landmark_count(),
            observations: [0u8, 1]
                .map(|c| self.observations.iter().filter(|o| o.camera == c).count()),
            rows: report.solve.map_or([0; 2], |s| s.rows),
        })
    }
}

/// The samples' motion over `[t0, t1]` at `bias`; the newest sample before an
/// interval without one of its own stands for it.
fn integrate(
    samples: &[ImuMeasurement],
    bias: ImuBias,
    noise: ImuNoise,
    t0: f64,
    t1: f64,
) -> PreintegratedImu {
    let mut pim = PreintegratedImu::from_measurements(bias, noise, samples, t0, t1);
    if pim.dt == 0.0
        && t1 > t0
        && let Some(held) = samples.iter().rev().find(|s| s.timestamp <= t0)
    {
        pim.integrate(held, t1 - t0);
    }
    pim
}

/// The newest sample at or before `t`.
fn newest_sample(samples: &VecDeque<ImuMeasurement>, t: f64) -> Option<&ImuMeasurement> {
    samples.iter().rev().find(|s| s.timestamp <= t)
}

/// How far the samples are at most from the times they stand for in `(t0, t1]`, s:
/// each sample inside back to the one before it or `t0`, the newest one also on to
/// `t1`, even when it is older than `t0`. Infinite without a sample.
fn longest_hold(samples: &VecDeque<ImuMeasurement>, t0: f64, t1: f64) -> f64 {
    let (_, hold) = samples
        .iter()
        .map(|s| s.timestamp)
        .filter(|t| *t > t0 && *t <= t1)
        .fold((t0, 0.0f64), |(last, hold), t| (t, hold.max(t - last)));
    newest_sample(samples, t1).map_or(f64::INFINITY, |s| hold.max(t1 - s.timestamp))
}
