//! Sliding-window visual-inertial odometry: a Basalt-style fixed-lag
//! smoother over the rectified stereo pair.
//!
//! [`SlidingWindowOdometry`] owns its IMU queue, a two-camera flow frontend
//! and the window, and reads nothing but its inputs. [`VioSystem`] runs it
//! as the `pipeline: Vio(..)` of a system configuration.

mod config;
mod derotate;
mod frontend;
mod init;
mod keyframes;
mod landmarks;
mod linearize;
mod marginalize;
mod solve;
mod state;
#[cfg(test)]
mod synthetic;
mod system;
#[cfg(test)]
mod tests;
mod window;

pub use crate::tracking::optical_flow::{RoundTrip, TrackDeath};
pub use config::{OdometryImuNoise, VioPipeline, VioTuning, VisualJacobians, corners_per_frame};
pub use system::{VioError, VioSystem};

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use kornia_3d::camera::Camera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use kornia_factors::reprojection::RectifiedPinhole;
use kornia_image::Image;
use kornia_sensors::SensorRig;
use kornia_sensors::imu::{GRAVITY_MAGNITUDE, ImuBias, ImuMeasurement, ImuNoise, PreintegratedImu};

use crate::tracking::flow_pool::FlowPoolError;
use crate::tracking::optical_flow::TrackSetError;
use frontend::{CrossLink, FlowFrontend};
use state::FrameId;
use window::{FrameInput, FrameReport, Observation, StereoView, ViewCamera, Window};

/// IMU samples kept behind the latest frame, s.
const IMU_KEEP_SEC: f64 = 1.0;
/// Most IMU samples queued: 20 s at 1 kHz, so a stream without frames or
/// one far ahead of them stays bounded.
const MAX_IMU_SAMPLES: usize = 20_000;

/// Why a frame got no estimate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OdometryError {
    #[error("the frame timestamp is not finite")]
    NonFiniteTimestamp,
    #[error("the window is not initialized")]
    NotInitialized,
    #[error("no finite accelerometer sample to start from")]
    NoGravity,
    #[error("no IMU interval between the frames")]
    ImuGap,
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

/// The estimate after one frame: the newest state of the window.
#[derive(Debug, Clone, Copy)]
pub struct OdometryOutput {
    pub timestamp_sec: f64,
    /// World to left camera; the world is z-up, its origin the first body
    /// position.
    pub pose_world_to_cam: Pose3d,
    /// World frame, m/s.
    pub velocity_world: Vec3F64,
    pub bias: ImuBias,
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
    /// The frame's observations that link a track into the other camera.
    pub links: usize,
}

/// One flow observation of the last frame, for `--vio-tracks`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackPoint {
    /// The own track's id; a link carries the id of the track it links to.
    pub track: u64,
    pub camera: u8,
    /// Image pixel of the camera the window projects through.
    pub pixel: [f64; 2],
    /// The track's own camera, not a link from the other camera.
    pub own: bool,
    /// The track hosts a landmark of the window after the frame.
    pub has_landmark: bool,
}

/// Count, sum, largest value and 1 ms histogram of a per-frame duration, ms.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TimingStats {
    pub count: u64,
    pub sum_ms: f64,
    pub max_ms: f64,
    /// Frames per whole millisecond; the last bucket holds every frame of
    /// [`Self::HISTOGRAM_MS`] or more.
    histogram: Vec<u32>,
}

impl TimingStats {
    pub const HISTOGRAM_MS: usize = 1000;

    fn add(&mut self, d: Duration) {
        let ms = d.as_secs_f64() * 1e3;
        self.count += 1;
        self.sum_ms += ms;
        self.max_ms = self.max_ms.max(ms);
        let bucket = (ms as usize).min(Self::HISTOGRAM_MS);
        if bucket >= self.histogram.len() {
            self.histogram.resize(bucket + 1, 0);
        }
        self.histogram[bucket] += 1;
    }

    pub fn mean_ms(&self) -> f64 {
        OdometryCounters::mean(self.sum_ms, self.count)
    }

    /// Upper edge (ms) of the bucket holding the `q` quantile, 0 when empty.
    pub fn quantile_ms(&self, q: f64) -> f64 {
        let rank = (q * self.count as f64).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (ms, &n) in self.histogram.iter().enumerate() {
            seen += u64::from(n);
            if seen >= rank {
                return (ms + 1) as f64;
            }
        }
        0.0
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
    /// New cross-camera links whose KLT failed from every start.
    pub link_flow_failures: u64,
    /// New cross-camera links that tracked but failed the gate.
    pub link_gate_rejects: u64,
    /// Median |epipolar residual| of the tracked link candidates, mrad.
    pub link_epi_med_mrad: f64,
    /// Whether camera 1 is linked through its derotated view.
    pub link_derotated: bool,
    pub landmarks_fixed: u64,
    pub marg_pinv: u64,
    /// Marginalizations refused because the marginalized block was
    /// indefinite.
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

/// The sliding-window VIO, run on the calling thread: feed IMU samples with
/// [`Self::push_imu`] and each rectified stereo pair with
/// [`Self::process_pair`].
pub struct SlidingWindowOdometry {
    noise: ImuNoise,
    t_bc: Pose3d,
    imu: VecDeque<ImuMeasurement>,
    /// Timestamp (s) of the newest sample pruned from `imu`.
    imu_pruned_to: f64,
    frontend: FlowFrontend,
    window: Window,
    /// Timestamp (s) of the newest frame in the window.
    last: Option<f64>,
    /// Restarts of the window after its first start.
    segment: u32,
    started: bool,
    observations: Vec<Observation>,
    counters: OdometryCounters,
}

/// A distortion-free pinhole keeps the rectified arithmetic; any other
/// model is projected through itself, on raw pixels.
fn view_camera(c: &kornia_sensors::RigCamera) -> ViewCamera {
    match &c.model {
        Camera::Pinhole(p) if [p.k1, p.k2, p.p1, p.p2] == [0.0; 4] => {
            ViewCamera::Rectified(RectifiedPinhole(p.clone()))
        }
        model => ViewCamera::Model(model.clone()),
    }
}

impl SlidingWindowOdometry {
    /// The estimator for a two-camera `rig` with an IMU, `None` for any
    /// other. Camera 0 is the primary. A rectified pair
    /// (`SensorRig::rectified_stereo_baseline_m`) links its tracks by row,
    /// any other pair by the epipolar gate.
    pub fn new(config: &VioPipeline, rig: &SensorRig) -> Result<Option<Self>, OdometryError> {
        let (Some(t_bc), [left, right]) = (rig.camera_to_body(), rig.cameras()) else {
            return Ok(None);
        };
        let link = match rig.rectified_stereo_baseline_m() {
            Some(_) => CrossLink::RowGate,
            None => CrossLink::Epipolar,
        };
        let view = |c: &kornia_sensors::RigCamera| StereoView {
            camera: view_camera(c),
            camera_from_primary: c.primary_from_camera.inverse(),
        };
        let noise = match config.imu_noise {
            OdometryImuNoise::Rig => rig.imu_noise(),
            OdometryImuNoise::Explicit(noise) => noise,
        };
        let tuning = VioTuning {
            visual_jacobians: config.visual_jacobians,
            max_states: config.max_states.unwrap_or(config.tuning.max_states),
            max_round_trip_px: config
                .max_round_trip_px
                .unwrap_or(config.tuning.max_round_trip_px),
            ..config.tuning
        };
        let corners = corners_per_frame(left.size, tuning.detection_grid_px);
        Self::from_views(
            &tuning,
            [view(left), view(right)],
            t_bc,
            noise,
            corners,
            link,
        )
        .map(Some)
    }

    fn from_views(
        tuning: &VioTuning,
        cameras: [StereoView; 2],
        t_bc: Pose3d,
        noise: ImuNoise,
        corners: usize,
        link: CrossLink,
    ) -> Result<Self, OdometryError> {
        let gravity = Vec3F64::new(0.0, 0.0, -GRAVITY_MAGNITUDE);
        Ok(Self {
            noise,
            t_bc,
            imu: VecDeque::new(),
            imu_pruned_to: f64::NEG_INFINITY,
            frontend: FlowFrontend::new(tuning, &cameras, corners, link)?,
            window: Window::new(tuning, cameras, t_bc, gravity),
            last: None,
            segment: 0,
            started: false,
            observations: Vec::new(),
            counters: OdometryCounters::default(),
        })
    }

    /// Queues IMU samples (body frame, timestamps in s, increasing). Keeps
    /// one second behind the latest frame and at most 20 000 samples; a
    /// frame whose interval was dropped restarts the window.
    pub fn push_imu(&mut self, samples: &[ImuMeasurement]) {
        self.imu
            .extend(samples.iter().filter(|s| s.timestamp.is_finite()).copied());
        if let Some(last) = self.last {
            self.prune_imu(last - IMU_KEEP_SEC);
        }
        while self.imu.len() > MAX_IMU_SAMPLES {
            if let Some(sample) = self.imu.pop_front() {
                self.imu_pruned_to = self.imu_pruned_to.max(sample.timestamp);
            }
        }
    }

    pub fn counters(&self) -> &OdometryCounters {
        &self.counters
    }

    /// The last frame's flow observations, sorted by (camera, track).
    pub fn tracks(&self) -> impl Iterator<Item = TrackPoint> + '_ {
        self.observations.iter().map(|o| self.track_point(o))
    }

    /// The tracks the last frame dropped, at their last pixel, and why.
    pub fn track_deaths(&self) -> impl Iterator<Item = (TrackPoint, TrackDeath)> + '_ {
        self.frontend
            .deaths()
            .iter()
            .map(|(o, death)| (self.track_point(o), *death))
    }

    fn track_point(&self, o: &Observation) -> TrackPoint {
        TrackPoint {
            track: o.landmark,
            camera: o.camera,
            pixel: o.pixel,
            own: o.own,
            has_landmark: self.window.landmarks.contains(o.landmark),
        }
    }

    /// The first accelerometer reading at or after `t`, else the latest.
    fn accel_at(&mut self, t: f64) -> Option<Vec3F64> {
        let samples = self.imu.make_contiguous();
        samples
            .iter()
            .find(|s| s.timestamp >= t)
            .or_else(|| samples.last())
            .map(|s| s.accel)
    }

    /// One image per camera at `timestamp_sec`, the primary first: tracks
    /// them, adds the frame to the window and returns the newest state.
    pub fn process_pair(
        &mut self,
        timestamp_sec: f64,
        images: [&Image<u8, 1>; 2],
    ) -> Result<OdometryOutput, OdometryError> {
        if !timestamp_sec.is_finite() {
            return Err(OdometryError::NonFiniteTimestamp);
        }
        let started = Instant::now();
        self.counters.frames += 1;
        let pim = self.preintegrate(timestamp_sec);
        // R_cur_prev of the left camera: R_cb ΔRᵀ R_bc.
        let r_bc = self.t_bc.rotation;
        let rotation = pim
            .as_ref()
            .map(|p| r_bc.transpose() * p.delta_rotation.transpose() * r_bc);
        self.observations.clear();
        self.observations
            .extend_from_slice(self.frontend.process(images[0], images[1], rotation)?);
        let flow_done = Instant::now();
        self.counters.flow.add(flow_done - started);
        self.update_frontend_counts();

        let observations = std::mem::take(&mut self.observations);
        let result = self.add_frame(timestamp_sec, pim, &observations);
        self.observations = observations;
        let report = result?;
        let done = Instant::now();
        self.counters.solve.add(done - flow_done);
        self.counters.total.add(done - started);
        self.record(&report);
        self.output(timestamp_sec, &report)
    }

    /// The IMU interval from the newest frame to `timestamp_sec` at its
    /// bias; `None` before the first frame. Its `dt` is 0 when samples of
    /// the interval were pruned or none arrived after the newest frame
    /// (`from_measurements` would hold the stale one over the interval).
    fn preintegrate(&mut self, timestamp_sec: f64) -> Option<PreintegratedImu> {
        let (Some(t0), Some((_, state))) = (self.last, self.window.newest()) else {
            return None;
        };
        let bias = state.value().bias;
        let arrived = self
            .imu
            .iter()
            .any(|s| s.timestamp > t0 && s.timestamp <= timestamp_sec);
        if self.imu_pruned_to > t0 || !arrived {
            return Some(PreintegratedImu::new(bias, self.noise));
        }
        Some(PreintegratedImu::from_measurements(
            bias,
            self.noise,
            self.imu.make_contiguous(),
            t0,
            timestamp_sec,
        ))
    }

    /// Adds a frame's observations with its IMU interval `pim` (`None` for
    /// the first frame), restarting the window at this frame whenever the
    /// window refuses it. A failed restart empties the window.
    fn add_frame(
        &mut self,
        timestamp_sec: f64,
        pim: Option<PreintegratedImu>,
        observations: &[Observation],
    ) -> Result<FrameReport, OdometryError> {
        let id = (timestamp_sec * 1e9).round() as FrameId;
        let result = match pim {
            Some(pim) if pim.dt > 0.0 => self.window.add_frame(FrameInput {
                id,
                imu: Some(pim),
                observations,
            }),
            Some(_) => Err(OdometryError::ImuGap),
            None => self.start(id, timestamp_sec, observations),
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
                self.last = None;
                return Err(error);
            }
        };
        self.last = Some(timestamp_sec);
        self.prune_imu(timestamp_sec - IMU_KEEP_SEC);
        Ok(report)
    }

    /// Starts the window at this frame (`sqrt_keypoint_vio.cpp:185-220`).
    fn start(
        &mut self,
        id: FrameId,
        timestamp_sec: f64,
        observations: &[Observation],
    ) -> Result<FrameReport, OdometryError> {
        let accel = self
            .accel_at(timestamp_sec)
            .ok_or(OdometryError::NoGravity)?;
        self.window.initialize(id, accel)?;
        let report = self.window.add_frame(FrameInput {
            id,
            imu: None,
            observations,
        })?;
        if self.started {
            self.segment += 1;
        }
        self.started = true;
        Ok(report)
    }

    /// Drops the samples stamped before `cutoff`.
    fn prune_imu(&mut self, cutoff: f64) {
        while let Some(sample) = self.imu.front().filter(|s| s.timestamp < cutoff) {
            self.imu_pruned_to = self.imu_pruned_to.max(sample.timestamp);
            self.imu.pop_front();
        }
    }

    fn update_frontend_counts(&mut self) {
        let counts = self.frontend.counts();
        self.counters.stereo_links = counts.stereo_links;
        self.counters.fb_rejects = counts.fb_rejects;
        self.counters.row_gate_rejects = counts.row_gate_rejects;
        self.counters.movement_rejects = counts.flow_failures;
        self.counters.link_flow_failures = counts.link_flow_failures;
        self.counters.link_gate_rejects = counts.link_gate_rejects;
        self.counters.link_epi_med_mrad = self.frontend.link_epipolar_median_mrad();
        self.counters.link_derotated = self.frontend.derotates();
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
        let (_, state) = self.window.newest().ok_or(OdometryError::NotInitialized)?;
        let value = state.value();
        self.counters.poses += 1;
        Ok(OdometryOutput {
            timestamp_sec,
            pose_world_to_cam: value.pose_cw,
            velocity_world: value.velocity,
            bias: value.bias,
            keyframe: report.keyframe,
            optimized: report.optimized,
            segment: self.segment,
            landmarks: self.window.landmark_count(),
            observations: [0u8, 1]
                .map(|c| self.observations.iter().filter(|o| o.camera == c).count()),
            rows: report.solve.map_or([0; 2], |s| s.rows),
            links: self.observations.iter().filter(|o| !o.own).count(),
        })
    }
}
