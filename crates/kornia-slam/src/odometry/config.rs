//! The VIO pipeline's RON settings and the estimator's constants.

use kornia_image::ImageSize;
use kornia_sensors::imu::ImuNoise;

/// The sliding-window VIO's settings. `tuning` is set from Rust only.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct VioPipeline {
    pub imu_noise: OdometryImuNoise,
    /// Where the visual rows' Jacobians are evaluated.
    pub visual_jacobians: VisualJacobians,
    /// Where the window's first state comes from.
    pub initialization: VioInitialization,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub tuning: VioTuning,
}

/// The linearization point of the visual rows' Jacobians. A pose that is in
/// the marginal prior is `lin · Exp(δ)`; the solver's step adds to `δ`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VisualJacobians {
    /// Every pose at its first estimate once it is in the prior, as the
    /// prior's own Jacobians.
    #[default]
    FirstEstimate,
    /// Every pose at its current value, mapped to the step by `J_r(δ)`. A
    /// visual row depends only on the host-to-target relative pose, so its
    /// nullspace holds for a common right perturbation at the current
    /// values, not in the first-estimate tangent the prior uses.
    Current,
    /// Basalt's split: the projection and its derivative at the current
    /// state, the absolute-pose chain at the first estimate
    /// (`linearization_abs_qr.cpp:206-221`). The chain is the prior's, so
    /// the gauge nullspace holds as under `FirstEstimate`.
    BasaltHybrid,
}

/// Where the window's first state comes from, at the first frame and after
/// every restart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VioInitialization {
    /// One accelerometer sample, taken as gravity: the body at rest, biases
    /// zero.
    #[default]
    Rest,
    /// As `Rest`, but no pose is given until the first 10 to 30 pairs have
    /// checked the start, or a gap in the IMU has ended the check sooner:
    /// velocity, gravity and biases are solved from them.
    /// If the solved velocity is off the window's by more than 0.05 m/s and
    /// five times its uncertainty, the window starts again from the solved
    /// state and runs through the same pairs. Otherwise, and if the pairs
    /// determine no state or the IMU has a gap, it goes on as `Rest`.
    Inertial,
}

impl VioInitialization {
    pub(crate) const START_FRAMES: [usize; 2] = [10, 30];
}

/// The IMU noise densities the estimator preintegrates with.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OdometryImuNoise {
    /// The rig's (datasheet) values, `SensorRig::imu_noise`.
    #[default]
    Rig,
    Explicit(ImuNoise),
}

/// Corners per camera-0 refill for an image of `size`: one per whole
/// `grid_px` cell, as Basalt's `detectKeypoints` lays its grid
/// (`keypoints.cpp:169-173`, one point per cell).
pub fn corners_per_frame(size: ImageSize, grid_px: usize) -> usize {
    let grid = grid_px.max(1);
    (size.width / grid) * (size.height / grid)
}

/// The estimator's constants, Basalt's EuRoC values (`basalt/src/utils/
/// vio_config.cpp`, `sqrt_keypoint_vio.cpp`, `frame_to_frame_optical_flow.h`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VioTuning {
    /// Frame states of 15 DOF in the window (`vio_max_states`).
    pub max_states: usize,
    /// Keyframe poses in the window, those still frame states included
    /// (`vio_max_kfs`).
    pub max_keyframes: usize,
    /// The window is optimized once it holds more frame states than this
    /// (`sqrt_keypoint_vio.cpp:1017`).
    pub min_states_to_optimize: usize,
    /// Pixel noise, px (`vio_obs_std_dev`).
    pub pixel_sigma: f64,
    /// Huber knee on the raw residual norm, px (`vio_obs_huber_thresh`).
    pub huber_px: f64,
    /// Least camera-centre distance a landmark is triangulated across, m
    /// (`vio_min_triangulation_dist`).
    pub min_triangulation_m: f64,
    /// Inverse distances at or above this are refused, 1/m (`:444-445`).
    pub max_inverse_distance: f64,
    /// A frame is a keyframe when the share of its camera-0 tracks that have
    /// a landmark is below this (`vio_new_kf_keypoints_thresh`)...
    pub keyframe_tracked_share: f64,
    /// ...and more than this many frames passed since the last
    /// (`vio_min_frames_after_kf`).
    pub keyframe_min_frames: usize,
    /// A keyframe whose landmarks are tracked below this share is dropped
    /// first (`vio_kf_marg_feature_ratio`).
    pub keyframe_marg_feature_ratio: f64,
    /// LM: iterations, start, least and largest damping (`vio_max_iterations`,
    /// `vio_lm_lambda_initial`, `_min`, `_max`).
    pub lm_iterations: usize,
    pub lm_lambda_initial: f64,
    pub lm_lambda_min: f64,
    pub lm_lambda_max: f64,
    /// Information on the first state's position and yaw
    /// (`vio_init_pose_weight`).
    pub gauge_weight: f64,
    /// Standard deviation of the first state's biases, rad/s and m/s²
    /// (`vio_init_bg_weight`, `vio_init_ba_weight`, as Basalt applies them).
    pub initial_gyro_bias_sigma: f64,
    pub initial_accel_bias_sigma: f64,
    /// KLT round trip, px (`optical_flow_max_recovered_dist2` 0.04).
    pub max_round_trip_px: f32,
    /// Stereo row gate as a fraction of `fy` (`optical_flow_epipolar_error`).
    pub row_gate_fy_fraction: f64,
    /// Side of the detection grid's cells, px: one corner per cell
    /// (`optical_flow_detection_grid_size`), see [`corners_per_frame`].
    pub detection_grid_px: usize,
    pub corner_spacing_px: f32,
    /// KLT pyramid levels below level 0 and iterations per level
    /// (`optical_flow_levels`, `optical_flow_max_iterations`).
    pub klt_levels: usize,
    pub klt_iterations: usize,
    /// LK window side, odd: the window the OpenCV fixture validates.
    pub klt_window: usize,
    /// Set from [`VioPipeline::visual_jacobians`].
    pub visual_jacobians: VisualJacobians,
    /// Without an IMU: the acceleration, m/s², and angular acceleration,
    /// rad/s², that constant velocity between frames leaves out (one sigma).
    pub motion_accel_sigma: f64,
    pub motion_angular_accel_sigma: f64,
    /// Without an IMU: longest time the motion model alone carries the pose,
    /// s.
    pub max_coast_sec: f64,
}

impl Default for VioTuning {
    fn default() -> Self {
        Self {
            max_states: 3,
            max_keyframes: 7,
            min_states_to_optimize: 4,
            pixel_sigma: 0.5,
            huber_px: 1.0,
            min_triangulation_m: 0.05,
            max_inverse_distance: 3.0,
            keyframe_tracked_share: 0.7,
            keyframe_min_frames: 5,
            keyframe_marg_feature_ratio: 0.1,
            lm_iterations: 7,
            lm_lambda_initial: 1e-4,
            lm_lambda_min: 1e-6,
            lm_lambda_max: 1e2,
            gauge_weight: 1e8,
            initial_gyro_bias_sigma: 0.316,
            initial_accel_bias_sigma: 0.1,
            max_round_trip_px: 0.2,
            row_gate_fy_fraction: 0.005,
            detection_grid_px: 50,
            corner_spacing_px: 40.0,
            klt_levels: 3,
            klt_iterations: 5,
            klt_window: 11,
            visual_jacobians: VisualJacobians::FirstEstimate,
            motion_accel_sigma: 10.0,
            motion_angular_accel_sigma: 50.0,
            max_coast_sec: 0.5,
        }
    }
}
