//! The offline solve's variables and visual measurements, built from a
//! session dump once its sizes and indices are checked.
//!
//! States live in the body (IMU) frame, as ORB-SLAM3's `VertexPose` with a
//! per-camera `Tcb` (`G2oTypes.cc:25-68`): `T_cw = R_off · T_cb · T_bw`,
//! where `R_off` is the camera's calibration rotation offset for the
//! keyframe's time slice. A right perturbation `T_bw · Exp([ρ; ω])` is the
//! same right perturbation of every camera's `T_cw`, so each camera's
//! Jacobian reads the body state directly.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::{CauchyKernel, RobustKernel};
use kornia_algebra::{Mat3F64, SE3F64, SMatF64, SO3F64, SVecF64, Vec3F64};
use kornia_sensors::imu::{ImuBias, ImuNoise};

use super::fisheye_focal::{self, SeenPoint};
use super::reprojection_noise::CAUCHY_SIGMAS;
use super::{CameraLens, MAX_KEYFRAMES, MAX_SYSTEM_ENTRIES, OfflineBaError};
use crate::features::ScalePyramid;
use crate::mapping::ba::calibration_states::{Calibration, Layout};
use crate::mapping::ba::schur::{ViBaParams, visual_huber};
use crate::mapping::ba::stereo_depth_sigma::StereoDepthSigma;
use crate::mapping::ba::visual_information::VisualInformation;
use crate::mapping::session::{
    ImuSample, SESSION_DUMP_VERSION, SessionDump, SessionKeyframe, SessionPose,
};

/// Depth clamp of a projection, as the online VI-BA's `MIN_Z`, so a point
/// crossing the image plane mid-solve keeps a finite residual.
const MIN_DEPTH: f64 = 1e-3;
/// DoF of a keyframe state.
const STATE_DOF: usize = 15;
/// An observation names its camera by a `u8`.
const MAX_CAMERAS: usize = u8::MAX as usize + 1;
/// Largest distance of a dumped quaternion's norm from 1 that is normalized
/// rather than refused: a written dump round-trips its f64 values exactly.
const QUATERNION_NORM_TOLERANCE: f64 = 1e-6;

/// Refuses a dump this build cannot read or that is too large to solve,
/// before anything is sized by it.
pub(super) fn check_session(session: &SessionDump) -> Result<(), OfflineBaError> {
    if session.version != SESSION_DUMP_VERSION {
        return Err(OfflineBaError::VersionMismatch(session.version));
    }
    if session.imu.len() < 2 {
        return Err(OfflineBaError::NoImu);
    }
    let cameras = session.rig.cameras.len();
    if cameras == 0 {
        return Err(OfflineBaError::InvalidSession("rig (no camera)"));
    }
    too_large("cameras", cameras, MAX_CAMERAS)?;
    if !(session.scale_factor.is_finite() && session.scale_factor >= 1.0) {
        return Err(OfflineBaError::InvalidSession("scale_factor"));
    }
    too_large("keyframes", session.keyframes.len(), MAX_KEYFRAMES)?;
    check_rig(session)?;
    check_imu(&session.imu)?;
    check_states(session)?;
    for edge in &session.revisit_edges {
        check_pose(&edge.i_from_j, "revisit edge i_from_j")?;
    }
    Ok(())
}

fn finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn require(ok: bool, field: &'static str) -> Result<(), OfflineBaError> {
    if ok {
        Ok(())
    } else {
        Err(OfflineBaError::InvalidSession(field))
    }
}

/// A finite pose whose quaternion is unit to [`QUATERNION_NORM_TOLERANCE`].
fn check_pose(pose: &SessionPose, field: &'static str) -> Result<(), OfflineBaError> {
    let q = pose.rotation_xyzw;
    let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    require(
        finite(&q) && finite(&pose.translation) && (norm - 1.0).abs() <= QUATERNION_NORM_TOLERANCE,
        field,
    )
}

fn check_rig(session: &SessionDump) -> Result<(), OfflineBaError> {
    let gravity = session.gravity_world;
    require(
        finite(&gravity) && Vec3F64::from_array(gravity).length() > 0.0,
        "gravity_world",
    )?;
    require(
        session
            .rig
            .imu_noise
            .iter()
            .all(|&n| n.is_finite() && n > 0.0),
        "rig imu_noise",
    )?;
    let extrinsic = session
        .rig
        .camera_to_body
        .as_ref()
        .ok_or(OfflineBaError::NoImuExtrinsic)?;
    check_pose(extrinsic, "rig camera_to_body")?;
    for camera in &session.rig.cameras {
        require(
            [camera.fx, camera.fy]
                .iter()
                .all(|&f| f.is_finite() && f > 0.0)
                && finite(&[camera.cx, camera.cy]),
            "rig camera intrinsics",
        )?;
        check_pose(
            &camera.primary_from_camera,
            "rig camera primary_from_camera",
        )?;
    }
    Ok(())
}

/// Finite samples at strictly increasing stamps, as the recorder writes them.
fn check_imu(imu: &[ImuSample]) -> Result<(), OfflineBaError> {
    require(
        imu.iter()
            .all(|s| s.t.is_finite() && finite(&s.gyro) && finite(&s.accel)),
        "imu (non-finite sample)",
    )?;
    require(
        imu.windows(2).all(|w| w[0].t < w[1].t),
        "imu (stamps not increasing)",
    )
}

fn check_states(session: &SessionDump) -> Result<(), OfflineBaError> {
    for kf in &session.keyframes {
        check_pose(&kf.pose_cw, "keyframe pose_cw")?;
        require(finite(&kf.velocity_world), "keyframe velocity_world")?;
        require(
            finite(&kf.bias_gyro) && finite(&kf.bias_accel),
            "keyframe bias",
        )?;
        require(
            kf.observations
                .iter()
                .all(|o| o.u.is_finite() && o.v.is_finite() && o.depth.is_none_or(f32::is_finite)),
            "keyframe observation (non-finite pixel or depth)",
        )?;
    }
    require(
        session.landmarks.iter().all(|l| finite(&l.position_world)),
        "landmark position_world",
    )
}

/// Refuses a system whose dense parts would exceed [`MAX_SYSTEM_ENTRIES`]:
/// the `15 n × c` calibration border and its `c × c` block.
pub(super) fn check_dimensions(keyframes: usize, layout: &Layout) -> Result<(), OfflineBaError> {
    let overflow = |what| OfflineBaError::TooLarge {
        what,
        count: usize::MAX,
        max: MAX_SYSTEM_ENTRIES,
    };
    let columns = keyframes
        .checked_mul(STATE_DOF)
        .ok_or(overflow("state columns"))?;
    let border = columns
        .checked_mul(layout.len)
        .ok_or(overflow("calibration border entries"))?;
    too_large("calibration border entries", border, MAX_SYSTEM_ENTRIES)?;
    let block = layout
        .len
        .checked_mul(layout.len)
        .ok_or(overflow("calibration block entries"))?;
    too_large("calibration block entries", block, MAX_SYSTEM_ENTRIES)
}

pub(super) fn too_large(
    what: &'static str,
    count: usize,
    max: usize,
) -> Result<(), OfflineBaError> {
    if count > max {
        return Err(OfflineBaError::TooLarge { what, count, max });
    }
    Ok(())
}

/// One camera of the rig: pinhole intrinsics of its undistorted pixels and
/// `T_cb` (`X_c = T_cb · X_b`).
pub(super) struct Camera {
    pub(super) fx: f64,
    pub(super) fy: f64,
    pub(super) cx: f64,
    pub(super) cy: f64,
    pub(super) camera_from_body: Pose3d,
    /// Optical centre in the primary camera's frame (m): two cameras with
    /// distinct centres seeing one component observe its metric scale.
    pub(super) centre: Vec3F64,
}

impl Camera {
    /// Pixels of an equidistant fisheye image per pinhole pixel at `pixel`,
    /// both of this focal: the geometric mean of the radial `cos²θ` and the
    /// tangential `θ / tan θ`, at `θ` from the axis. An approximation: at
    /// 57° each direction is a factor of 1.5 from the mean, and the lens
    /// distortion left out is 3 % up to 60° and 19 % at 84° on Aria's cameras.
    pub(super) fn fisheye_pixels_per_pinhole_pixel(&self, pixel: [f64; 2]) -> f64 {
        let tan = ((pixel[0] - self.cx) / self.fx).hypot((pixel[1] - self.cy) / self.fy);
        if tan < 1e-6 {
            return 1.0;
        }
        (tan.atan() / (tan * (1.0 + tan * tan))).sqrt()
    }
}

/// A keyframe's 15-DoF state: `T_bw`, world velocity (m/s) and IMU bias.
#[derive(Debug, Clone, Copy)]
pub(super) struct KeyframeState {
    pub(super) pose_bw: Pose3d,
    pub(super) velocity: Vec3F64,
    pub(super) bias: ImuBias,
}

/// Every variable of the solve.
#[derive(Debug, Clone)]
pub(super) struct State {
    pub(super) keyframes: Vec<KeyframeState>,
    pub(super) landmarks: Vec<Vec3F64>,
    pub(super) calibration: Calibration,
}

impl State {
    /// `step` applied: poses on the right, `[ρ ω v b_g b_a]` per keyframe;
    /// everything else additively.
    pub(super) fn retracted(
        &self,
        keyframes: &[f64],
        landmarks: &[Vec3F64],
        calibration: &[f64],
    ) -> Self {
        let keyframes = self
            .keyframes
            .iter()
            .zip(keyframes.as_chunks::<STATE_DOF>().0)
            .map(|(kf, d)| {
                let e = SE3F64::exp(
                    Vec3F64::new(d[0], d[1], d[2]),
                    Vec3F64::new(d[3], d[4], d[5]),
                );
                KeyframeState {
                    pose_bw: kf.pose_bw.compose(&Pose3d::new(e.r.matrix(), e.t)),
                    velocity: kf.velocity + Vec3F64::new(d[6], d[7], d[8]),
                    bias: ImuBias {
                        gyro: kf.bias.gyro + Vec3F64::new(d[9], d[10], d[11]),
                        accel: kf.bias.accel + Vec3F64::new(d[12], d[13], d[14]),
                    },
                }
            })
            .collect();
        Self {
            keyframes,
            landmarks: self
                .landmarks
                .iter()
                .zip(landmarks)
                .map(|(p, d)| *p + *d)
                .collect(),
            calibration: self.calibration.retracted(calibration),
        }
    }
}

/// One keypoint of a keyframe seen as a landmark.
pub(super) struct Observation {
    pub(super) keyframe: usize,
    pub(super) landmark: usize,
    pub(super) camera: usize,
    /// Undistorted pixel.
    pub(super) pixel: [f64; 2],
    /// `1 / σ_px` of its octave.
    pub(super) inv_sigma: f64,
    /// Image pixels per pixel of `pixel`; 1 unless the image was a fisheye.
    pub(super) image_scale: f64,
    /// Primary-camera stereo depth (m) and its `1 / σ`.
    pub(super) depth: Option<(f64, f64)>,
    /// Cleared once an outlier stage drops it; only a later outlier round
    /// sets it again.
    pub(super) active: Active,
}

/// An observation's active flag. Atomic so threads can read a shared
/// [`Problem`]; only the single-threaded outlier stages and rounds write it.
#[derive(Debug)]
pub(super) struct Active(AtomicBool);

impl Active {
    fn new(active: bool) -> Self {
        Self(AtomicBool::new(active))
    }

    pub(super) fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub(super) fn set(&self, active: bool) {
        self.0.store(active, Ordering::Relaxed);
    }
}

/// Whitened, kernel-weighted rows of one observation: `u`, `v` and, with a
/// stereo depth, `z`. Rows it does not have stay zero.
pub(super) struct ObservationRows {
    pub(super) residual: SVecF64<3>,
    /// Columns `[ρ ω]` of the keyframe state.
    pub(super) j_pose: SMatF64<3, 6>,
    pub(super) j_point: SMatF64<3, 3>,
    /// The calibration columns it reads: three rotation-offset ones, then focal.
    j_calibration: [Option<(usize, SVecF64<3>)>; 4],
}

impl Default for ObservationRows {
    fn default() -> Self {
        Self {
            residual: SVecF64::zeros(),
            j_pose: SMatF64::zeros(),
            j_point: SMatF64::zeros(),
            j_calibration: [None; 4],
        }
    }
}

impl ObservationRows {
    pub(super) fn calibration(&self) -> impl Iterator<Item = (usize, &SVecF64<3>)> + '_ {
        self.j_calibration
            .iter()
            .flatten()
            .map(|(column, j)| (*column, j))
    }
}

/// A landmark projected into an observing camera.
struct Projection {
    /// After the rotation offset; `z` clamped away from 0, keeping its sign.
    point_cam: Vec3F64,
    /// The clamp held `z`: the projection does not move with the depth.
    clamped: bool,
    /// The point after the rotation offset, unclamped: what the offset turns.
    turned: Vec3F64,
    /// Rotation of the full world-to-camera chain.
    rotation_cw: Mat3F64,
    /// Rotation-offset column and value `θ`.
    offset: Option<(usize, Vec3F64)>,
    focal: Option<usize>,
    focal_scale: f64,
    /// The point under a focal state that scales a fisheye image.
    seen: Option<SeenPoint>,
    pixel: [f64; 2],
}

pub(super) struct Problem<'a> {
    pub(super) cameras: Vec<Camera>,
    /// `T_bc` of the primary camera.
    pub(super) body_from_primary: Pose3d,
    pub(super) noise: ImuNoise,
    pub(super) gravity: Vec3F64,
    /// Strictly increasing in time ([`check_session`]).
    pub(super) imu: &'a [ImuSample],
    /// Dump position of each solved keyframe; the solve orders them by time.
    pub(super) dump_index: Vec<usize>,
    pub(super) timestamps: Vec<f64>,
    pub(super) segments: Vec<u32>,
    /// Whether each keyframe's segment is IMU-initialised.
    pub(super) imu_initialized: Vec<bool>,
    /// Whether the online IMU chain restarted at each keyframe.
    pub(super) imu_chain_start: Vec<bool>,
    /// Calibration time slice of each keyframe.
    pub(super) slices: Vec<usize>,
    pub(super) observations: Vec<Observation>,
    /// Observations of each landmark.
    pub(super) by_landmark: Vec<Vec<usize>>,
    huber_reproj: f64,
    huber_depth: f64,
    /// `c²` of a Cauchy reprojection kernel that replaces the Huber.
    cauchy_reproj: Option<f64>,
    /// Reprojection noise (px at octave 0) of the last outlier round, once
    /// measured: it weights the residuals, under a Cauchy kernel that replaces
    /// both kernels above.
    measured_noise: OnceLock<f64>,
    /// The lens whose image a focal state scales.
    lens: CameraLens,
}

impl<'a> Problem<'a> {
    /// The problem and its starting state. A keyframe the dump could not
    /// stamp (tracked before recording began) is left out of the solve.
    /// `session` must have passed [`check_session`].
    pub(super) fn new(
        session: &'a SessionDump,
        visual: VisualInformation,
        stereo_depth: StereoDepthSigma,
        layout: &Layout,
    ) -> Result<(Self, State), OfflineBaError> {
        let body_from_primary = session
            .rig
            .camera_to_body
            .ok_or(OfflineBaError::NoImuExtrinsic)?
            .to_pose();
        let cameras = cameras(session, &body_from_primary);
        let [gyro_noise, accel_noise, gyro_bias_noise, accel_bias_noise] = session.rig.imu_noise;

        let dump_index = stamped_by_time(session);
        let keyframes: Vec<&SessionKeyframe> = dump_index
            .iter()
            .filter_map(|&i| session.keyframes.get(i))
            .collect();
        let timestamps: Vec<f64> = keyframes.iter().map(|kf| kf.timestamp_sec).collect();
        let slices = time_slices(&timestamps, layout.slices());
        let (observations, by_landmark) = observations(
            session,
            &keyframes,
            cameras.len(),
            (visual, stereo_depth),
            layout,
        )?;
        // A segment without IMU initialisation has no IMU edge, so its
        // velocity and bias enter no residual; inside an initialised one a
        // zero velocity is the estimate (a re-seed held at rest).
        let state = State {
            keyframes: keyframes
                .iter()
                .map(|kf| start_state(kf, &body_from_primary))
                .collect(),
            landmarks: session
                .landmarks
                .iter()
                .map(|l| Vec3F64::from_array(l.position_world))
                .collect(),
            calibration: Calibration::zero(layout),
        };
        // The online VI-BA's kernels, so both weight an observation alike.
        let online = ViBaParams::default();
        let problem = Self {
            cameras,
            body_from_primary,
            noise: ImuNoise {
                gyro_noise,
                accel_noise,
                gyro_bias_noise,
                accel_bias_noise,
            },
            gravity: Vec3F64::from_array(session.gravity_world),
            imu: &session.imu,
            dump_index,
            timestamps,
            segments: keyframes.iter().map(|kf| kf.segment).collect(),
            imu_initialized: keyframes.iter().map(|kf| kf.imu_initialized).collect(),
            imu_chain_start: keyframes.iter().map(|kf| kf.imu_chain_start).collect(),
            slices,
            observations,
            by_landmark,
            huber_reproj: online.huber_reproj_px_sq,
            huber_depth: online.huber_depth_sigma_sq,
            cauchy_reproj: None,
            measured_noise: OnceLock::new(),
            lens: CameraLens::Pinhole,
        };
        Ok((problem, state))
    }

    pub(super) fn use_reprojection_cauchy(&mut self, scale_px: f64) {
        self.cauchy_reproj = Some(scale_px * scale_px);
    }

    /// Weights every reprojection residual by the noise `sigma_px` under a
    /// Cauchy kernel from here on; only the first call counts.
    pub(super) fn use_measured_noise(&self, sigma_px: f64) {
        self.measured_noise.get_or_init(|| sigma_px);
    }

    pub(super) fn use_lens(&mut self, lens: CameraLens) {
        self.lens = lens;
    }

    /// Squared reprojection residual in sigmas, the information that a
    /// residual of `obs.inv_sigma` px⁻¹ takes on top, and `c²` of the Cauchy
    /// kernel; without one the kernel is the Huber.
    fn whitened(&self, obs: &Observation, pixel: [f64; 2]) -> (f64, f64, Option<f64>) {
        let chi2 = (pixel[0] * pixel[0] + pixel[1] * pixel[1]) * obs.inv_sigma * obs.inv_sigma;
        match self.measured_noise.get() {
            Some(sigma) => {
                let information = 1.0 / (sigma * sigma);
                let c_sq = CAUCHY_SIGMAS * CAUCHY_SIGMAS;
                (chi2 * information, information, Some(c_sq))
            }
            None => (chi2, 1.0, self.cauchy_reproj),
        }
    }

    /// The problem with plain least squares, so a row is the exact derivative
    /// of its residual.
    #[cfg(test)]
    pub(super) fn without_kernels(mut self) -> Self {
        self.huber_reproj = 0.0;
        self.huber_depth = 0.0;
        self
    }

    pub(super) fn is_active(&self, o: usize) -> bool {
        self.observations.get(o).is_some_and(|obs| obs.active.get())
    }

    fn project(&self, obs: &Observation, state: &State, layout: &Layout) -> Projection {
        let camera = &self.cameras[obs.camera];
        let slice = self.slices[obs.keyframe];
        let pose_cw = camera
            .camera_from_body
            .compose(&state.keyframes[obs.keyframe].pose_bw);
        let offset = layout
            .rotation_at(obs.camera, slice)
            .map(|column| (column, state.calibration.vec3(column)));
        let r_off = offset.map_or(Mat3F64::IDENTITY, |(_, theta)| SO3F64::exp(theta).matrix());
        let turned = r_off * pose_cw.transform_point(&state.landmarks[obs.landmark]);
        let mut point_cam = turned;
        let clamped = point_cam.z.abs() < MIN_DEPTH;
        if clamped {
            point_cam.z = MIN_DEPTH.copysign(point_cam.z);
        }
        let focal = layout.focal_at(obs.camera, slice);
        let focal_scale = self.focal_scale(obs, state, layout);
        let seen = self
            .fisheye_focal(obs, state, layout)
            .map(|s| fisheye_focal::seen(s, point_cam.x / point_cam.z, point_cam.y / point_cam.z));
        let pixel = match &seen {
            Some(seen) => [
                camera.fx * seen.point[0] + camera.cx,
                camera.fy * seen.point[1] + camera.cy,
            ],
            None => [
                focal_scale * camera.fx * point_cam.x / point_cam.z + camera.cx,
                focal_scale * camera.fy * point_cam.y / point_cam.z + camera.cy,
            ],
        };
        Projection {
            point_cam,
            clamped,
            turned,
            rotation_cw: r_off * pose_cw.rotation,
            offset,
            focal,
            focal_scale,
            seen,
            pixel,
        }
    }

    /// The focal change `s` that scales the fisheye image of `obs`; `None`
    /// without a focal state, or when it scales the pinhole image.
    pub(super) fn fisheye_focal(
        &self,
        obs: &Observation,
        state: &State,
        layout: &Layout,
    ) -> Option<f64> {
        let column = layout.focal_at(obs.camera, self.slices[obs.keyframe])?;
        (self.lens == CameraLens::Equidistant).then(|| state.calibration.values[column])
    }

    /// Whether no focal state mirrors the image of its lens.
    pub(super) fn admits(&self, calibration: &Calibration, layout: &Layout) -> bool {
        calibration.is_admissible(layout)
            && (self.lens == CameraLens::Pinhole
                || layout
                    .focals()
                    .all(|column| fisheye_focal::is_admissible(calibration.values[column])))
    }

    /// The focal state's scale `1 + s` of the pinhole image of `obs`.
    pub(super) fn focal_scale(&self, obs: &Observation, state: &State, layout: &Layout) -> f64 {
        match (
            self.lens,
            layout.focal_at(obs.camera, self.slices[obs.keyframe]),
        ) {
            (CameraLens::Pinhole, Some(column)) => 1.0 + state.calibration.values[column],
            _ => 1.0,
        }
    }

    /// Optical centre (m, world) of the camera that made `obs`.
    pub(super) fn camera_centre_world(&self, obs: &Observation, state: &State) -> Vec3F64 {
        self.cameras[obs.camera]
            .camera_from_body
            .compose(&state.keyframes[obs.keyframe].pose_bw)
            .camera_centre()
    }

    /// Unclamped depth (m) of `obs`'s landmark along its camera's axis.
    pub(super) fn depth_in_view(&self, obs: &Observation, state: &State, layout: &Layout) -> f64 {
        self.project(obs, state, layout).turned.z
    }

    /// Pixel residual (px) and depth residual (m) of an observation.
    fn residuals(obs: &Observation, projection: &Projection) -> ([f64; 2], Option<f64>) {
        (
            [
                projection.pixel[0] - obs.pixel[0],
                projection.pixel[1] - obs.pixel[1],
            ],
            obs.depth.map(|(z, _)| projection.point_cam.z - z),
        )
    }

    /// Kernel-weighted cost and the square roots of the kernel weights,
    /// reprojection then depth.
    fn kernel(&self, obs: &Observation, pixel: [f64; 2], depth: Option<f64>) -> (f64, f64, f64) {
        let (chi2, information, cauchy) = self.whitened(obs, pixel);
        let (w, mut cost) = match cauchy {
            Some(c_sq) => (
                information * CauchyKernel.weight(chi2, c_sq),
                0.5 * CauchyKernel.rho(chi2, c_sq),
            ),
            None => visual_huber(chi2, self.huber_reproj),
        };
        let mut w_depth = 0.0;
        if let (Some(r), Some((_, inv_sigma))) = (depth, obs.depth) {
            let (w, c) = visual_huber(r * r * inv_sigma * inv_sigma, self.huber_depth);
            cost += c;
            w_depth = w;
        }
        (cost, w.sqrt(), w_depth.sqrt())
    }

    /// Drops every active observation whose reprojection error at `state`
    /// exceeds `threshold_px`, or that is behind its camera; returns how many.
    pub(super) fn drop_outliers(&self, state: &State, layout: &Layout, threshold_px: f64) -> usize {
        let mut dropped = 0;
        for (o, obs) in self.observations.iter().enumerate() {
            if !obs.active.get() {
                continue;
            }
            let error = self.pixel_error(o, state, layout);
            if error > threshold_px || error.is_nan() {
                obs.active.set(false);
                dropped += 1;
            }
        }
        dropped
    }

    /// `T_bw` of every dump keyframe, in dump order: solved, or the start for
    /// one left out of the solve.
    pub(super) fn dump_body_poses(&self, session: &SessionDump, state: &State) -> Vec<Pose3d> {
        let mut poses: Vec<Pose3d> = session
            .keyframes
            .iter()
            .map(|kf| self.body_from_primary.compose(&kf.pose_cw.to_pose()))
            .collect();
        for (&slot, kf) in self.dump_index.iter().zip(&state.keyframes) {
            if let Some(pose) = poses.get_mut(slot) {
                *pose = kf.pose_bw;
            }
        }
        poses
    }

    /// Like [`Self::dump_body_poses`], but each solved pose re-expressed so
    /// that the factory extrinsic of the primary camera (camera 0) gives that
    /// camera's solved pose, its slice's rotation offset included:
    /// `T_bw' = T_cb⁻¹ · R(θ) · T_cb · T_bw`. An evaluator that composes body
    /// poses with the factory rig then sees the refined camera.
    pub(super) fn factory_rig_body_poses(
        &self,
        session: &SessionDump,
        state: &State,
        layout: &Layout,
    ) -> Vec<Pose3d> {
        let mut poses = self.dump_body_poses(session, state);
        let Some(primary) = self.cameras.first() else {
            return poses;
        };
        let body_from_camera = primary.camera_from_body.inverse();
        for (k, (&slot, kf)) in self.dump_index.iter().zip(&state.keyframes).enumerate() {
            let Some(column) = layout.rotation_at(0, self.slices[k]) else {
                continue;
            };
            let r_off = Pose3d::new(
                SO3F64::exp(state.calibration.vec3(column)).matrix(),
                Vec3F64::ZERO,
            );
            if let Some(pose) = poses.get_mut(slot) {
                *pose = body_from_camera
                    .compose(&r_off)
                    .compose(&primary.camera_from_body)
                    .compose(&kf.pose_bw);
            }
        }
        poses
    }

    /// Read the sigmas and outlier thresholds in raw fisheye pixels.
    pub(super) fn use_raw_fisheye_noise(&mut self) {
        for obs in &mut self.observations {
            let scale = self.cameras[obs.camera].fisheye_pixels_per_pinhole_pixel(obs.pixel);
            obs.image_scale = scale;
            obs.inv_sigma *= scale;
        }
    }

    /// Reprojection error (image px) at `state`; infinite behind the camera.
    pub(super) fn pixel_error(&self, o: usize, state: &State, layout: &Layout) -> f64 {
        let obs = &self.observations[o];
        let projection = self.project(obs, state, layout);
        if projection.point_cam.z < 0.0 {
            return f64::INFINITY;
        }
        let ([du, dv], _) = Self::residuals(obs, &projection);
        du.hypot(dv) * obs.image_scale
    }

    pub(super) fn observation_cost(&self, o: usize, state: &State, layout: &Layout) -> f64 {
        self.observation_cost_split(o, state, layout).0
    }

    /// Per landmark: summed cost of its active observations, and their count.
    pub(super) fn landmark_costs(&self, state: &State, layout: &Layout) -> Vec<(f64, usize)> {
        let mut out = vec![(0.0, 0); state.landmarks.len()];
        for (o, obs) in self.observations.iter().enumerate() {
            if obs.active.get() {
                let entry = &mut out[obs.landmark];
                entry.0 += self.observation_cost(o, state, layout);
                entry.1 += 1;
            }
        }
        out
    }

    /// [`Self::observation_cost`], and whether its reprojection term is past
    /// the kernel's knee: `chi2` above the Huber threshold or the Cauchy
    /// scale squared.
    pub(super) fn observation_cost_split(
        &self,
        o: usize,
        state: &State,
        layout: &Layout,
    ) -> (f64, bool) {
        let obs = &self.observations[o];
        let projection = self.project(obs, state, layout);
        let (pixel, depth) = Self::residuals(obs, &projection);
        let cost = self.kernel(obs, pixel, depth).0;
        let (chi2, _, cauchy) = self.whitened(obs, pixel);
        let past_knee = match cauchy {
            Some(c_sq) => chi2 > c_sq,
            // A zero threshold is no kernel, so no knee.
            None => self.huber_reproj > 0.0 && chi2 > self.huber_reproj,
        };
        (cost, past_knee)
    }

    /// The observation's rows at `state` (ORB-SLAM3 `EdgeMono`/`EdgeStereo`
    /// through `Rcb`, `G2oTypes.cc:349`).
    pub(super) fn linearize_observation(
        &self,
        o: usize,
        state: &State,
        layout: &Layout,
    ) -> ObservationRows {
        let obs = &self.observations[o];
        let camera = &self.cameras[obs.camera];
        let projection = self.project(obs, state, layout);
        let (pixel, depth) = Self::residuals(obs, &projection);
        let (_, sw_pixel, sw_depth) = self.kernel(obs, pixel, depth);
        let mut rows = ObservationRows::default();
        if let Some((column, _)) = projection.offset {
            for (d, slot) in rows.j_calibration[..3].iter_mut().enumerate() {
                *slot = Some((column + d, SVecF64::zeros()));
            }
        }
        if let Some(column) = projection.focal {
            rows.j_calibration[3] = Some((column, SVecF64::zeros()));
        }
        let p = projection.point_cam;
        let [mut du, mut dv] = pinhole_point_jacobian(
            projection.focal_scale * camera.fx,
            projection.focal_scale * camera.fy,
            p,
        );
        // ∂u/∂s = fx·x/z for the focal scale `fx (1 + s)`.
        let mut d_focal = [camera.fx * p.x / p.z, camera.fy * p.y / p.z];
        if let Some(seen) = &projection.seen {
            let [[xx, xy], [yx, yy]] = seen.jacobian;
            let aspect = camera.fx / camera.fy;
            (du, dv) = (du * xx + dv * (xy * aspect), du * (yx / aspect) + dv * yy);
            d_focal = [camera.fx * seen.by_focal[0], camera.fy * seen.by_focal[1]];
        }
        // A clamped depth is a constant: neither the pixel nor the depth row
        // moves with it.
        let depth_row = if projection.clamped {
            du.z = 0.0;
            dv.z = 0.0;
            Vec3F64::ZERO
        } else {
            Vec3F64::new(0.0, 0.0, 1.0)
        };
        let s = sw_pixel * obs.inv_sigma;
        let point = state.landmarks[obs.landmark];
        rows.set(0, du * s, pixel[0] * s, d_focal[0] * s, &projection, point);
        rows.set(1, dv * s, pixel[1] * s, d_focal[1] * s, &projection, point);
        if let (Some(r), Some((_, inv_sigma))) = (depth, obs.depth) {
            let s = sw_depth * inv_sigma;
            rows.set(2, depth_row * s, r * s, 0.0, &projection, point);
        }
        rows
    }

    /// Per landmark, the keyframes of its active observations, ascending and
    /// distinct.
    pub(super) fn observers(&self) -> Vec<Vec<usize>> {
        self.by_landmark
            .iter()
            .map(|obs| {
                let mut keyframes: Vec<usize> = obs
                    .iter()
                    .filter_map(|&o| self.observations.get(o))
                    .filter(|o| o.active.get())
                    .map(|o| o.keyframe)
                    .collect();
                keyframes.sort_unstable();
                keyframes.dedup();
                keyframes
            })
            .collect()
    }
}

impl ObservationRows {
    /// Row `row` from `a = ∂r/∂p_c` (whitened, weighted): `∂r/∂p_w = R_cwᵀ a`
    /// is also the `ρ` part, `p_w × R_cwᵀ a` the `ω` part, and the rotation
    /// offset reads `J_l(θ)ᵀ (p_c × a)` (`p_c = Exp(θ) q`, unclamped).
    fn set(
        &mut self,
        row: usize,
        a: Vec3F64,
        residual: f64,
        d_focal: f64,
        projection: &Projection,
        point_world: Vec3F64,
    ) {
        let b = projection.rotation_cw.transpose() * a;
        let omega = point_world.cross(b);
        self.residual[row] = residual;
        for (d, (vb, vo)) in b.to_array().into_iter().zip(omega.to_array()).enumerate() {
            self.j_point[(row, d)] = vb;
            self.j_pose[(row, d)] = vb;
            self.j_pose[(row, d + 3)] = vo;
        }
        if let Some((_, theta)) = projection.offset {
            let g = SO3F64::left_jacobian(theta).transpose() * projection.turned.cross(a);
            for (d, v) in g.to_array().into_iter().enumerate() {
                if let Some((_, j)) = self.j_calibration[d].as_mut() {
                    j[row] = v;
                }
            }
        }
        if let Some((_, j)) = self.j_calibration[3].as_mut() {
            j[row] = d_focal;
        }
    }
}

/// Rows `∂u/∂p_c` and `∂v/∂p_c` of a pinhole projection at `point_cam`
/// (px/m); kornia-3d keeps its copy private to the PnP refinement.
fn pinhole_point_jacobian(fx: f64, fy: f64, point_cam: Vec3F64) -> [Vec3F64; 2] {
    let iz = 1.0 / point_cam.z;
    [
        Vec3F64::new(fx * iz, 0.0, -fx * point_cam.x * iz * iz),
        Vec3F64::new(0.0, fy * iz, -fy * point_cam.y * iz * iz),
    ]
}

/// Dump positions of the stamped keyframes, by time: the solve's order.
fn stamped_by_time(session: &SessionDump) -> Vec<usize> {
    let mut dump_index: Vec<usize> = session
        .keyframes
        .iter()
        .enumerate()
        .filter(|(_, kf)| kf.timestamp_sec.is_finite())
        .map(|(i, _)| i)
        .collect();
    dump_index.sort_by(|&a, &b| {
        let t = |i: usize| session.keyframes.get(i).map_or(0.0, |kf| kf.timestamp_sec);
        t(a).total_cmp(&t(b))
    });
    dump_index
}

/// The observations of `keyframes` (solve order) and, per dump landmark, the
/// indices of its observations; a landmark id or camera the dump does not
/// hold refuses the session.
fn observations(
    session: &SessionDump,
    keyframes: &[&SessionKeyframe],
    cameras: usize,
    (visual, stereo_depth): (VisualInformation, StereoDepthSigma),
    layout: &Layout,
) -> Result<(Vec<Observation>, Vec<Vec<usize>>), OfflineBaError> {
    // Focal × baseline (px·m), only for a rectified pair: `Disparity` falls
    // back to `Fixed` on any other rig, as on the local path.
    let bf = session.rig.stereo_bf().map(|bf| bf as f32);
    let landmark_slot = landmark_slots(session)?;
    let pyramid = ScalePyramid {
        factor: session.scale_factor,
        ..ScalePyramid::ORB
    };
    let mut observations = Vec::new();
    let mut by_landmark = vec![Vec::new(); session.landmarks.len()];
    for (keyframe, kf) in keyframes.iter().enumerate() {
        for obs in &kf.observations {
            let camera = usize::from(obs.camera);
            let landmark =
                *landmark_slot
                    .get(&obs.landmark)
                    .ok_or(OfflineBaError::IndexOutOfRange {
                        keyframe: kf.kf_idx,
                        what: "landmark",
                        index: u64::from(obs.landmark),
                    })?;
            if camera >= cameras {
                return Err(OfflineBaError::IndexOutOfRange {
                    keyframe: kf.kf_idx,
                    what: "camera",
                    index: u64::from(obs.camera),
                });
            }
            let pixel_sigma = f64::from(visual.sigma_px(obs.octave, pyramid));
            // `f·B/d` reads the depth under the factory focal, so a focal
            // state would be pulled back by it; a rotation offset turns the
            // camera about its centre and the row still measures `z`.
            let depth = obs
                .depth
                .filter(|&z| camera == 0 && !layout.focal_states() && z > 0.0)
                .map(|z| {
                    let sigma = stereo_depth.sigma_m(z, bf);
                    (f64::from(z), 1.0 / f64::from(sigma))
                });
            if let Some(list) = by_landmark.get_mut(landmark) {
                list.push(observations.len());
            }
            observations.push(Observation {
                keyframe,
                landmark,
                camera,
                pixel: [f64::from(obs.u), f64::from(obs.v)],
                inv_sigma: 1.0 / pixel_sigma,
                image_scale: 1.0,
                depth,
                active: Active::new(true),
            });
        }
    }
    Ok((observations, by_landmark))
}

/// Slot of each dump landmark by its id; a repeated id is refused, since
/// observations could not tell the two apart.
fn landmark_slots(session: &SessionDump) -> Result<HashMap<u32, usize>, OfflineBaError> {
    let mut slots = HashMap::with_capacity(session.landmarks.len());
    for (slot, landmark) in session.landmarks.iter().enumerate() {
        if slots.insert(landmark.idx, slot).is_some() {
            return Err(OfflineBaError::InvalidSession("landmarks (repeated idx)"));
        }
    }
    Ok(slots)
}

fn cameras(session: &SessionDump, body_from_primary: &Pose3d) -> Vec<Camera> {
    let primary_from_body = body_from_primary.inverse();
    session
        .rig
        .cameras
        .iter()
        .map(|c| Camera {
            fx: c.fx,
            fy: c.fy,
            cx: c.cx,
            cy: c.cy,
            camera_from_body: c
                .primary_from_camera
                .to_pose()
                .inverse()
                .compose(&primary_from_body),
            centre: Vec3F64::from_array(c.primary_from_camera.translation),
        })
        .collect()
}

fn start_state(kf: &SessionKeyframe, body_from_primary: &Pose3d) -> KeyframeState {
    KeyframeState {
        pose_bw: body_from_primary.compose(&kf.pose_cw.to_pose()),
        velocity: Vec3F64::from_array(kf.velocity_world),
        bias: ImuBias {
            gyro: Vec3F64::from_array(kf.bias_gyro),
            accel: Vec3F64::from_array(kf.bias_accel),
        },
    }
}

/// Slice of each keyframe when the recording is cut into `slices` equal spans.
fn time_slices(timestamps: &[f64], slices: usize) -> Vec<usize> {
    let (Some(&first), Some(&last)) = (timestamps.first(), timestamps.last()) else {
        return Vec::new();
    };
    let span = last - first;
    let last_slice = slices.saturating_sub(1);
    timestamps
        .iter()
        .map(|&t| {
            if span > 0.0 {
                (((t - first) / span * slices as f64) as usize).min(last_slice)
            } else {
                0
            }
        })
        .collect()
}
