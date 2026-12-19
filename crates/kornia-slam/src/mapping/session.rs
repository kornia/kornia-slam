//! A recorded session: the keyframes, landmarks and IMU samples of an online
//! run, for an offline global VI-BA. Plain arrays keep serde off kornia-rs
//! types; a reader refuses a dump whose [`SessionDump::version`] differs.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{SO3F64, Vec3F64};
use kornia_sensors::SensorRig;

use super::map::{Keyframe, Map};

/// Version of [`SessionDump`] this crate writes and reads.
pub const SESSION_DUMP_VERSION: u32 = 2;

/// A rigid transform as a unit quaternion `[x, y, z, w]` and a translation
/// (m); which frames it maps between is stated where it is used.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionPose {
    pub rotation_xyzw: [f64; 4],
    pub translation: [f64; 3],
}

impl SessionPose {
    /// `pose` as a quaternion and a translation.
    pub fn from_pose(pose: &Pose3d) -> Self {
        Self {
            rotation_xyzw: SO3F64::from_matrix(&pose.rotation).to_array(),
            translation: pose.translation.to_array(),
        }
    }

    /// The pose, its quaternion normalized.
    pub fn to_pose(&self) -> Pose3d {
        let q = self.rotation_xyzw;
        let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        Pose3d::new(
            SO3F64::from_array(q.map(|v| v / norm)).matrix(),
            Vec3F64::from_array(self.translation),
        )
    }
}

/// One rig camera: the pinhole its undistorted keypoints are measured in.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionCamera {
    /// Focal lengths and principal point, px.
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// Image size, px.
    pub width: u32,
    pub height: u32,
    /// `T_PC`, as `RigCamera::primary_from_camera`.
    pub primary_from_camera: SessionPose,
}

/// The rig a session was recorded with: camera 0 is the primary.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionRig {
    pub cameras: Vec<SessionCamera>,
    /// Primary camera to body (IMU), `X_b = T_bc · X_c`; `None` when the rig
    /// has no IMU extrinsic.
    pub camera_to_body: Option<SessionPose>,
    /// `[gyro_noise, accel_noise, gyro_bias_noise, accel_bias_noise]`, as
    /// `ImuNoise` (continuous-time densities).
    pub imu_noise: [f64; 4],
}

impl SessionRig {
    /// Stereo `bf = fx * baseline` (px·m) when the rig is a rectified pair,
    /// as `SensorRig::stereo_bf`: two cameras with equal intrinsics, the second
    /// translated along `+x` only. A dump keeps only the pinhole each camera's
    /// undistorted keypoints are measured in, so the lens model and distortion
    /// that `SensorRig` also checks are not recorded. `None` otherwise.
    pub fn stereo_bf(&self) -> Option<f64> {
        let [left, right] = self.cameras.as_slice() else {
            return None;
        };
        let same = [left.fx, left.fy, left.cx, left.cy] == [right.fx, right.fy, right.cx, right.cy];
        let SessionPose {
            rotation_xyzw: [qx, qy, qz, qw],
            translation: [tx, ty, tz],
        } = right.primary_from_camera;
        let rectified = [qx, qy, qz] == [0.0; 3] && qw != 0.0 && tx > 0.0 && [ty, tz] == [0.0; 2];
        (same && rectified).then_some(left.fx * tx)
    }
}

/// One keypoint of a keyframe matched to a landmark.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionObservation {
    /// [`SessionLandmark::idx`] of the landmark seen.
    pub landmark: u32,
    /// Index into [`SessionRig::cameras`].
    pub camera: u8,
    /// Pyramid level the keypoint was detected at ([`SessionDump::scale_factor`]).
    pub octave: u8,
    /// Undistorted pixel in `camera`, px.
    pub u: f32,
    pub v: f32,
    /// Stereo depth (m) when the frame had one.
    pub depth: Option<f32>,
}

/// A live keyframe at the dump, with its inertial state and observations.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionKeyframe {
    /// The system's frame index of the keyframe.
    pub kf_idx: u64,
    /// The time (s, on the IMU samples' clock) the system processed the
    /// keyframe's frame at, which the offline IMU edges compare against the
    /// samples' `t`; NaN for a keyframe tracked before recording began.
    pub timestamp_sec: f64,
    /// The frame's stamp (ns) for output: the source's own when the recorder
    /// had it, else the nearest ns of `timestamp_sec`; `None` when that is
    /// NaN or outside `i64`.
    pub timestamp_ns: Option<i64>,
    /// World to primary camera, `T_cw`.
    pub pose_cw: SessionPose,
    /// Body velocity in the world frame, m/s.
    pub velocity_world: [f64; 3],
    /// Gyro bias, rad/s, and accelerometer bias, m/s², in the body frame.
    pub bias_gyro: [f64; 3],
    pub bias_accel: [f64; 3],
    /// The map seed the keyframe was built after: a re-seed starts a new one.
    pub segment: u32,
    /// Whether its segment's world was the inertially aligned one at the dump
    /// (gravity [`SessionDump::gravity_world`], metric): a later alignment
    /// of another segment moves the whole map.
    pub imu_initialized: bool,
    /// No IMU edge joins it to the keyframe before it: the online IMU chain
    /// restarted here, after a relocalization jump.
    pub imu_chain_start: bool,
    pub observations: Vec<SessionObservation>,
}

/// A live landmark at the dump.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionLandmark {
    /// The map's id of the landmark, which observations name.
    pub idx: u32,
    /// Position in the world frame, m.
    pub position_world: [f64; 3],
}

/// One IMU reading as fed to the system.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImuSample {
    /// Stamp, s, on the camera frames' clock.
    pub t: f64,
    /// Angular rate, rad/s, and specific force, m/s², in the body frame.
    pub gyro: [f64; 3],
    pub accel: [f64; 3],
}

/// A measured relative pose between two keyframes (a revisit edge): body
/// `T_ij = T_bw,i · T_bw,j⁻¹`, keyframes named by `kf_idx`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionRelativePose {
    pub kf_i: u64,
    pub kf_j: u64,
    pub i_from_j: SessionPose,
}

/// A recorded session: what an offline global VI-BA needs of an online run.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SessionDump {
    /// Read first: [`SESSION_DUMP_VERSION`] when written by this crate.
    pub version: u32,
    pub rig: SessionRig,
    /// Scale factor between consecutive levels of the detection pyramid.
    pub scale_factor: f64,
    pub keyframes: Vec<SessionKeyframe>,
    pub landmarks: Vec<SessionLandmark>,
    /// Ordered by time, as fed to the system.
    pub imu: Vec<ImuSample>,
    /// The online world's gravity at the dump (m/s²); the IMU edges hold it fixed.
    pub gravity_world: [f64; 3],
    /// Revisit edges; a dump without any is written as before this field.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub revisit_edges: Vec<SessionRelativePose>,
}

/// The rig of `rig` as a dump records it: each camera's measurement pinhole.
pub fn session_rig(rig: &SensorRig) -> SessionRig {
    let noise = rig.imu_noise();
    SessionRig {
        cameras: rig
            .cameras()
            .iter()
            .map(|c| {
                let pinhole = c.pinhole();
                SessionCamera {
                    fx: pinhole.fx,
                    fy: pinhole.fy,
                    cx: pinhole.cx,
                    cy: pinhole.cy,
                    width: c.size.width as u32,
                    height: c.size.height as u32,
                    primary_from_camera: SessionPose::from_pose(&c.primary_from_camera),
                }
            })
            .collect(),
        camera_to_body: rig
            .camera_to_body()
            .map(|pose| SessionPose::from_pose(&pose)),
        imu_noise: [
            noise.gyro_noise,
            noise.accel_noise,
            noise.gyro_bias_noise,
            noise.accel_bias_noise,
        ],
    }
}

/// The nearest whole ns of `timestamp_sec`; `None` when it is not finite or
/// does not fit an `i64`.
pub fn nearest_ns(timestamp_sec: f64) -> Option<i64> {
    let ns = (timestamp_sec * 1e9).round();
    // `i64::MAX as f64` rounds up to 2^63, which does not fit.
    (ns.is_finite() && ns >= i64::MIN as f64 && ns < i64::MAX as f64).then_some(ns as i64)
}

/// What a recording knows of a keyframe beyond the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyframeTag {
    /// [`SessionKeyframe::segment`].
    pub segment: u32,
    /// [`SessionKeyframe::imu_initialized`].
    pub imu_initialized: bool,
    /// [`SessionKeyframe::imu_chain_start`].
    pub imu_chain_start: bool,
}

/// Live keyframes and landmarks of `map`, tagged by `tag_of` and stamped by
/// `stamp_of` (seconds and ns; a keyframe holds no stamp of its own).
/// Observations of
/// a landmark the map no longer holds, or of a keypoint the camera cannot
/// undistort, are left out.
pub fn snapshot_map<D>(
    map: &Map<D>,
    rig: &SensorRig,
    tag_of: impl Fn(usize) -> KeyframeTag,
    stamp_of: impl Fn(usize) -> (f64, Option<i64>),
) -> (Vec<SessionKeyframe>, Vec<SessionLandmark>) {
    let points = map.map_points();
    let live = |mp: usize| points.get(mp).is_some_and(|p| !p.culled);
    let camera = rig.primary().pinhole();
    let keyframes = map
        .keyframes()
        .iter()
        .map(|kf| {
            let tag = tag_of(kf.frame.idx);
            let (timestamp_sec, timestamp_ns) = stamp_of(kf.frame.idx);
            SessionKeyframe {
                kf_idx: kf.frame.idx as u64,
                timestamp_sec,
                timestamp_ns,
                pose_cw: SessionPose::from_pose(&kf.frame.pose_world_to_cam),
                velocity_world: kf.velocity_world.to_array(),
                bias_gyro: kf.imu_bias.gyro.to_array(),
                bias_accel: kf.imu_bias.accel.to_array(),
                segment: tag.segment,
                imu_initialized: tag.imu_initialized,
                imu_chain_start: tag.imu_chain_start,
                observations: observations(kf, &camera, &live),
            }
        })
        .collect();
    let landmarks = points
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.culled)
        // An id past `u32` is left out, as its observations are.
        .filter_map(|(idx, p)| {
            Some(SessionLandmark {
                idx: u32::try_from(idx).ok()?,
                position_world: p.position.to_array(),
            })
        })
        .collect();
    (keyframes, landmarks)
}

fn observations<D>(
    kf: &Keyframe<D>,
    camera: &kornia_3d::camera::PinholeCamera,
    live: &impl Fn(usize) -> bool,
) -> Vec<SessionObservation> {
    kf.map_point_by_desc_idx
        .iter()
        .enumerate()
        .filter_map(|(i, mp)| {
            let landmark = mp.filter(|&mp| live(mp))?;
            let [u, v] = kf.frame.undistorted_xy(i, camera)?;
            Some(SessionObservation {
                landmark: u32::try_from(landmark).ok()?,
                camera: u8::try_from(kf.frame.camera_of(i)).ok()?,
                octave: kf.frame.features.octaves.get(i).copied().unwrap_or(0),
                u,
                v,
                depth: kf.frame.stereo_depth(i),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_3d::camera::PinholeCamera;
    use kornia_image::ImageSize;

    /// The dump's rectified-pair test gives the rig's `f·b`, and none for a
    /// single camera.
    #[test]
    fn stereo_bf_matches_the_rig() {
        let camera = PinholeCamera {
            fx: 435.0,
            fy: 434.0,
            cx: 188.0,
            cy: 120.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let size = ImageSize {
            width: 376,
            height: 240,
        };
        let stereo = SensorRig::rectified_stereo(camera.clone(), size, 0.11);
        assert_eq!(session_rig(&stereo).stereo_bf(), stereo.stereo_bf());
        assert!(stereo.stereo_bf().is_some());
        assert_eq!(
            session_rig(&SensorRig::mono(camera, size)).stereo_bf(),
            None
        );
    }

    /// A EuRoC-scale stamp keeps its nearest ns; NaN and an out-of-range
    /// time have none.
    #[test]
    fn nearest_ns_is_none_outside_i64() {
        assert_eq!(nearest_ns(1.5), Some(1_500_000_000));
        assert_eq!(nearest_ns(f64::NAN), None);
        assert_eq!(nearest_ns(1e10), None);
        assert_eq!(nearest_ns(-1e10), None);
        assert!(nearest_ns(1_403_636_579.763_555_6).is_some());
    }

    #[test]
    fn a_pose_survives_the_quaternion_round_trip() {
        let pose = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.3, -0.2, 0.9)).matrix(),
            Vec3F64::new(1.0, -2.0, 3.0),
        );
        let back = SessionPose::from_pose(&pose).to_pose();
        let diff = (back.rotation - pose.rotation).to_cols_array();
        assert!(diff.iter().all(|v| v.abs() < 1e-12), "{diff:?}");
        assert_eq!(back.translation, pose.translation);
    }
}
