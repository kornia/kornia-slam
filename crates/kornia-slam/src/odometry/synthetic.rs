//! A stereo-inertial head walk with exact pixels, for the window's tests:
//! `HeadWalk` turned into the window's z-up world, a rectified stereo pair
//! or a non-rectified Fisheye624 pair looking along the body's +Z, and
//! points 2-8 m around the path.

use kornia_3d::camera::{Camera, CameraModel, PinholeCamera};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_sensors::imu::{GRAVITY_MAGNITUDE, ImuBias, ImuMeasurement, ImuNoise};

use super::state::FrameId;
use super::window::{Observation, StereoView, ViewCamera};
use crate::inertial::nav_state::FrameNavState;
use kornia_factors::reprojection::RectifiedPinhole;

pub(crate) const FRAME_DT: f64 = 0.05;
pub(crate) const WIDTH: f64 = 752.0;
pub(crate) const HEIGHT: f64 = 480.0;
pub(crate) const BASELINE_M: f64 = 0.11;
/// Raw image size of the fisheye pair ([`crate::rig::tests::aria_lens`]).
const FISHEYE_WIDTH: f64 = 640.0;
const FISHEYE_HEIGHT: f64 = 480.0;
/// `HeadWalk`'s gravity, on +Y.
const WALK_GRAVITY: [f64; 3] = [0.0, GRAVITY_MAGNITUDE, 0.0];
const POINTS: usize = 2000;
const BORDER_PX: f64 = 10.0;

pub(crate) fn camera() -> PinholeCamera {
    PinholeCamera {
        fx: 435.0,
        fy: 435.0,
        cx: 376.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

/// The left and right views of the rectified pair.
pub(crate) fn stereo_views() -> [StereoView; 2] {
    [
        StereoView {
            camera: ViewCamera::Rectified(RectifiedPinhole(camera())),
            camera_from_primary: Pose3d::IDENTITY,
        },
        StereoView {
            camera: ViewCamera::Rectified(RectifiedPinhole(camera())),
            camera_from_primary: Pose3d::new(
                Mat3F64::IDENTITY,
                Vec3F64::new(-BASELINE_M, 0.0, 0.0),
            ),
        },
    ]
}

/// A non-rectified Fisheye624 pair: the Aria lens in both, the second
/// 0.11 m to the right, turned 25° outward about its y axis and 3° about
/// x, so neither rows nor the pinhole model line them up.
pub(crate) fn fisheye_views() -> [StereoView; 2] {
    let lens = || ViewCamera::Model(Camera::from(crate::rig::tests::aria_lens()));
    let turn = SO3F64::exp(Vec3F64::new(3f64.to_radians(), 25f64.to_radians(), 0.0)).matrix();
    let primary_from_right = Pose3d::new(turn, Vec3F64::new(BASELINE_M, 0.0, 0.0));
    [
        StereoView {
            camera: lens(),
            camera_from_primary: Pose3d::IDENTITY,
        },
        StereoView {
            camera: lens(),
            camera_from_primary: primary_from_right.inverse(),
        },
    ]
}

/// `T_bc`: the camera a few centimetres off the body origin, turned 20°
/// about a skew axis so a mixed-up `R_bc` cannot pass.
pub(crate) fn camera_to_body() -> Pose3d {
    let axis = Vec3F64::new(1.0, -2.0, 1.5);
    let rotation = SO3F64::exp(axis * (20f64.to_radians() / axis.length())).matrix();
    Pose3d::new(rotation, Vec3F64::new(0.03, -0.01, 0.02))
}

pub(crate) fn gravity() -> Vec3F64 {
    Vec3F64::new(0.0, 0.0, -GRAVITY_MAGNITUDE)
}

/// `HeadWalk`'s world (gravity on +Y) into the window's (gravity on −Z):
/// `(x, y, z) → (x, z, −y)`.
fn to_z_up() -> Mat3F64 {
    Mat3F64::from_cols(
        Vec3F64::new(1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 0.0, -1.0),
        Vec3F64::new(0.0, 1.0, 0.0),
    )
}

pub(crate) struct StereoWalk {
    pub states: Vec<BodyState>,
    pub readings: Vec<ImuMeasurement>,
    pub points: Vec<Vec3F64>,
    pub bias: ImuBias,
}

impl StereoWalk {
    /// `seconds` of the walk at 1 kHz with constant biases; readings with
    /// white noise at `noise` when given.
    pub(crate) fn new(seconds: f64, bias: ImuBias, noise: Option<(ImuNoise, u64)>) -> Self {
        let walk = HeadWalk {
            origin: Vec3F64::ZERO,
            accel_bias: bias.accel,
            gyro_bias: bias.gyro,
        };
        let steps = (seconds / HEAD_WALK_IMU_DT).round() as usize;
        let (states, mut readings) = walk.simulate(steps, Vec3F64::from_array(WALK_GRAVITY));
        let fix = to_z_up();
        let states = states
            .into_iter()
            .map(|s| BodyState {
                r_wb: fix * s.r_wb,
                position: fix * s.position,
                velocity: fix * s.velocity,
            })
            .collect();
        if let Some((calib, seed)) = noise {
            let mut gauss = Gauss(seed);
            let scale = 1.0 / HEAD_WALK_IMU_DT.sqrt();
            for r in &mut readings {
                r.gyro += gauss.vec3(calib.gyro_noise * scale);
                r.accel += gauss.vec3(calib.accel_noise * scale);
            }
        }
        Self {
            states,
            readings,
            points: points(),
            bias,
        }
    }

    pub(crate) fn frames(&self) -> usize {
        ((self.states.len() - 1) as f64 * HEAD_WALK_IMU_DT / FRAME_DT).floor() as usize + 1
    }

    pub(crate) fn time(frame: usize) -> f64 {
        frame as f64 * FRAME_DT
    }

    pub(crate) fn id(frame: usize) -> FrameId {
        (Self::time(frame) * 1e9).round() as FrameId
    }

    fn body(&self, frame: usize) -> &BodyState {
        let index = (Self::time(frame) / HEAD_WALK_IMU_DT).round() as usize;
        &self.states[index.min(self.states.len() - 1)]
    }

    /// The true camera-0 state at `frame`, biases included.
    pub(crate) fn truth(&self, frame: usize) -> FrameNavState {
        let body = self.body(frame);
        let pose_wb = Pose3d::new(body.r_wb, body.position);
        FrameNavState {
            pose_cw: camera_to_body().inverse().compose(&pose_wb.inverse()),
            velocity: body.velocity,
            bias: self.bias,
        }
    }

    /// Readings stamped in `(t0, t1]`.
    pub(crate) fn samples(&self, t0: f64, t1: f64) -> &[ImuMeasurement] {
        let start = self.readings.partition_point(|r| r.timestamp <= t0 + 1e-9);
        let end = self.readings.partition_point(|r| r.timestamp <= t1 + 1e-9);
        &self.readings[start..end]
    }

    /// The first reading at or after `t`.
    pub(crate) fn accel_at(&self, t: f64) -> Vec3F64 {
        let k = self.readings.partition_point(|r| r.timestamp < t - 1e-9);
        self.readings[k.min(self.readings.len() - 1)].accel
    }

    /// Every point the left camera sees inside the border, and its right
    /// pixel when the right camera sees it too; sorted by (camera, id).
    pub(crate) fn observations(
        &self,
        frame: usize,
        noise: Option<(&mut Gauss, f64)>,
    ) -> Vec<Observation> {
        self.observations_in(&stereo_views(), frame, noise)
    }

    /// [`Self::observations`] through `views`.
    pub(crate) fn observations_in(
        &self,
        views: &[StereoView; 2],
        frame: usize,
        noise: Option<(&mut Gauss, f64)>,
    ) -> Vec<Observation> {
        let truth = self.truth(frame);
        let mut noise = noise;
        let mut out: Vec<Observation> = Vec::new();
        let mut right: Vec<Observation> = Vec::new();
        for (id, point) in self.points.iter().enumerate() {
            let Some(left) = project(&views[0], &truth.pose_cw, point) else {
                continue;
            };
            let mut push = |list: &mut Vec<Observation>, camera: u8, pixel: [f64; 2]| {
                let mut pixel = pixel;
                if let Some((gauss, sigma)) = noise.as_mut() {
                    pixel[0] += gauss.normal() * *sigma;
                    pixel[1] += gauss.normal() * *sigma;
                }
                list.push(Observation {
                    landmark: id as u64,
                    camera,
                    pixel,
                    own: camera == 0,
                });
            };
            push(&mut out, 0, left);
            if let Some(pixel) = project(&views[1], &truth.pose_cw, point) {
                push(&mut right, 1, pixel);
            }
        }
        out.extend(right);
        out
    }
}

fn project(view: &StereoView, pose_cw: &Pose3d, point: &Vec3F64) -> Option<[f64; 2]> {
    let p = view
        .camera_from_primary
        .compose(pose_cw)
        .transform_point(point);
    if p.z < 0.5 {
        return None;
    }
    let ([u, v], (width, height)) = match &view.camera {
        ViewCamera::Rectified(c) => {
            let c = &c.0;
            (
                [c.fx * p.x / p.z + c.cx, c.fy * p.y / p.z + c.cy],
                (WIDTH, HEIGHT),
            )
        }
        ViewCamera::Model(c) => {
            let pixel = c.project(&p)?;
            ([pixel.x, pixel.y], (FISHEYE_WIDTH, FISHEYE_HEIGHT))
        }
    };
    (u >= BORDER_PX && v >= BORDER_PX && u <= width - BORDER_PX && v <= height - BORDER_PX)
        .then_some([u, v])
}

/// Points 2-8 m off the walk's 6 m circle, inside and outside it, within
/// 1.5 m of head height.
fn points() -> Vec<Vec3F64> {
    let mut gauss = Gauss(0x9e37_79b9_7f4a_7c15);
    let fix = to_z_up();
    // The circle's centre in HeadWalk's world is (6, 0, 0).
    let centre = fix * Vec3F64::new(6.0, 0.0, 0.0);
    (0..POINTS)
        .map(|k| {
            let angle = gauss.uniform() * std::f64::consts::TAU;
            let off = 2.0 + 6.0 * gauss.uniform();
            let radius = if k % 3 == 0 {
                (6.0 - off).max(0.3)
            } else {
                6.0 + off
            };
            let height = 3.0 * gauss.uniform() - 1.5;
            centre + Vec3F64::new(radius * angle.cos(), radius * angle.sin(), height)
        })
        .collect()
}

/// Deterministic standard-normal draws (xorshift64* and Box-Muller), so the
/// synthetic tests are reproducible without a `rand` dependency.
pub(crate) struct Gauss(pub(crate) u64);

impl Gauss {
    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub(crate) fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }

    pub(crate) fn vec3(&mut self, sigma: f64) -> Vec3F64 {
        Vec3F64::new(self.normal(), self.normal(), self.normal()) * sigma
    }
}

/// IMU sample period of [`HeadWalk`], seconds (1 kHz, as LaMAria's).
pub(crate) const HEAD_WALK_IMU_DT: f64 = 1e-3;

/// A head-mounted walk in the gravity-on-+Y world: 1.2 m/s forward on a
/// 0.2 rad/s yaw (a 6 m circle), 4 cm lateral sway at 0.9 Hz, 2 cm vertical
/// bob at 1.8 Hz, and pitch and roll nods of 2° and 1.5°, so tilt, scale and
/// the accel bias are all observable. The body frame looks along +Z.
pub(crate) struct HeadWalk {
    pub(crate) origin: Vec3F64,
    pub(crate) accel_bias: Vec3F64,
    pub(crate) gyro_bias: Vec3F64,
}

/// One body state of a [`HeadWalk`]: `R_wb`, the body origin and its
/// velocity in the world.
#[derive(Clone, Copy)]
pub(crate) struct BodyState {
    pub(crate) r_wb: Mat3F64,
    pub(crate) position: Vec3F64,
    pub(crate) velocity: Vec3F64,
}

impl HeadWalk {
    const SPEED: f64 = 1.2;
    const YAW_RATE: f64 = 0.2;

    fn yaw(t: f64) -> f64 {
        Self::YAW_RATE * t
    }

    fn guide_position(t: f64) -> Vec3F64 {
        let (psi, radius) = (Self::yaw(t), Self::SPEED / Self::YAW_RATE);
        let lateral = Vec3F64::new(psi.cos(), 0.0, -psi.sin());
        Vec3F64::new(radius * (1.0 - psi.cos()), 0.0, radius * psi.sin())
            + lateral * (0.04 * (std::f64::consts::TAU * 0.9 * t).sin())
            + Vec3F64::new(0.0, 0.02 * (std::f64::consts::TAU * 1.8 * t).sin(), 0.0)
    }

    fn guide_rotation(t: f64) -> Mat3F64 {
        let pitch = 2f64.to_radians() * (std::f64::consts::TAU * 0.5 * t + 0.3).sin();
        let roll = 1.5f64.to_radians() * (std::f64::consts::TAU * 0.9 * t).sin();
        SO3F64::exp(Vec3F64::new(0.0, Self::yaw(t), 0.0)).matrix()
            * SO3F64::exp(Vec3F64::new(pitch, 0.0, 0.0)).matrix()
            * SO3F64::exp(Vec3F64::new(0.0, 0.0, roll)).matrix()
    }

    /// `steps + 1` states at `i · HEAD_WALK_IMU_DT` and the `steps` readings
    /// between them, reading `i` stamped at the end of interval `i` and held
    /// over it. The states are the readings integrated as the `Hold`
    /// preintegration does, so an edge at the true bias is exact to round-off.
    pub(crate) fn simulate(
        &self,
        steps: usize,
        gravity: Vec3F64,
    ) -> (Vec<BodyState>, Vec<ImuMeasurement>) {
        let dt = HEAD_WALK_IMU_DT;
        let stamp = |i: usize| i as f64 * dt;
        let guide_accel = |t: f64| {
            (Self::guide_position(t + dt) - Self::guide_position(t) * 2.0
                + Self::guide_position(t - dt))
                * (1.0 / (dt * dt))
        };
        let mut state = BodyState {
            r_wb: Self::guide_rotation(0.0),
            position: self.origin + Self::guide_position(0.0),
            velocity: (Self::guide_position(dt) - Self::guide_position(-dt)) * (0.5 / dt),
        };
        let mut states = vec![state];
        let mut readings = Vec::with_capacity(steps);
        for i in 0..steps {
            let (t0, t1) = (stamp(i), stamp(i + 1));
            let h = t1 - t0;
            let omega = SO3F64::from_matrix(
                &(Self::guide_rotation(t0).transpose() * Self::guide_rotation(t1)),
            )
            .log()
                * (1.0 / h);
            let accel_world = guide_accel(t0);
            let specific = state.r_wb.transpose() * (accel_world - gravity);
            readings.push(ImuMeasurement {
                timestamp: t1,
                gyro: omega + self.gyro_bias,
                accel: specific + self.accel_bias,
            });
            let a = state.r_wb * specific + gravity;
            state.position = state.position + state.velocity * h + a * (0.5 * h * h);
            state.velocity += a * h;
            state.r_wb *= SO3F64::exp(omega * h).matrix();
            states.push(state);
        }
        (states, readings)
    }
}
