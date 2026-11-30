//! Analytic walks with exact IMU streams for the offline solver tests.

use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};

/// Start velocity (m/s) of the synthetic walk and its acceleration
/// `A + W sin(ω t)` (m/s², rad/s). A constant acceleration alone would leave
/// scale to the free accel bias: `b_a = (1 - s) A` fits a world scaled by `s`
/// exactly. The varying part makes scale observable; roll, pitch and gravity
/// need the body to turn too ([`Sampling::Rotating`]).
const VELOCITY: [f64; 3] = [0.5, 0.0, 0.0];
const ACCELERATION: [f64; 3] = [0.4, 0.0, 0.2];
const WOBBLE: [f64; 3] = [0.3, 0.2, -0.3];
const WOBBLE_RAD_S: f64 = 3.0;

pub(super) fn body_position(t: f64) -> Vec3F64 {
    let w = WOBBLE_RAD_S;
    Vec3F64::from_array(VELOCITY) * t
        + Vec3F64::from_array(ACCELERATION) * (0.5 * t * t)
        + Vec3F64::from_array(WOBBLE) * (t / w - (w * t).sin() / (w * w))
}

pub(super) fn body_velocity(t: f64) -> [f64; 3] {
    let w = WOBBLE_RAD_S;
    (Vec3F64::from_array(VELOCITY)
        + Vec3F64::from_array(ACCELERATION) * t
        + Vec3F64::from_array(WOBBLE) * ((1.0 - (w * t).cos()) / w))
        .to_array()
}

/// How the synthetic body moves and the IMU samples it.
#[derive(Clone, Copy)]
pub(super) enum Sampling {
    /// No rotation; each sample the mean over the interval before it.
    IntervalMean,
    /// Interval means, and the body turns about two axes: without rotation
    /// a world tilted by `R_δ` and the bias `b_a = R_δᵀg − g` fit as well as
    /// the truth, so neither roll, pitch nor gravity's sign is observed.
    Rotating,
}

/// `R_wb(t)` of the rotating walk: `Exp(α e_x) · Exp(0.7 α e_y)`,
/// `α = 0.25 (1 − cos 2t)` rad; the identity otherwise.
pub(super) fn body_rotation(t: f64, sampling: Sampling) -> Mat3F64 {
    match sampling {
        Sampling::Rotating => {
            let a = 0.25 * (1.0 - (2.0 * t).cos());
            SO3F64::exp(Vec3F64::new(a, 0.0, 0.0)).matrix()
                * SO3F64::exp(Vec3F64::new(0.0, 0.7 * a, 0.0)).matrix()
        }
        Sampling::IntervalMean => Mat3F64::IDENTITY,
    }
}

/// The IMU reading stamped `t` (gyro, accel), held over `(t - dt, t]`: the
/// preintegration reproduces the velocity and rotation at every sample end
/// exactly. Its position increment is the trapezoid of those velocities, not
/// the integral of the wobbling one, so the truth keeps a small position
/// residual (the tests' 1e-4 m tolerances cover it).
pub(super) fn exact_reading(
    t: f64,
    dt: f64,
    sampling: Sampling,
    gravity: Vec3F64,
) -> ([f64; 3], [f64; 3]) {
    let dv = Vec3F64::from_array(body_velocity(t)) - Vec3F64::from_array(body_velocity(t - dt));
    match sampling {
        Sampling::Rotating => {
            // Turned by the rotation at the interval's start, as the
            // integrator applies it.
            let (r_wb0, r_wb1) = (body_rotation(t - dt, sampling), body_rotation(t, sampling));
            (
                (SO3F64::from_matrix(&(r_wb0.transpose() * r_wb1)).log() * (1.0 / dt)).to_array(),
                ((r_wb0.transpose() * (dv - gravity * dt)) * (1.0 / dt)).to_array(),
            )
        }
        Sampling::IntervalMean if t <= 0.0 => (
            [0.0; 3],
            (Vec3F64::from_array(ACCELERATION) - gravity).to_array(),
        ),
        Sampling::IntervalMean => ([0.0; 3], (dv * (1.0 / dt) - gravity).to_array()),
    }
}
