use kornia_3d::pose::Pose3d;
use kornia_algebra::{SE3F64, SMatF64, SO3F64, Vec3F64};

use super::Range3dError;
use crate::config_check::is_positive;
use crate::graph::is_rigid;

/// How far the floor may be from the plane `z = 0` of the body: metres at the
/// body, and slope around it. The floor is searched in the band between, which is
/// halved at every fit but the last ones.
const MAX_LIFT: f64 = 0.06;
const MAX_SLOPE: f64 = 0.1;
const FITS: usize = 6;
const LAST_FITS: usize = 3;
/// Fewest points of the floor, and their least spread in any direction, metres.
const MIN_POINTS: usize = 500;
const MIN_SPREAD: f64 = 0.05;
/// Points under the floor, as a share of those on it, that noise explains.
const MAX_BELOW: f64 = 0.05;

/// Corrects the roll, the pitch and the height of a sensor on a ground robot,
/// from a cloud that sees the floor: the floor becomes the plane `z = 0` of the
/// body. The yaw and the horizontal position stay as given. Points further than
/// `max_range` metres from the sensor are not used.
///
/// `None` if there is no floor within 6 cm and a slope of 0.1 of where `mount`
/// puts it, or none that is sure: a small part of it, or points below it, as
/// with a robot in front of a wall.
///
/// The edge of a carpet, clutter or the foot of a wall can still tilt the result
/// by about 3 degrees, and by the same amount while the robot stands. Take the
/// median over clouds from different places.
///
/// # Errors
///
/// [`Range3dError::InvalidPose`] if `mount` is not a finite rigid transform,
/// [`Range3dError::NonFiniteCloud`] if a point is not finite, and
/// [`Range3dError::InvalidConfig`] if `max_range` is not a positive number.
pub fn level_mount(
    mount: &Pose3d,
    points: &[[f64; 3]],
    max_range: f64,
) -> Result<Option<Pose3d>, Range3dError> {
    if !is_positive(max_range) {
        return Err(Range3dError::InvalidConfig("max_range"));
    }
    if !is_rigid(mount) {
        return Err(Range3dError::InvalidPose);
    }
    let start = mount.to_se3().ok_or(Range3dError::InvalidPose)?;
    if !points.iter().flatten().all(|v| v.is_finite()) {
        return Err(Range3dError::NonFiniteCloud);
    }
    let r = start.r.matrix();
    let body: Vec<Vec3F64> = points
        .iter()
        .map(|p| Vec3F64::from_array(*p))
        .filter(|p| p.length() <= max_range)
        .map(|p| r * p + start.t)
        .collect();
    let Some([a, b, c]) = floor_of(&body) else {
        return Ok(None);
    };
    let normal = Vec3F64::new(-a, -b, 1.0);
    let normal = normal / normal.length();
    let axis = normal.cross(Vec3F64::new(0.0, 0.0, 1.0));
    let turn = if axis.length() > 0.0 {
        SO3F64::exp(axis * (axis.length().atan2(normal.z) / axis.length()))
    } else {
        SO3F64::IDENTITY
    };
    // About the sensor, so that only its height changes.
    let height = normal.dot(start.t - Vec3F64::new(0.0, 0.0, c));
    let leveled = SE3F64::new(turn * start.r, Vec3F64::new(start.t.x, start.t.y, height));
    Ok(Some(leveled.into()))
}

/// The floor `z = a x + b y + c` under `points` on the body's axes.
fn floor_of(points: &[Vec3F64]) -> Option<[f64; 3]> {
    let mut floor = [0.0; 3];
    for i in 0..FITS {
        let band = 0.5f64.powi(i.min(FITS - LAST_FITS) as i32);
        let mut h = SMatF64::<3, 3>::zeros();
        let mut g = SMatF64::<3, 1>::zeros();
        let (mut on, mut below) = (0, 0);
        for p in points {
            let off = p.z - (floor[0] * p.x + floor[1] * p.y + floor[2]);
            let squared = p.x * p.x + p.y * p.y;
            if off.abs() > band * (MAX_LIFT + MAX_SLOPE * squared.sqrt()) {
                below += usize::from(off < 0.0);
                continue;
            }
            let j = SMatF64::<3, 1>::new(p.x, p.y, 1.0);
            // The noise grows with the square of the range.
            let w = 1.0 / (0.1 + squared).powi(2);
            h += j * j.transpose() * w;
            g += j * (w * p.z);
            on += 1;
        }
        // The fits before the last may still cut through the floor.
        let is_under = i + 1 == FITS && below as f64 > MAX_BELOW * on as f64;
        if on < MIN_POINTS || spread(&h) < MIN_SPREAD || is_under {
            return None;
        }
        let fit = h.cholesky()?.solve(&g);
        floor = [fit[0], fit[1], fit[2]];
    }
    // Every fit moves the band. On a wall it climbs out of the reach.
    let [a, b, c] = floor;
    (a.hypot(b) <= MAX_SLOPE && c.abs() <= MAX_LIFT).then_some(floor)
}

/// Standard deviation of the points of a fit along the direction in which they
/// spread least, from the sums `h` of `[x, y, 1]`; low by a factor of √2 at most.
fn spread(h: &SMatF64<3, 3>) -> f64 {
    let m = h / h[(2, 2)];
    let xx = m[(0, 0)] - m[(0, 2)].powi(2);
    let yy = m[(1, 1)] - m[(1, 2)].powi(2);
    let xy = m[(0, 1)] - m[(0, 2)] * m[(1, 2)];
    ((xx * yy - xy * xy) / (xx + yy)).max(0.0).sqrt()
}
