use kornia_3d::pose::Pose3d;
use kornia_algebra::{SE3F64, SMatF64, SO3F64, Vec3F64};

use super::Range3dError;
use crate::graph::is_rigid;

/// Half thickness of the band the floor is searched in, metres at the body and
/// radians of tilt around it, then halved at every fit down to the last.
const FIRST_BAND: f64 = 0.06;
const FIRST_TILT: f64 = 0.1;
const FITS: usize = 6;
/// Fewest points of the floor.
const MIN_POINTS: usize = 500;

/// Corrects the roll, the pitch and the height of a sensor on a ground robot,
/// from a cloud that sees the floor: the floor becomes the plane `z = 0` of the
/// body. The yaw and the horizontal position stay as given.
///
/// `None` if no floor is found within about 5 degrees and 6 cm of where `mount`
/// puts it. One cloud with clutter on the floor can be off by degrees: take the
/// median over many.
///
/// # Errors
///
/// [`Range3dError::InvalidPose`] if `mount` is not a finite rigid transform,
/// [`Range3dError::NonFiniteCloud`] if a point is not finite.
pub fn level_mount(
    mount: &Pose3d,
    points: &[[f64; 3]],
    max_range: f64,
) -> Result<Option<Pose3d>, Range3dError> {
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
    // Floor: z = a x + b y + c.
    let mut floor = [0.0; 3];
    for i in 0..FITS {
        let shrink = 0.5f64.powi(i.min(FITS - 3) as i32);
        let mut h = SMatF64::<3, 3>::zeros();
        let mut g = SMatF64::<3, 1>::zeros();
        let mut count = 0;
        for p in &body {
            let e = p.z - (floor[0] * p.x + floor[1] * p.y + floor[2]);
            if e.abs() > shrink * (FIRST_BAND + FIRST_TILT * p.x.hypot(p.y)) {
                continue;
            }
            let j = SMatF64::<3, 1>::new(p.x, p.y, 1.0);
            // The noise grows with the square of the range.
            let w = 1.0 / (0.1 + p.x * p.x + p.y * p.y).powi(2);
            h += j * j.transpose() * w;
            g += j * (w * p.z);
            count += 1;
        }
        let solved = h.cholesky().map(|c| c.solve(&g));
        let Some(fit) = solved.filter(|_| count >= MIN_POINTS) else {
            return Ok(None);
        };
        floor = [fit[0], fit[1], fit[2]];
    }
    let normal = Vec3F64::new(-floor[0], -floor[1], 1.0);
    let normal = normal / normal.length();
    let axis = normal.cross(Vec3F64::new(0.0, 0.0, 1.0));
    let angle = axis.length().atan2(normal.z);
    let turn = if axis.length() > 0.0 {
        SO3F64::exp(axis * (angle / axis.length()))
    } else {
        SO3F64::IDENTITY
    };
    // About the sensor, so that only its height changes.
    let height = normal.dot(start.t - Vec3F64::new(0.0, 0.0, floor[2]));
    let leveled = SE3F64::new(turn * start.r, Vec3F64::new(start.t.x, start.t.y, height));
    Ok(Some(leveled.into()))
}
