//! The pinhole projection matrix `K[R|t]` and Basalt's gated two-view
//! triangulation of a host-anchored landmark, through a pinhole or a lens
//! model.

use kornia_3d::camera::{Camera, CameraModel, PinholeCamera};
use kornia_3d::pose::{Pose3d, triangulate_n_view_linear};
use kornia_algebra::Vec2F64;
use kornia_factors::reprojection::AnchoredLandmark;

/// `K[R|t]` of `camera` at the world-to-camera `pose_cw`, row-major 3×4.
pub(crate) fn projection_matrix(camera: &PinholeCamera, pose_cw: &Pose3d) -> [f64; 12] {
    let k = [
        camera.fx, 0.0, camera.cx, 0.0, camera.fy, camera.cy, 0.0, 0.0, 1.0,
    ];
    let (r, t) = (pose_cw.rotation, pose_cw.translation);
    let rt = |row: usize, col: usize| match col {
        3 => t.to_array()[row],
        _ => r.row(row).to_array()[col],
    };
    std::array::from_fn(|i| {
        let (row, col) = (i / 4, i % 4);
        (0..3).map(|m| k[row * 3 + m] * rt(m, col)).sum()
    })
}

/// `[R|t]` of the world-to-camera `pose_cw`, row-major 3×4.
fn pose_matrix(pose_cw: &Pose3d) -> [f64; 12] {
    let (r, t) = (pose_cw.rotation, pose_cw.translation);
    std::array::from_fn(|i| match (i / 4, i % 4) {
        (row, 3) => t.to_array()[row],
        (row, col) => r.row(row).to_array()[col],
    })
}

/// A camera the linear triangulation runs through.
pub(crate) trait DltCamera {
    /// The 3×4 matrix `P` of the camera at world-to-camera `pose_cw` and the
    /// measurement `m ~ P·X` that `pixel` stands for; `None` when the pixel
    /// has no ray in front of the camera.
    fn dlt_view(&self, pose_cw: &Pose3d, pixel: [f64; 2]) -> Option<([f64; 12], Vec2F64)>;
}

/// Undistorted pixels against `K[R|t]`.
impl DltCamera for PinholeCamera {
    fn dlt_view(&self, pose_cw: &Pose3d, pixel: [f64; 2]) -> Option<([f64; 12], Vec2F64)> {
        Some((
            projection_matrix(self, pose_cw),
            Vec2F64::new(pixel[0], pixel[1]),
        ))
    }
}

/// The pixel's ray in normalized coordinates `x/z, y/z` against `[R|t]`,
/// so a lens model needs no undistorted image.
impl DltCamera for Camera {
    fn dlt_view(&self, pose_cw: &Pose3d, pixel: [f64; 2]) -> Option<([f64; 12], Vec2F64)> {
        let ray = self.unproject(&Vec2F64::new(pixel[0], pixel[1]))?;
        (ray.z > 0.0).then(|| {
            (
                pose_matrix(pose_cw),
                Vec2F64::new(ray.x / ray.z, ray.y / ray.z),
            )
        })
    }
}

/// The landmark seen at `host_pixel` by the host camera `host_cw`, from
/// the first `other` observation whose camera centre is at least
/// `min_baseline_m` from the host's (`sqrt_keypoint_vio.cpp:412-445`):
/// two-view DLT, accepted when finite with `0 < ρ < max_inverse_distance`
/// and in front of both cameras.
/// `host` is the host camera and its pixel; `other` gives each candidate's
/// world-to-camera pose, camera and pixel, in order.
pub(crate) fn triangulate_from_host<'a, C: DltCamera + 'a>(
    host_cw: &Pose3d,
    host: (&C, [f64; 2]),
    other: impl IntoIterator<Item = (Pose3d, &'a C, [f64; 2])>,
    min_baseline_m: f64,
    max_inverse_distance: f64,
) -> Option<AnchoredLandmark> {
    let (host_projection, host_measurement) = host.0.dlt_view(&Pose3d::IDENTITY, host.1)?;
    for (pose_cw, camera, pixel) in other {
        // The other camera in the host camera's frame: X_other = T · X_host.
        let other_from_host = pose_cw.compose(&host_cw.inverse());
        if other_from_host.inverse().translation.length() < min_baseline_m {
            continue;
        }
        let Some((projection, measurement)) = camera.dlt_view(&other_from_host, pixel) else {
            continue;
        };
        let pixels = [host_measurement, measurement];
        let projections = [host_projection, projection];
        let Some(point_h) = triangulate_n_view_linear(&pixels, &projections) else {
            continue;
        };
        if let Some(lm) = AnchoredLandmark::from_host_point(&point_h)
            && lm.inverse_distance.is_finite()
            && lm.inverse_distance > 0.0
            && lm.inverse_distance < max_inverse_distance
            && point_h.z > 0.0
            && other_from_host.transform_point(&point_h).z > 0.0
        {
            return Some(lm);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3F64, Vec3F64};

    fn camera() -> PinholeCamera {
        PinholeCamera {
            fx: 435.0,
            fy: 430.0,
            cx: 376.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    #[test]
    fn the_projection_matrix_projects_a_point() {
        let pose = Pose3d::new(
            kornia_algebra::SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.05)).matrix(),
            Vec3F64::new(0.3, -0.1, 0.5),
        );
        let point = Vec3F64::new(0.4, 0.2, 3.0);
        let p = projection_matrix(&camera(), &pose);
        let x = [point.x, point.y, point.z, 1.0];
        let row = |r: usize| (0..4).map(|c| p[r * 4 + c] * x[c]).sum::<f64>();
        let c = pose.transform_point(&point);
        let cam = camera();
        assert!((row(0) / row(2) - (cam.fx * c.x / c.z + cam.cx)).abs() < 1e-9);
        assert!((row(1) / row(2) - (cam.fy * c.y / c.z + cam.cy)).abs() < 1e-9);
    }

    /// A point 4 m ahead seen from a camera 0.11 m to the right comes back
    /// at its inverse distance; a candidate under the baseline gate is
    /// skipped.
    #[test]
    fn two_views_recover_the_host_point() {
        let cam = camera();
        let point_h = Vec3F64::new(0.3, -0.2, 4.0);
        let project = |pose: &Pose3d| {
            let c = pose.transform_point(&point_h);
            [cam.fx * c.x / c.z + cam.cx, cam.fy * c.y / c.z + cam.cy]
        };
        let right = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-0.11, 0.0, 0.0));
        let near = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-0.01, 0.0, 0.0));
        let lm = triangulate_from_host(
            &Pose3d::IDENTITY,
            (&cam, project(&Pose3d::IDENTITY)),
            [(near, &cam, project(&near)), (right, &cam, project(&right))],
            0.05,
            3.0,
        )
        .unwrap();
        assert!((lm.inverse_distance - 1.0 / point_h.length()).abs() < 1e-9);
        assert!(
            triangulate_from_host(
                &Pose3d::IDENTITY,
                (&cam, project(&Pose3d::IDENTITY)),
                [(near, &cam, project(&near))],
                0.05,
                3.0,
            )
            .is_none()
        );
    }

    /// A candidate the point is behind does not seed the landmark, even
    /// when the host sees it in front: a point 4 m ahead of the host and a
    /// candidate 5 m further along its view.
    #[test]
    fn a_seed_behind_the_candidate_camera_is_refused() {
        let cam = camera();
        let behind = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.1, 0.0, -5.0));
        let pixel = [cam.cx - 0.1 * cam.fx, cam.cy];
        let seed = triangulate_from_host(
            &Pose3d::IDENTITY,
            (&cam, [cam.cx, cam.cy]),
            [(behind, &cam, pixel)],
            0.05,
            3.0,
        );
        assert!(seed.is_none(), "{seed:?}");
    }

    /// Through a Fisheye624 lens the same two views recover the point from
    /// raw pixels: a point 4 m out at about 50° incidence, the other camera
    /// 0.11 m to the side and turned 30° towards it.
    #[test]
    fn two_fisheye_views_recover_the_host_point() {
        let lens = Camera::from(crate::rig::tests::aria_lens());
        let point_h = Vec3F64::new(2.9, -0.8, 2.6);
        let other = Pose3d::new(
            kornia_algebra::SO3F64::exp(Vec3F64::new(0.0, -30f64.to_radians(), 0.0)).matrix(),
            Vec3F64::new(-0.11, 0.0, 0.0),
        );
        let raw = |pose: &Pose3d| {
            let p = lens.project(&pose.transform_point(&point_h)).unwrap();
            [p.x, p.y]
        };
        let lm = triangulate_from_host(
            &Pose3d::IDENTITY,
            (&lens, raw(&Pose3d::IDENTITY)),
            [(other, &lens, raw(&other))],
            0.05,
            3.0,
        )
        .unwrap();
        let back = lm.bearing_vector() * (1.0 / lm.inverse_distance);
        assert!((back - point_h).length() < 1e-6, "{back:?}");
    }
}
