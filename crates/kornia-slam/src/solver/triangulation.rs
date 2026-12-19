//! The pinhole projection matrix `K[R|t]` and Basalt's gated two-view
//! triangulation of a host-anchored landmark.

use kornia_3d::camera::{Camera, CameraModel, PinholeCamera};
use kornia_3d::pose::{Pose3d, triangulate_n_view_linear};
use kornia_algebra::Vec2F64;
use kornia_factors::reprojection::{AnchoredLandmark, undistorted_pinhole};

/// `K = I`: the DLT of a lens model's rays, at their normalized image points.
const NORMALIZED: PinholeCamera = PinholeCamera {
    fx: 1.0,
    fy: 1.0,
    cx: 0.0,
    cy: 0.0,
    k1: 0.0,
    k2: 0.0,
    p1: 0.0,
    p2: 0.0,
};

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

/// The `K` and image point the DLT takes for `pixel` of `camera`: an
/// undistorted pinhole's own, else [`NORMALIZED`] and the pixel's ray
/// divided by its depth; `None` for a ray not in front of the camera.
fn dlt_view(camera: &Camera, pixel: [f64; 2]) -> Option<(&PinholeCamera, Vec2F64)> {
    let pixel = Vec2F64::new(pixel[0], pixel[1]);
    if let Some(pinhole) = undistorted_pinhole(camera) {
        return Some((pinhole, pixel));
    }
    let ray = camera.unproject(&pixel)?;
    (ray.z > 0.0).then(|| (&NORMALIZED, Vec2F64::new(ray.x / ray.z, ray.y / ray.z)))
}

/// The landmark seen at `host_pixel` by the host camera `host_cw`, from
/// the first `other` observation whose camera centre is at least
/// `min_baseline_m` from the host's (`sqrt_keypoint_vio.cpp:412-445`):
/// two-view DLT, accepted when finite with `0 < ρ < max_inverse_distance`
/// and in front of both cameras.
/// `other` gives each candidate's world-to-camera pose, pixel and lens, in
/// order.
pub(crate) fn triangulate_from_host<'a>(
    host_cw: &Pose3d,
    host_pixel: [f64; 2],
    host_camera: &Camera,
    other: impl IntoIterator<Item = (Pose3d, [f64; 2], &'a Camera)>,
    min_baseline_m: f64,
    max_inverse_distance: f64,
) -> Option<AnchoredLandmark> {
    let (host_k, host_point) = dlt_view(host_camera, host_pixel)?;
    let host_projection = projection_matrix(host_k, &Pose3d::IDENTITY);
    for (pose_cw, pixel, camera) in other {
        // The other camera in the host camera's frame: X_other = T · X_host.
        let other_from_host = pose_cw.compose(&host_cw.inverse());
        if other_from_host.inverse().translation.length() < min_baseline_m {
            continue;
        }
        let Some((k, point)) = dlt_view(camera, pixel) else {
            continue;
        };
        let pixels = [host_point, point];
        let projections = [host_projection, projection_matrix(k, &other_from_host)];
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
        let lens = Camera::from(cam.clone());
        let lm = triangulate_from_host(
            &Pose3d::IDENTITY,
            project(&Pose3d::IDENTITY),
            &lens,
            [
                (near, project(&near), &lens),
                (right, project(&right), &lens),
            ],
            0.05,
            3.0,
        )
        .unwrap();
        assert!((lm.inverse_distance - 1.0 / point_h.length()).abs() < 1e-9);
        assert!(
            triangulate_from_host(
                &Pose3d::IDENTITY,
                project(&Pose3d::IDENTITY),
                &lens,
                [(near, project(&near), &lens)],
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
        let lens = Camera::from(cam.clone());
        let seed = triangulate_from_host(
            &Pose3d::IDENTITY,
            [cam.cx, cam.cy],
            &lens,
            [(behind, pixel, &lens)],
            0.05,
            3.0,
        );
        assert!(seed.is_none(), "{seed:?}");
    }
}
