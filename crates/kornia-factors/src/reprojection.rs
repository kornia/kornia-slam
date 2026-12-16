//! Reprojection into a camera pose `T_cw` perturbed on the right,
//! `T_cw ← T_cw · Exp([ρ; ω])`: of a fixed world point into a pinhole, or of
//! a landmark anchored in a host camera by bearing and inverse distance into
//! any lens model.

use kornia_3d::camera::{Camera, CameraModel, PinholeCamera};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{SMatF64, SO3F64, SVecF64, Vec3F64};

/// The pixel residual `π(T_cw · p_w) − u` and its Jacobian with respect to the
/// pose, or `None` when the point is not more than `min_depth` in front of the
/// camera. `pixel` is undistorted.
pub fn residual_and_pose_jacobian(
    pose_cw: &Pose3d,
    point_w: &Vec3F64,
    pixel: [f64; 2],
    camera: &PinholeCamera,
    min_depth: f64,
) -> Option<(SVecF64<2>, SMatF64<2, 6>)> {
    let p_c = pose_cw.transform_point(point_w);
    if p_c.z <= min_depth {
        return None;
    }
    let (residual, d_pixel_d_cam) =
        UndistortedPinhole::from_pinhole(camera).residual_and_jacobian(&p_c, pixel)?;
    // Exp([ρ; ω])·p ≈ p + ρ + ω×p, so ∂p_c/∂ρ = R and ∂p_c/∂ω = −R·[p_w]×.
    let rotation: SMatF64<3, 3> = pose_cw.rotation.into();
    let rotation_hat: SMatF64<3, 3> = (pose_cw.rotation * SO3F64::hat(*point_w) * -1.0).into();
    let mut jacobian = SMatF64::<2, 6>::zeros();
    jacobian
        .fixed_view_mut::<2, 3>(0, 0)
        .copy_from(&(d_pixel_d_cam * rotation));
    jacobian
        .fixed_view_mut::<2, 3>(0, 3)
        .copy_from(&(d_pixel_d_cam * rotation_hat));
    Some((residual, jacobian))
}

/// A landmark anchored in its host camera: the stereographic coordinates of
/// its unit bearing and its inverse distance (1/m) along it, as Basalt's
/// keypoint landmarks (`landmark_database.h:55-66`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchoredLandmark {
    pub bearing: [f64; 2],
    pub inverse_distance: f64,
}

impl AnchoredLandmark {
    /// The landmark at `point_h`, a point in the host camera frame; `None`
    /// at the camera centre or straight behind it, where the stereographic
    /// chart is singular.
    pub fn from_host_point(point_h: &Vec3F64) -> Option<Self> {
        let distance = point_h.length();
        if !distance.is_finite() || distance <= 0.0 {
            return None;
        }
        let d = *point_h * (1.0 / distance);
        let denominator = 1.0 + d.z;
        (denominator > 1e-9).then(|| Self {
            bearing: [d.x / denominator, d.y / denominator],
            inverse_distance: 1.0 / distance,
        })
    }

    /// The unit bearing `[2u, 2v, 1 − u² − v²] / (1 + u² + v²)`.
    #[inline]
    pub fn bearing_vector(&self) -> Vec3F64 {
        stereographic(self.bearing).0
    }
}

/// The stereographic bearing of `[u, v]` and its 3×2 Jacobian.
#[inline]
fn stereographic(uv: [f64; 2]) -> (Vec3F64, SMatF64<3, 2>) {
    let [u, v] = uv;
    let n = 1.0 + u * u + v * v;
    let inv_n = 1.0 / n;
    let inv_n2 = inv_n * inv_n;
    let bearing = Vec3F64::new(
        2.0 * u * inv_n,
        2.0 * v * inv_n,
        (1.0 - u * u - v * v) * inv_n,
    );
    let jacobian = SMatF64::<3, 2>::new(
        2.0 * (n - 2.0 * u * u) * inv_n2,
        -4.0 * u * v * inv_n2,
        -4.0 * u * v * inv_n2,
        2.0 * (n - 2.0 * v * v) * inv_n2,
        -4.0 * u * inv_n2,
        -4.0 * v * inv_n2,
    );
    (bearing, jacobian)
}

/// One anchored observation: the pixel residual and its Jacobians with
/// respect to the target pose (right perturbation) and the landmark
/// `[u, v, ρ]`. The host pose's Jacobian is `−d_target`.
#[derive(Debug, Clone, Copy)]
pub struct AnchoredRow {
    pub residual: SVecF64<2>,
    pub d_target: SMatF64<2, 6>,
    pub d_landmark: SMatF64<2, 3>,
}

/// `q_w = R_wh · bearing + ρ · t_wh`: the landmark's world point times its
/// inverse distance, finite at `ρ = 0`.
#[inline]
fn scaled_world_point(host_cw: &Pose3d, lm: &AnchoredLandmark) -> Vec3F64 {
    let host_wc = host_cw.inverse();
    host_wc.rotation * lm.bearing_vector() + host_wc.translation * lm.inverse_distance
}

/// The scaled camera point `s = R_cw q_w + ρ t_cw` in the target camera,
/// `None` for a negative or non-finite inverse distance or when `s` is not
/// more than `min_depth · ρ` in front of the camera.
#[inline]
fn scaled_camera_point(
    host_cw: &Pose3d,
    target_cw: &Pose3d,
    lm: &AnchoredLandmark,
    min_depth: f64,
) -> Option<Vec3F64> {
    let rho = lm.inverse_distance;
    if !rho.is_finite() || rho < 0.0 {
        return None;
    }
    let s = target_cw.rotation * scaled_world_point(host_cw, lm) + target_cw.translation * rho;
    (s.z > min_depth * rho).then_some(s)
}

/// `camera` when it is a pinhole without distortion, the camera of
/// rectified images, which takes the closed-form projection.
pub fn undistorted_pinhole(camera: &Camera) -> Option<&PinholeCamera> {
    match camera {
        Camera::Pinhole(c) if [c.k1, c.k2, c.p1, c.p2] == [0.0; 4] => Some(c),
        _ => None,
    }
}

/// Intrinsics of an undistorted pinhole (`k1 = k2 = p1 = p2 = 0`), for
/// closed-form projection without lens-enum dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UndistortedPinhole {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl UndistortedPinhole {
    /// Returns the pinhole parameters when `camera` is a pinhole without
    /// distortion.
    pub fn from_camera(camera: &Camera) -> Option<Self> {
        undistorted_pinhole(camera).map(Self::from_pinhole)
    }

    fn from_pinhole(camera: &PinholeCamera) -> Self {
        Self {
            fx: camera.fx,
            fy: camera.fy,
            cx: camera.cx,
            cy: camera.cy,
        }
    }
}

/// Camera projection for anchored reprojection residuals and Jacobians.
pub trait AnchoredProjection {
    /// `π(s) − pixel`; `None` where the lens cannot image `s`.
    fn residual(&self, s: &Vec3F64, pixel: [f64; 2]) -> Option<SVecF64<2>>;

    /// `π(s) − pixel` and `∂π/∂s`; `None` where the lens cannot image `s`.
    fn residual_and_jacobian(
        &self,
        s: &Vec3F64,
        pixel: [f64; 2],
    ) -> Option<(SVecF64<2>, SMatF64<2, 3>)>;
}

impl AnchoredProjection for UndistortedPinhole {
    #[inline]
    fn residual(&self, s: &Vec3F64, pixel: [f64; 2]) -> Option<SVecF64<2>> {
        let inv_z = 1.0 / s.z;
        Some(SVecF64::<2>::new(
            self.fx * s.x * inv_z + self.cx - pixel[0],
            self.fy * s.y * inv_z + self.cy - pixel[1],
        ))
    }

    #[inline]
    fn residual_and_jacobian(
        &self,
        s: &Vec3F64,
        pixel: [f64; 2],
    ) -> Option<(SVecF64<2>, SMatF64<2, 3>)> {
        let inv_z = 1.0 / s.z;
        let residual = SVecF64::<2>::new(
            self.fx * s.x * inv_z + self.cx - pixel[0],
            self.fy * s.y * inv_z + self.cy - pixel[1],
        );
        let jacobian = SMatF64::<2, 3>::new(
            self.fx * inv_z,
            0.0,
            -self.fx * s.x * inv_z * inv_z,
            0.0,
            self.fy * inv_z,
            -self.fy * s.y * inv_z * inv_z,
        );
        Some((residual, jacobian))
    }
}

impl AnchoredProjection for Camera {
    #[inline]
    fn residual(&self, s: &Vec3F64, pixel: [f64; 2]) -> Option<SVecF64<2>> {
        if let Some(pinhole) = UndistortedPinhole::from_camera(self) {
            return pinhole.residual(s, pixel);
        }
        let uv = self.project(s)?;
        Some(SVecF64::<2>::new(uv.x - pixel[0], uv.y - pixel[1]))
    }

    #[inline]
    fn residual_and_jacobian(
        &self,
        s: &Vec3F64,
        pixel: [f64; 2],
    ) -> Option<(SVecF64<2>, SMatF64<2, 3>)> {
        if let Some(pinhole) = UndistortedPinhole::from_camera(self) {
            return pinhole.residual_and_jacobian(s, pixel);
        }
        let (uv, [du, dv]) = self.project_with_jacobian(s)?;
        Some((
            SVecF64::<2>::new(uv.x - pixel[0], uv.y - pixel[1]),
            SMatF64::<2, 3>::new(du.x, du.y, du.z, dv.x, dv.y, dv.z),
        ))
    }
}

/// The residual `π(T_cw(target) · p_w) − pixel` of a landmark anchored in
/// `host_cw` (the host camera's world-to-camera pose); `target_cw` is the
/// observing camera's and `pixel` is in its raw image. `None` for a negative
/// inverse distance, a point not more than `min_depth` in front of the
/// target camera or one its lens cannot image.
pub fn anchored_residual<C: AnchoredProjection>(
    host_cw: &Pose3d,
    target_cw: &Pose3d,
    lm: &AnchoredLandmark,
    pixel: [f64; 2],
    camera: &C,
    min_depth: f64,
) -> Option<SVecF64<2>> {
    let s = scaled_camera_point(host_cw, target_cw, lm, min_depth)?;
    camera.residual(&s, pixel)
}

/// [`anchored_residual`] and its Jacobians, all at one pair of poses.
pub fn anchored_residual_and_jacobians<C: AnchoredProjection>(
    host_cw: &Pose3d,
    target_cw: &Pose3d,
    lm: &AnchoredLandmark,
    pixel: [f64; 2],
    camera: &C,
    min_depth: f64,
) -> Option<AnchoredRow> {
    anchored_residual_and_jacobians_split(
        (host_cw, target_cw),
        (host_cw, target_cw),
        lm,
        pixel,
        camera,
        min_depth,
    )
}

/// [`anchored_residual_and_jacobians`] with the projection and the chain
/// evaluated at different poses, each a `(host_cw, target_cw)` pair. The
/// residual and `∂π/∂s` are taken at `projection_at`; `∂s/∂ξ_target` and
/// `∂s/∂landmark` at `chain_at`. Basalt linearizes this way: the projection
/// at the current state, the absolute-pose chain at the first estimate.
///
/// With `s = R_cw q_w + ρ t_cw`: `∂s/∂ρ_target = ρ R_cw`,
/// `∂s/∂ω_target = −R_cw [q_w]×`, `∂s/∂(u, v) = R_cw R_wh ∂bearing` and
/// `∂s/∂ρ = t_ch`.
pub fn anchored_residual_and_jacobians_split<C: AnchoredProjection>(
    projection_at: (&Pose3d, &Pose3d),
    chain_at: (&Pose3d, &Pose3d),
    lm: &AnchoredLandmark,
    pixel: [f64; 2],
    camera: &C,
    min_depth: f64,
) -> Option<AnchoredRow> {
    let s = scaled_camera_point(projection_at.0, projection_at.1, lm, min_depth)?;
    let (residual, d_pi) = camera.residual_and_jacobian(&s, pixel)?;

    let (host_cw, target_cw) = chain_at;
    let rho = lm.inverse_distance;
    let q_w = scaled_world_point(host_cw, lm);
    let rotation: SMatF64<3, 3> = target_cw.rotation.into();
    let rotation_hat: SMatF64<3, 3> = (target_cw.rotation * SO3F64::hat(q_w) * -1.0).into();
    let mut d_target = SMatF64::<2, 6>::zeros();
    d_target
        .fixed_view_mut::<2, 3>(0, 0)
        .copy_from(&(d_pi * rotation * rho));
    d_target
        .fixed_view_mut::<2, 3>(0, 3)
        .copy_from(&(d_pi * rotation_hat));

    let host_wc = host_cw.inverse();
    let (_, d_bearing) = stereographic(lm.bearing);
    let r_ch: SMatF64<3, 3> = (target_cw.rotation * host_wc.rotation).into();
    let t_ch: SVecF64<3> =
        (target_cw.rotation * host_wc.translation + target_cw.translation).into();
    let mut d_landmark = SMatF64::<2, 3>::zeros();
    d_landmark
        .fixed_view_mut::<2, 2>(0, 0)
        .copy_from(&(d_pi * r_ch * d_bearing));
    d_landmark
        .fixed_view_mut::<2, 1>(0, 2)
        .copy_from(&(d_pi * t_ch));
    Some(AnchoredRow {
        residual,
        d_target,
        d_landmark,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Lcg, perturbed};
    use kornia_3d::camera::Fisheye624Camera;

    fn camera() -> PinholeCamera {
        PinholeCamera {
            fx: 450.0,
            fy: 455.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    /// A fisheye of the same image, with every distortion term set.
    fn fisheye() -> Camera {
        Fisheye624Camera {
            f: 300.0,
            cx: 320.0,
            cy: 240.0,
            k: [0.03, -0.01, 2e-3, -3e-4, 1e-5, -1e-6],
            p: [1e-4, -2e-4],
            s: [1e-4, -1e-4, 2e-4, -2e-4],
        }
        .into()
    }

    #[test]
    fn jacobian_matches_finite_differences() {
        let mut rng = Lcg(7);
        let camera = camera();
        let pose = rng.pose(0.3, 0.2);
        let point = pose
            .inverse()
            .transform_point(&Vec3F64::new(0.4, -0.2, 3.0));
        let pixel = [300.0, 250.0];

        let (r0, jacobian) =
            residual_and_pose_jacobian(&pose, &point, pixel, &camera, 1e-3).unwrap();
        let eps = 1e-6;
        for k in 0..6 {
            let (r1, _) =
                residual_and_pose_jacobian(&perturbed(&pose, k, eps), &point, pixel, &camera, 1e-3)
                    .unwrap();
            let numeric = (r1 - r0) / eps;
            for row in 0..2 {
                assert!(
                    (numeric[row] - jacobian[(row, k)]).abs() < 1e-3,
                    "column {k} row {row}: {} vs {}",
                    numeric[row],
                    jacobian[(row, k)]
                );
            }
        }
    }

    /// A host at `host`, a target 0.4 m to its right and turned, and a
    /// landmark 3-6 m ahead of the host, seen by the target.
    fn anchored_case(rng: &mut Lcg) -> (Pose3d, Pose3d, AnchoredLandmark, [f64; 2]) {
        let host = rng.pose(1.0, 0.3);
        let target = host.compose(&rng.pose(0.4, 0.1).inverse());
        let point_h = Vec3F64::new(0.3 + 0.2 * rng.next(), -0.2 + 0.1 * rng.next(), 4.5)
            * (1.0 + 0.3 * rng.next());
        let lm = AnchoredLandmark::from_host_point(&point_h).unwrap();
        (host, target, lm, [310.0, 245.0])
    }

    /// Largest entry of `numeric − analytic` over the largest of `analytic`.
    fn relative_error<const C: usize>(numeric: &SMatF64<2, C>, analytic: &SMatF64<2, C>) -> f64 {
        (numeric - analytic).abs().max() / analytic.abs().max()
    }

    /// Every anchored Jacobian against central differences, on several
    /// random geometries, through the pinhole and the fisheye.
    #[test]
    fn anchored_jacobians_match_central_differences() {
        let mut rng = Lcg(11);
        let eps = 1e-6;
        for lens in [Camera::from(camera()), fisheye()].iter().cycle().take(16) {
            let (host, target, lm, pixel) = anchored_case(&mut rng);
            let row =
                anchored_residual_and_jacobians(&host, &target, &lm, pixel, lens, 1e-3).unwrap();
            let at = |h: &Pose3d, t: &Pose3d, l: &AnchoredLandmark| {
                anchored_residual(h, t, l, pixel, lens, 1e-3).unwrap()
            };
            let mut d_target = SMatF64::<2, 6>::zeros();
            let mut d_host = SMatF64::<2, 6>::zeros();
            for k in 0..6 {
                let central = |f: &dyn Fn(f64) -> SVecF64<2>| (f(eps) - f(-eps)) / (2.0 * eps);
                d_target.set_column(k, &central(&|e| at(&host, &perturbed(&target, k, e), &lm)));
                d_host.set_column(k, &central(&|e| at(&perturbed(&host, k, e), &target, &lm)));
            }
            let mut d_landmark = SMatF64::<2, 3>::zeros();
            for k in 0..3 {
                let shifted = |e: f64| {
                    let mut l = lm;
                    match k {
                        0 | 1 => l.bearing[k] += e,
                        _ => l.inverse_distance += e,
                    }
                    at(&host, &target, &l)
                };
                d_landmark.set_column(k, &((shifted(eps) - shifted(-eps)) / (2.0 * eps)));
            }
            assert!(relative_error(&d_target, &row.d_target) < 1e-6, "target");
            assert!(relative_error(&d_host, &(-row.d_target)) < 1e-6, "host");
            assert!(
                relative_error(&d_landmark, &row.d_landmark) < 1e-6,
                "landmark"
            );
        }
    }

    /// The host's own camera sees the landmark at its bearing whatever the
    /// host pose and the inverse distance: the pose columns cancel exactly.
    #[test]
    fn the_host_row_is_pose_free() {
        let mut rng = Lcg(5);
        let camera = camera();
        let lens = Camera::from(camera.clone());
        let (host, _, lm, _) = anchored_case(&mut rng);
        let b = lm.bearing_vector();
        let pixel = [
            camera.fx * b.x / b.z + camera.cx,
            camera.fy * b.y / b.z + camera.cy,
        ];
        for rho in [0.0, 0.2, 2.0] {
            let lm = AnchoredLandmark {
                inverse_distance: rho,
                ..lm
            };
            let r = anchored_residual(&host, &host, &lm, pixel, &lens, 1e-3).unwrap();
            assert!(r.abs().max() < 1e-9, "rho {rho}: {r:?}");
        }
    }

    /// A landmark at infinity (`ρ = 0`) still projects, along its
    /// bearing rotated into the target; a negative one does not.
    #[test]
    fn a_landmark_at_infinity_projects() {
        let mut rng = Lcg(9);
        let camera = camera();
        let lens = Camera::from(camera.clone());
        let (host, target, lm, pixel) = anchored_case(&mut rng);
        let lm = AnchoredLandmark {
            inverse_distance: 0.0,
            ..lm
        };
        let row = anchored_residual_and_jacobians(&host, &target, &lm, pixel, &lens, 1e-3).unwrap();
        let ray = target.rotation * (host.inverse().rotation * lm.bearing_vector());
        let want = [
            camera.fx * ray.x / ray.z + camera.cx - pixel[0],
            camera.fy * ray.y / ray.z + camera.cy - pixel[1],
        ];
        assert!((row.residual[0] - want[0]).abs() < 1e-9);
        assert!((row.residual[1] - want[1]).abs() < 1e-9);
        assert!(row.d_target.fixed_view::<2, 3>(0, 0).abs().max() == 0.0);
        let negative = AnchoredLandmark {
            inverse_distance: -0.1,
            ..lm
        };
        assert!(anchored_residual(&host, &target, &negative, pixel, &lens, 1e-3).is_none());
    }

    /// The stereographic chart and its inverse round trip, and the
    /// bearing is a unit vector.
    #[test]
    fn the_stereographic_bearing_round_trips() {
        let mut rng = Lcg(3);
        for _ in 0..50 {
            let point = Vec3F64::new(
                rng.next() * 3.0,
                rng.next() * 3.0,
                0.5 + rng.next().abs() * 5.0,
            );
            let lm = AnchoredLandmark::from_host_point(&point).unwrap();
            let back = lm.bearing_vector() * (1.0 / lm.inverse_distance);
            assert!((back - point).length() < 1e-12 * point.length().max(1.0));
            assert!((lm.bearing_vector().length() - 1.0).abs() < 1e-15);
        }
        assert!(AnchoredLandmark::from_host_point(&Vec3F64::new(0.0, 0.0, -1.0)).is_none());
        assert!(AnchoredLandmark::from_host_point(&Vec3F64::ZERO).is_none());
    }

    /// The split form at one pose pair is the joint form, bit for bit.
    #[test]
    fn the_split_jacobians_at_one_pair_are_the_joint_ones() {
        let mut rng = Lcg(13);
        let camera = camera();
        let lens = Camera::from(camera.clone());
        for _ in 0..8 {
            let (host, target, lm, pixel) = anchored_case(&mut rng);
            let joint =
                anchored_residual_and_jacobians(&host, &target, &lm, pixel, &lens, 1e-3).unwrap();
            let split = anchored_residual_and_jacobians_split(
                (&host, &target),
                (&host, &target),
                &lm,
                pixel,
                &lens,
                1e-3,
            )
            .unwrap();
            assert_eq!(joint.residual, split.residual);
            assert_eq!(joint.d_target, split.d_target);
            assert_eq!(joint.d_landmark, split.d_landmark);
            let residual = anchored_residual(&host, &target, &lm, pixel, &lens, 1e-3).unwrap();
            assert_eq!(residual, joint.residual);
        }
    }

    /// With the chain at other poses, `∂π/∂s` still comes from the
    /// projection poses: the split Jacobian equals the central difference
    /// of `π(s)` at the projection poses times the chain `∂s/∂x` at the
    /// chain poses.
    #[test]
    fn the_split_jacobians_match_central_differences() {
        let mut rng = Lcg(17);
        let camera = camera();
        let lens = Camera::from(camera.clone());
        let eps = 1e-6;
        for _ in 0..8 {
            let (host, target, lm, pixel) = anchored_case(&mut rng);
            let host_fe = host.compose(&rng.pose(0.05, 0.03));
            let target_fe = target.compose(&rng.pose(0.05, 0.03));
            let row = anchored_residual_and_jacobians_split(
                (&host, &target),
                (&host_fe, &target_fe),
                &lm,
                pixel,
                &lens,
                1e-3,
            )
            .unwrap();
            let s_at = |h: &Pose3d, t: &Pose3d, l: &AnchoredLandmark| {
                scaled_camera_point(h, t, l, 1e-3).unwrap()
            };
            let s0 = s_at(&host, &target, &lm);
            let mut d_pi = SMatF64::<2, 3>::zeros();
            for k in 0..3 {
                let mut unit = [0.0; 3];
                unit[k] = eps;
                let step = Vec3F64::new(unit[0], unit[1], unit[2]);
                let r = |sign: f64| {
                    UndistortedPinhole::from_pinhole(&camera)
                        .residual(&(s0 + step * sign), pixel)
                        .unwrap()
                };
                d_pi.set_column(k, &((r(1.0) - r(-1.0)) / (2.0 * eps)));
            }
            let mut ds_target = SMatF64::<3, 6>::zeros();
            for k in 0..6 {
                let s = |e: f64| -> SVecF64<3> {
                    s_at(&host_fe, &perturbed(&target_fe, k, e), &lm).into()
                };
                ds_target.set_column(k, &((s(eps) - s(-eps)) / (2.0 * eps)));
            }
            let mut ds_landmark = SMatF64::<3, 3>::zeros();
            for k in 0..3 {
                let s = |e: f64| -> SVecF64<3> {
                    let mut l = lm;
                    match k {
                        0 | 1 => l.bearing[k] += e,
                        _ => l.inverse_distance += e,
                    }
                    s_at(&host_fe, &target_fe, &l).into()
                };
                ds_landmark.set_column(k, &((s(eps) - s(-eps)) / (2.0 * eps)));
            }
            assert!(
                relative_error(&(d_pi * ds_target), &row.d_target) < 1e-6,
                "target"
            );
            assert!(
                relative_error(&(d_pi * ds_landmark), &row.d_landmark) < 1e-6,
                "landmark"
            );
            let joint =
                anchored_residual_and_jacobians(&host, &target, &lm, pixel, &lens, 1e-3).unwrap();
            assert_eq!(row.residual, joint.residual);
            assert!(row.d_target != joint.d_target);
        }
    }

    #[test]
    fn undistorted_pinhole_matches_camera_bit_for_bit() {
        let mut rng = Lcg(23);
        let lens = Camera::from(camera());
        let pinhole = UndistortedPinhole::from_camera(&lens).unwrap();
        let (host, target, lm, pixel) = anchored_case(&mut rng);
        let (host_fe, target_fe) = (
            host.compose(&rng.pose(0.05, 0.03)),
            target.compose(&rng.pose(0.05, 0.03)),
        );
        assert_eq!(
            anchored_residual(&host, &target, &lm, pixel, &pinhole, 1e-3),
            anchored_residual(&host, &target, &lm, pixel, &lens, 1e-3)
        );
        let a = anchored_residual_and_jacobians_split(
            (&host, &target),
            (&host_fe, &target_fe),
            &lm,
            pixel,
            &pinhole,
            1e-3,
        )
        .unwrap();
        let b = anchored_residual_and_jacobians_split(
            (&host, &target),
            (&host_fe, &target_fe),
            &lm,
            pixel,
            &lens,
            1e-3,
        )
        .unwrap();
        assert_eq!(
            (a.residual, a.d_target, a.d_landmark),
            (b.residual, b.d_target, b.d_landmark)
        );
        assert!(UndistortedPinhole::from_camera(&fisheye()).is_none());
    }

    #[test]
    fn a_point_behind_the_camera_has_no_residual() {
        let point = Vec3F64::new(0.0, 0.0, -1.0);
        assert!(
            residual_and_pose_jacobian(&Pose3d::IDENTITY, &point, [0.0, 0.0], &camera(), 1e-3)
                .is_none()
        );
    }
}
