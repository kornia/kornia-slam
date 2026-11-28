use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3AF32, Mat3F64, SE3F32, SO3F32, Vec3AF32, Vec3F64};

pub(crate) fn pose_to_se3(pose: &Pose3d) -> SE3F32 {
    SE3F32::new(
        SO3F32::from_matrix(&mat3_to_f32(pose.rotation)),
        vec3_to_f32(pose.translation),
    )
}

pub(crate) fn se3_to_pose(se3: &SE3F32) -> Pose3d {
    Pose3d::new(mat3_to_f64(se3.r.matrix()), vec3_to_f64(se3.t))
}

pub(crate) fn mat3_to_f32(m: Mat3F64) -> Mat3AF32 {
    Mat3AF32::from_cols(
        m.x_axis.as_vec3a().into(),
        m.y_axis.as_vec3a().into(),
        m.z_axis.as_vec3a().into(),
    )
}

pub(crate) fn mat3_to_f64(m: Mat3AF32) -> Mat3F64 {
    m.as_dmat3().into()
}

pub(crate) fn vec3_to_f32(v: Vec3F64) -> Vec3AF32 {
    Vec3AF32::new(v.x as f32, v.y as f32, v.z as f32)
}

pub(crate) fn vec3_to_f64(v: Vec3AF32) -> Vec3F64 {
    Vec3F64::new(v.x as f64, v.y as f64, v.z as f64)
}

/// Largest [`Pose3d::rotation_defect`] a stored rotation may carry before it is
/// projected back onto SO(3). One f32 round trip leaves about 1e-7 and repeated
/// trips do not compound it, so only a genuinely scaled rotation is projected.
pub(crate) const RIGID_TOLERANCE: f64 = 1e-6;

/// `pose` itself when its rotation is rigid within [`RIGID_TOLERANCE`], else
/// with the rotation projected onto SO(3): `inverse` is a transpose, so a
/// scaled rotation fed back compounds its scale.
pub(crate) fn rigid(pose: Pose3d) -> Pose3d {
    if pose.rotation_defect() <= RIGID_TOLERANCE {
        pose
    } else {
        pose.orthonormalized()
    }
}

/// Carries a reference-keyframe correction into the current tracking pose while
/// preserving the current camera's pose relative to that reference. Used for
/// both bundle-adjustment and pose-graph corrections.
pub(crate) fn apply_reference_pose_correction(
    current_pose: Pose3d,
    reference_before: Pose3d,
    reference_after: Pose3d,
) -> Pose3d {
    apply_scaled_reference_pose_correction(current_pose, reference_before, reference_after, 1.0)
}

/// [`apply_reference_pose_correction`] across a world rescaled by `scale`,
/// as an inertial alignment does: the camera's offset from the reference is
/// in world units, so its translation scales with them (`x_c' = s·x_c`).
pub(crate) fn apply_scaled_reference_pose_correction(
    current_pose: Pose3d,
    reference_before: Pose3d,
    reference_after: Pose3d,
    scale: f64,
) -> Pose3d {
    let mut current_from_reference = Pose3d::between(&reference_before, &current_pose);
    current_from_reference.translation *= scale;
    rigid(current_from_reference.compose(&reference_after))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::SO3F64;

    fn rotation() -> Mat3F64 {
        SO3F64::exp(Vec3F64::new(0.3, -0.2, 0.9)).matrix()
    }

    fn scaled_pose(scale: f64) -> Pose3d {
        Pose3d::new(rotation() * scale, Vec3F64::new(4.0, -1.5, 12.0))
    }

    #[test]
    fn a_pose_within_tolerance_is_returned_bit_for_bit() {
        let pose = scaled_pose(1.0 + 2.5e-7);
        assert!((pose.rotation_defect() - 5e-7).abs() < 1e-9);
        let kept = rigid(pose);
        assert_eq!(kept.rotation.to_cols_array(), pose.rotation.to_cols_array());
        assert_eq!(kept.translation.to_array(), pose.translation.to_array());
    }

    #[test]
    fn a_scaled_pose_comes_back_rigid() {
        let pose = scaled_pose(1.001);
        let projected = rigid(pose);
        assert!(projected.rotation_defect() < 1e-12);
        assert_eq!(
            projected.translation.to_array(),
            pose.translation.to_array()
        );
    }

    /// Under `x' = s·Rg·x + tg` a camera `x_c = R x + t` becomes, in metric
    /// units, `R' = R Rgᵀ`, `t' = s·t − R Rgᵀ tg`; carried from its reference
    /// by the scaled correction it lands there, by the rigid one it does not.
    #[test]
    fn the_scaled_correction_follows_a_similarity_of_the_world() {
        let (scale, rg, tg) = (
            2.5,
            SO3F64::exp(Vec3F64::new(0.2, -0.1, 0.4)).matrix(),
            Vec3F64::new(0.3, -1.0, 2.0),
        );
        let transformed = |pose: Pose3d| {
            let rotation = pose.rotation * rg.transpose();
            Pose3d::new(rotation, pose.translation * scale - rotation * tg)
        };
        let reference = scaled_pose(1.0);
        let current = Pose3d::new(
            SO3F64::exp(Vec3F64::new(-0.1, 0.4, 0.2)).matrix(),
            Vec3F64::new(1.0, 2.0, -3.0),
        );
        let (before, after) = (reference, transformed(reference));
        let expected = transformed(current);
        let scaled = apply_scaled_reference_pose_correction(current, before, after, scale);
        assert!((scaled.translation - expected.translation).length() < 1e-12);
        for (a, b) in scaled
            .rotation
            .to_cols_array()
            .iter()
            .zip(expected.rotation.to_cols_array())
        {
            assert!((a - b).abs() < 1e-12);
        }
        let rigid_only = apply_reference_pose_correction(current, before, after);
        let offset = Pose3d::between(&before, &current).translation.length();
        let miss = (rigid_only.translation - expected.translation).length();
        assert!((miss - (scale - 1.0) * offset).abs() < 1e-9, "{miss}");
    }

    #[test]
    fn reference_correction_is_rigid_whichever_input_is_scaled() {
        let rigid_pose = scaled_pose(1.0);
        let other = Pose3d::new(
            SO3F64::exp(Vec3F64::new(-0.1, 0.4, 0.2)).matrix(),
            Vec3F64::new(1.0, 2.0, -3.0),
        );
        for scaled in 0..3 {
            let mut inputs = [rigid_pose, other, other.compose(&rigid_pose)];
            inputs[scaled] =
                Pose3d::new(inputs[scaled].rotation * 1.001, inputs[scaled].translation);
            let corrected = apply_reference_pose_correction(inputs[0], inputs[1], inputs[2]);
            assert!(corrected.rotation_defect() < 1e-12, "input {scaled}");
        }
    }

    /// Measures how far repeated f32 round trips, as each solve's writeback
    /// does, drift a rotation off SO(3).
    #[test]
    fn the_f32_round_trip_defect_over_100_trips() {
        let mut pose = scaled_pose(1.0);
        let mut defects = Vec::with_capacity(3);
        for trip in 1..=100 {
            pose = se3_to_pose(&pose_to_se3(&pose));
            if [1, 10, 100].contains(&trip) {
                defects.push((trip, pose.rotation_defect()));
            }
        }
        println!("f32 round-trip defect (trips, defect): {defects:?}");
        assert!(defects.iter().all(|&(_, defect)| defect < 1e-5));
    }

    #[test]
    fn precision_casts_are_element_wise_and_column_major() {
        let m = Mat3F64::from_cols_array(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);
        let m32 = mat3_to_f32(m);
        for (c, col) in [m.x_axis, m.y_axis, m.z_axis].into_iter().enumerate() {
            let col32 = m32.col(c);
            assert_eq!(col32.to_array(), [col.x as f32, col.y as f32, col.z as f32]);
        }
        let back = mat3_to_f64(m32);
        assert_eq!(back.to_cols_array(), m32.to_cols_array().map(f64::from));

        let v = Vec3F64::new(0.1, -2.5, 1e-9);
        let v32 = vec3_to_f32(v);
        assert_eq!(v32.to_array(), [v.x as f32, v.y as f32, v.z as f32]);
        assert_eq!(vec3_to_f64(v32).to_array(), v32.to_array().map(f64::from));
    }
}
