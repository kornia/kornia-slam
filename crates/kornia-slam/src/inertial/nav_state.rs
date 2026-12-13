//! The inertial state of one frame and its `⊞`/`⊟` on the tangent
//! `[ρ ω v b_g b_a]`.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat15F64, SMatF64, SO3F64, SVecF64, Vec3F64};
use kornia_factors::inertial::NavState;
use kornia_sensors::imu::ImuBias;

use crate::mapping::Keyframe;

/// The inertial state of one frame: world-to-camera pose, world velocity and
/// IMU bias.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameNavState {
    pub pose_cw: Pose3d,
    pub velocity: Vec3F64,
    pub bias: ImuBias,
}

impl FrameNavState {
    /// A keyframe's inertial state, copied out of the map.
    pub(crate) fn of_keyframe(kf: &Keyframe) -> Self {
        Self {
            pose_cw: kf.frame.pose_world_to_cam,
            velocity: kf.velocity_world,
            bias: kf.imu_bias,
        }
    }

    pub(crate) fn nav_state(&self) -> NavState<'_> {
        NavState {
            pose_cw: &self.pose_cw,
            velocity: self.velocity,
            bias: self.bias,
        }
    }

    /// `self ⊞ δ`, `δ` in `[ρ ω v b_g b_a]`: the pose perturbed on the right,
    /// `T_cw · Exp(ρ, ω)`, the rest additively.
    pub(crate) fn plus(&self, delta: &SVecF64<15>) -> Self {
        let rho = Vec3F64::new(delta[0], delta[1], delta[2]);
        let omega = Vec3F64::new(delta[3], delta[4], delta[5]);
        let rotation = self.pose_cw.rotation;
        Self {
            pose_cw: Pose3d::new(
                rotation * SO3F64::exp(omega).matrix(),
                self.pose_cw.translation + rotation * (SO3F64::left_jacobian(omega) * rho),
            ),
            velocity: self.velocity + Vec3F64::new(delta[6], delta[7], delta[8]),
            bias: ImuBias {
                gyro: self.bias.gyro + Vec3F64::new(delta[9], delta[10], delta[11]),
                accel: self.bias.accel + Vec3F64::new(delta[12], delta[13], delta[14]),
            },
        }
    }

    /// `self ⊟ mean` to first order, the inverse of [`Self::plus`].
    pub(crate) fn minus(&self, mean: &Self) -> SVecF64<15> {
        let rotation_mean_t = mean.pose_cw.rotation.transpose();
        let omega = SO3F64::from_matrix(&(rotation_mean_t * self.pose_cw.rotation)).log();
        let rho = rotation_mean_t * (self.pose_cw.translation - mean.pose_cw.translation);
        let velocity = self.velocity - mean.velocity;
        let gyro = self.bias.gyro - mean.bias.gyro;
        let accel = self.bias.accel - mean.bias.accel;
        let mut delta = SVecF64::<15>::zeros();
        for (k, v) in [rho, omega, velocity, gyro, accel].into_iter().enumerate() {
            delta[3 * k] = v.x;
            delta[3 * k + 1] = v.y;
            delta[3 * k + 2] = v.z;
        }
        delta
    }

    /// The Jacobian of `self ⊟ mean` (`r`) under `self ⊞ δ`:
    /// `blkdiag(R_meanᵀR, Jr⁻¹(r_ω), I₉)`, as ORB-SLAM3's prior edge.
    pub(crate) fn minus_jacobian(&self, mean: &Self, r: &SVecF64<15>) -> Mat15F64 {
        let to_block = |m: kornia_algebra::Mat3F64| {
            let c = m.to_cols_array();
            SMatF64::<3, 3>::new(c[0], c[3], c[6], c[1], c[4], c[7], c[2], c[5], c[8])
        };
        let r_omega = Vec3F64::new(r[3], r[4], r[5]);
        let mut j = Mat15F64::identity();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&to_block(
            mean.pose_cw.rotation.transpose() * self.pose_cw.rotation,
        ));
        j.fixed_view_mut::<3, 3>(3, 3)
            .copy_from(&to_block(SO3F64::right_jacobian(r_omega).inverse()));
        j
    }

    pub(crate) fn is_finite(&self) -> bool {
        let finite = |v: Vec3F64| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        self.pose_cw
            .rotation
            .to_cols_array()
            .iter()
            .all(|v| v.is_finite())
            && finite(self.pose_cw.translation)
            && finite(self.velocity)
            && finite(self.bias.gyro)
            && finite(self.bias.accel)
    }
}
