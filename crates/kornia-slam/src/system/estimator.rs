//! Per-frame estimator state carried across frames: the IMU covariance trust
//! (OpenVINS gates on the propagated marginal, `Propagator.cpp:33-130`).
//! Each part is behind its setting; the defaults read none of it.

use std::collections::HashMap;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat15F64, SMatF64, Vec3F64};
use kornia_factors::inertial::NavState;
use kornia_factors::inertial::preintegration::propagate_state_covariance;
use kornia_sensors::imu::ImuBias;

use crate::inertial::trust::{ImuTrust, ImuTrustMode};
use crate::mapping::Keyframe;
use crate::mapping::map::ImuFactor;

use super::SlamSystem;

/// Estimator state carried across frames.
#[derive(Debug, Default)]
pub(super) struct EstimatorState {
    /// The newest keyframe's id and marginal covariance from VI-BA.
    pub(super) newest_marginal: Option<(usize, Mat15F64)>,
    /// The covariance trust of the frame at the timestamp it was taken for.
    pub(super) trust: Option<(f64, ImuTrust)>,
}

/// A keyframe's inertial state, copied out of the map.
struct KeyframeNav {
    pose_cw: Pose3d,
    velocity: Vec3F64,
    bias: ImuBias,
}

impl KeyframeNav {
    fn of(kf: &Keyframe) -> Self {
        Self {
            pose_cw: kf.frame.pose_world_to_cam,
            velocity: kf.velocity_world,
            bias: kf.imu_bias,
        }
    }

    fn nav_state(&self) -> NavState<'_> {
        NavState {
            pose_cw: &self.pose_cw,
            velocity: self.velocity,
            bias: self.bias,
        }
    }
}

impl SlamSystem {
    /// Under [`ImuTrustMode::Covariance`], decides this frame's trust from its
    /// predicted pose and caches it; the search scale goes to the tracker.
    pub(super) fn update_imu_trust(
        &mut self,
        frame_idx: usize,
        timestamp_sec: f64,
        predicted_pose: &Pose3d,
    ) {
        let ImuTrustMode::Covariance { search_sigmas } = self.tracking_config.imu_trust else {
            return;
        };
        let trust = self.covariance_trust(timestamp_sec, predicted_pose, search_sigmas);
        self.estimator.trust = Some((timestamp_sec, trust));
        self.tracker.set_search_scale_override(trust.search_scale);
        if self.debug {
            self.dbg(format!(
                "[trust] frame={frame_idx} t={timestamp_sec:.6} trusted={} sigma_px={:.2} scale={:.2}",
                u8::from(trust.trusted),
                trust.pixel_sigma.unwrap_or(f64::NAN),
                trust.search_scale.unwrap_or(f32::NAN),
            ));
        }
    }

    /// The covariance rule at `timestamp_sec`: the cached verdict of this
    /// frame, or one taken at the current pose.
    pub(super) fn cached_covariance_trust(
        &self,
        timestamp_sec: f64,
        search_sigmas: f64,
    ) -> ImuTrust {
        match self.estimator.trust {
            Some((t, trust)) if t == timestamp_sec => trust,
            _ => self.covariance_trust(timestamp_sec, &self.state.pose_world_to_cam, search_sigmas),
        }
    }

    /// Trusted while `search_sigmas` predicted pixel sigmas fit inside the
    /// widest projection search; the search scale follows the spread. Without
    /// a marginal yet, the time rule decides.
    fn covariance_trust(
        &self,
        timestamp_sec: f64,
        predicted_pose: &Pose3d,
        search_sigmas: f64,
    ) -> ImuTrust {
        let by_time = ImuTrust::by_time(self.trusted_by_time(timestamp_sec));
        if !self.state.imu_initialized {
            return by_time;
        }
        let Some(covariance) = self.predicted_covariance(timestamp_sec, predicted_pose) else {
            return by_time;
        };
        let Some(pixel_sigma) = self.pixel_sigma(&covariance, predicted_pose) else {
            return by_time;
        };
        let config = self.tracker.map_projection_config();
        let radius = f64::from(config.projection.search_radius);
        let lost_scale = f64::from(config.lost_search_scale);
        let spread = search_sigmas * pixel_sigma;
        let trusted = spread <= lost_scale * radius;
        ImuTrust {
            trusted,
            search_scale: trusted.then(|| (spread / radius).max(1.0).min(lost_scale) as f32),
            pixel_sigma: Some(pixel_sigma),
            covariance: Some(covariance),
        }
    }

    /// The newest marginal propagated along the keyframe IMU chain to the last
    /// keyframe, then through this frame's window to `predicted_pose`. `None`
    /// when no IMU edge chain links them.
    pub(super) fn predicted_covariance(
        &self,
        timestamp_sec: f64,
        predicted_pose: &Pose3d,
    ) -> Option<Mat15F64> {
        let (marginal_kf, marginal) = self.estimator.newest_marginal?;
        let last_kf = self.state.last_keyframe_idx?;
        let last_kf_sec = self.inertial.last_keyframe_timestamp_sec?;
        let gravity = self.inertial.gravity_world;
        let t_bc = self.rig.camera_to_body();
        let (mut covariance, last) = {
            let map = self.map.lock().ok()?;
            let mut edges: HashMap<usize, &ImuFactor> =
                HashMap::with_capacity(map.imu_factors().len());
            for edge in map.imu_factors() {
                edges.entry(edge.prev_kf_idx).or_insert(edge);
            }
            let mut covariance = marginal;
            let mut current = KeyframeNav::of(map.get_keyframe(marginal_kf)?);
            let mut current_idx = marginal_kf;
            // Each step moves to a later keyframe, so the chain is at most
            // the map's keyframes long.
            for _ in 0..map.keyframes().len() {
                if current_idx == last_kf {
                    break;
                }
                let edge = edges.get(&current_idx)?;
                let next = KeyframeNav::of(map.get_keyframe(edge.curr_kf_idx)?);
                covariance = propagate_state_covariance(
                    current.nav_state(),
                    &covariance,
                    next.nav_state(),
                    &edge.preintegrated,
                    &gravity,
                    t_bc.as_ref(),
                )?;
                (current, current_idx) = (next, edge.curr_kf_idx);
            }
            (current_idx == last_kf).then_some((covariance, current))?
        };
        let (preintegrated, _) =
            self.inertial
                .preintegrate_window(self.rig.imu_noise(), last_kf_sec, timestamp_sec);
        if preintegrated.dt > 0.0 {
            let frame = NavState {
                pose_cw: predicted_pose,
                velocity: self.state.velocity_world,
                bias: self.inertial.bias,
            };
            covariance = propagate_state_covariance(
                last.nav_state(),
                &covariance,
                frame,
                &preintegrated,
                &gravity,
                t_bc.as_ref(),
            )?;
        }
        Some(covariance)
    }

    /// [`pixel_sigma_px`] at `predicted_pose` and the reference keyframe's
    /// median landmark depth.
    fn pixel_sigma(&self, covariance: &Mat15F64, predicted_pose: &Pose3d) -> Option<f64> {
        let depth = self.reference_median_depth()?;
        pixel_sigma_px(
            covariance,
            predicted_pose.camera_centre(),
            self.camera.fx,
            depth,
        )
    }

    /// Median camera-frame depth of the reference keyframe's landmarks.
    fn reference_median_depth(&self) -> Option<f64> {
        let map = self.map.lock().ok()?;
        map.scene_median_depth(self.state.current_keyframe_idx?)
    }
}

/// One-sigma reprojection spread, px: `f · √(σ_θ² + (σ_c / z)²)` from the
/// largest rotation and camera-centre variances at landmark depth `z`.
/// Under `T_cw·Exp(ρ, ω)` the centre `c` moves by `δc = −ρ + [c]×ω`, so its
/// covariance is `A Σ Aᵀ` with `A = [−I | [c]×]`; the ρ block alone grows
/// with the distance from the world origin.
fn pixel_sigma_px(covariance: &Mat15F64, centre: Vec3F64, fx: f64, depth: f64) -> Option<f64> {
    let largest = |block: SMatF64<3, 3>| block.symmetric_eigenvalues().max().max(0.0);
    let a = centre_jacobian(centre);
    let pose: SMatF64<6, 6> = covariance.fixed_view::<6, 6>(0, 0).into_owned();
    let centre_covariance = a * pose * a.transpose();
    let rotation = covariance.fixed_view::<3, 3>(3, 3).into_owned();
    let spread = fx * (largest(rotation) + largest(centre_covariance) / (depth * depth)).sqrt();
    spread.is_finite().then_some(spread)
}

/// `A = [−I | [c]×]`: the centre `c`'s change `δc = A (ρ, ω)` under
/// `T_cw·Exp(ρ, ω)`.
fn centre_jacobian(centre: Vec3F64) -> SMatF64<3, 6> {
    let mut a = SMatF64::<3, 6>::zeros();
    a.fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&-SMatF64::<3, 3>::identity());
    a.fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&SMatF64::<3, 3>::new(
            0.0, -centre.z, centre.y, centre.z, 0.0, -centre.x, -centre.y, centre.x, 0.0,
        ));
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[c]×`, the cross-product matrix of `c`.
    fn hat(c: Vec3F64) -> SMatF64<3, 3> {
        SMatF64::<3, 3>::new(0.0, -c.z, c.y, c.z, 0.0, -c.x, -c.y, c.x, 0.0)
    }

    /// The state covariance of a camera centred at `centre` with isotropic
    /// centre and rotation sigmas, in `T_cw·Exp(ρ, ω)` coordinates:
    /// `ρ = [c]×ω − δc`.
    fn covariance_at(centre: Vec3F64, sigma_c: f64, sigma_theta: f64) -> Mat15F64 {
        let c = hat(centre);
        let omega = SMatF64::<3, 3>::identity() * sigma_theta.powi(2);
        let mut covariance = Mat15F64::identity() * 1e-6;
        covariance.fixed_view_mut::<3, 3>(0, 0).copy_from(
            &(SMatF64::<3, 3>::identity() * sigma_c.powi(2) + c * omega * c.transpose()),
        );
        covariance
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(c * omega));
        covariance
            .fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&(omega * c.transpose()));
        covariance.fixed_view_mut::<3, 3>(3, 3).copy_from(&omega);
        covariance
    }

    /// σ_θ 2 mrad, σ_c 5 mm, z 3 m, f 458 give 1.20 px wherever the camera
    /// is; the ρ block read as the centre's gave 2.87 px at 8.5 m and
    /// 26.06 px at 85 m.
    #[test]
    fn the_pixel_sigma_does_not_grow_with_the_distance_from_the_origin() {
        for distance in [0.0, 8.5, 85.0] {
            let centre = Vec3F64::new(
                distance / 3f64.sqrt(),
                distance / 3f64.sqrt(),
                -distance / 3f64.sqrt(),
            );
            let sigma =
                pixel_sigma_px(&covariance_at(centre, 5e-3, 2e-3), centre, 458.0, 3.0).unwrap();
            assert!((sigma - 1.192).abs() < 5e-3, "{sigma} px at {distance} m");
        }
    }
}
