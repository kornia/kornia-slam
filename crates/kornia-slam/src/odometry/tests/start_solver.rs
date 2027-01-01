//! Checks on the motion solve before replay.

use super::*;
use crate::odometry::synthetic::{camera_to_body, stereo_views};

fn motion() -> Motion {
    Motion {
        velocity: Vec3F64::new(1.1, 0.4, -0.2),
        gravity: Vec3F64::new(0.0, 0.0, -GRAVITY_MAGNITUDE),
        bias: ImuBias::default(),
    }
}

#[test]
fn competing_scales_at_similar_cost_are_ambiguous() {
    let best = Solution {
        motion: motion(),
        points: LandmarkStore::default(),
        cost: 100.0,
    };
    let v = best.motion.velocity;
    assert!(best.ambiguous(&[(100.0, v), (101.0, v * 1.2)]));
    assert!(!best.ambiguous(&[(100.0, v), (101.0, v * 1.01), (110.0, v * 1.2)]));
}

#[test]
fn motion_and_bias_columns_match_pose_differences() {
    let noise = ImuNoise {
        gyro_noise: 1e-4,
        accel_noise: 1e-3,
        gyro_bias_noise: 1e-5,
        accel_bias_noise: 1e-4,
    };
    let start = MovingStart {
        frames: &[],
        imu: &[],
        cameras: &stereo_views(),
        t_bc: camera_to_body(),
        tuning: &VioTuning::default(),
        window_velocity: Vec3F64::ZERO,
        noise,
    };
    let mut pim = PreintegratedImu::new(ImuBias::default(), noise);
    for i in 1..=50 {
        let sample = ImuMeasurement {
            timestamp: i as f64 * 0.01,
            gyro: Vec3F64::new(0.4, -0.3, 0.2),
            accel: Vec3F64::new(2.0, 0.0, GRAVITY_MAGNITUDE),
        };
        pim.integrate(&sample, 0.01);
    }
    let pims = BTreeMap::from([(1, pim)]);
    let poses = start.poses(&pims, &motion());
    let frame = &poses[&1];
    let eps = 1e-6;
    for i in 0..12 {
        let mut d = [0.0; 3];
        d[i % 3] = eps;
        let mut moved = motion();
        let variable = match i / 3 {
            0 => &mut moved.velocity,
            1 => &mut moved.gravity,
            2 => &mut moved.bias.gyro,
            _ => &mut moved.bias.accel,
        };
        *variable += Vec3F64::from_array(d);
        let next = start.poses(&pims, &moved)[&1].pose_cw;
        let diff = frame.pose_cw.inverse().compose(&next);
        let t = diff.translation;
        let r = SO3F64::from_matrix(&diff.rotation).log();
        let delta = SVecF64::<6>::new(t.x, t.y, t.z, r.x, r.y, r.z);
        let jac = if i < 6 {
            &frame.d_motion
        } else {
            &frame.d_bias
        };
        let error = (delta.unscale(eps) - jac.column(i % 6)).norm();
        assert!(error < 1e-6, "column {i}: {error}");
    }
}
