use super::{Keyframe, Map};

/// Narrowly scoped fixture helpers.
///
/// These reach the module-private numeric accessors so tests outside `map` do
/// not need them made public. Each writes estimated quantities only — counters,
/// poses, inertial state — never structure. Anything that changes which feature
/// holds which landmark goes through the canonical operations, including in
/// fixtures.
impl Map {
    /// Moves the map to a new world frame without touching its contents, as a reset or an
    /// alignment would.
    pub(crate) fn advance_world_epoch_for_test(&mut self) {
        self.world_epoch = self.world_epoch.wrapping_add(1);
    }

    /// Sets a landmark's per-frame tracking statistics directly, instead of
    /// replaying the frames that would produce them.
    pub(crate) fn set_tracking_stats_for_test(&mut self, mp_idx: usize, visible: u32, found: u32) {
        if let Some(mp) = self.map_points_mut().get_mut(mp_idx) {
            mp.n_visible = visible;
            mp.n_found = found;
        }
    }

    /// Overrides a landmark's representative descriptor, as a re-selection after a new
    /// observation would.
    pub(crate) fn set_landmark_descriptor_for_test(
        &mut self,
        mp_idx: usize,
        descriptor: crate::features::RBrief,
    ) {
        if let Some(mp) = self.map_points_mut().get_mut(mp_idx) {
            mp.descriptor = descriptor;
        }
    }

    /// Overrides a stored keyframe's pose, for fixtures that need a specific
    /// geometry rather than one produced by an estimator.
    pub(crate) fn set_keyframe_pose_for_test(
        &mut self,
        kf_idx: usize,
        pose: kornia_3d::pose::Pose3d,
    ) {
        if let Some(kf) = self.get_keyframe_mut(kf_idx) {
            kf.frame.pose_world_to_cam = pose;
        }
    }

    /// A comparable rendering of the complete stored state.
    ///
    /// For unchanged-on-error assertions: comparing two of these catches a
    /// partial write that entity counts alone would miss — a redirected
    /// association, a lost descriptor contribution, a bumped counter, a moved
    /// reference, a stale epoch, a mutated measurement.
    ///
    /// Everything `Map` owns is covered: the epoch, each keyframe's pose,
    /// velocity, bias, association slots and frame data, each landmark's
    /// position, descriptor, colour, reference, geometry, counters and
    /// records, and each IMU factor whole, preintegration and raw samples
    /// included. `Frame` and `PreintegratedImu` are rendered through `Debug`,
    /// so a new field on either joins this automatically.
    pub(crate) fn state_fingerprint_for_test(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(out, "epoch {}", self.world_epoch);
        for kf in &self.keyframes {
            let _ = writeln!(
                out,
                "kf {} vel {:?} bias {:?} slots {:?} frame {:?}",
                kf.frame.idx, kf.velocity_world, kf.imu_bias, kf.map_point_by_desc_idx, kf.frame,
            );
        }
        for (idx, mp) in self.map_points.iter().enumerate() {
            let _ = writeln!(
                out,
                "mp {idx} pos {:?} desc {:?} color {:?} ref {} oct {} normal {:?} \
                 dist {:?}..{:?} seen {}/{} culled {} obs {:?}",
                mp.position,
                mp.descriptor,
                mp.color,
                mp.keyframe_idx,
                mp.reference_octave,
                mp.mean_viewing_direction,
                mp.min_distance,
                mp.max_distance,
                mp.n_found,
                mp.n_visible,
                mp.culled,
                mp.observations(),
            );
        }
        for factor in &self.imu_factors {
            let _ = writeln!(
                out,
                "imu {} -> {} [{}, {}] walk+{} pre {} raw {}",
                factor.prev_kf_idx,
                factor.curr_kf_idx,
                factor.t0,
                factor.t1,
                factor.bias_walk_extra_s,
                preintegration_bits(&factor.preintegrated),
                hex_bits(factor.raw_samples.iter().flat_map(|m| {
                    [m.timestamp]
                        .into_iter()
                        .chain(m.gyro.to_array())
                        .chain(m.accel.to_array())
                })),
            );
        }
        out
    }

    /// Applies `edit` to each stored keyframe in insertion order, for fixtures
    /// that inject deterministic noise into poses or inertial state.
    pub(crate) fn edit_keyframes_for_test(&mut self, mut edit: impl FnMut(usize, &mut Keyframe)) {
        for (index, keyframe) in self.keyframes_mut().iter_mut().enumerate() {
            edit(index, keyframe);
        }
    }
}

use crate::features::{Features, RBrief};
use crate::frame::Frame;
use kornia_3d::pose::Pose3d;
use kornia_image::ImageSize;
use std::collections::HashSet;

pub(crate) fn test_frame(idx: usize, descriptors: Vec<[u8; 32]>) -> Frame {
    test_frame_with_pose(idx, descriptors, Pose3d::IDENTITY)
}

pub(crate) fn test_frame_with_pose(idx: usize, descriptors: Vec<[u8; 32]>, pose: Pose3d) -> Frame {
    let n = descriptors.len();
    Frame {
        idx,
        features: Features {
            keypoints_xy: (0..n).map(|i| [i as f32, i as f32]).collect(),
            orientations: Some(vec![0.0; n]),
            descriptors: descriptors.into_iter().map(RBrief).collect(),
            octaves: vec![0; n],
        },
        pose_world_to_cam: pose,
        image_size: ImageSize {
            width: 640,
            height: 480,
        },
        keypoint_colors: vec![[0; 3]; n],
        u_right: Vec::new(),
        depth: Vec::new(),
        keypoints_undist: Vec::new(),
        keypoints_raw: Vec::new(),
        rig: Default::default(),
    }
}

/// Every link is mirrored on both sides, and no feature or landmark is
/// claimed twice within a keyframe.
/// The full documented invariant, not a subset. Every rule here is one the
/// module doc promises, so a fixture that violates one is a broken fixture
/// rather than a tolerated shape.
pub(crate) fn assert_map_consistent(map: &Map) {
    // Keyframe side: each association is mirrored by a record, targets an
    // active landmark, and no landmark is claimed twice in one keyframe.
    for kf in map.keyframes() {
        let mut seen: HashSet<usize> = HashSet::new();
        for (feature, slot) in kf.map_point_by_desc_idx.iter().enumerate() {
            let Some(mp_idx) = *slot else { continue };
            let mp = &map.map_points()[mp_idx];
            assert!(!mp.culled, "kf {} links retired {mp_idx}", kf.frame.idx);
            assert!(
                mp.observations()
                    .iter()
                    .any(|o| o.key.keyframe_idx == kf.frame.idx && o.key.feature_idx == feature),
                "kf {} feature {feature} -> {mp_idx} has no matching record",
                kf.frame.idx
            );
            assert!(
                seen.insert(mp_idx),
                "landmark {mp_idx} claimed twice in one keyframe"
            );
        }
    }

    for (mp_idx, mp) in map.map_points().iter().enumerate() {
        if mp.culled {
            // Retirement is logical (develop's behaviour): a retired landmark
            // keeps its records and derived geometry. What must hold is that no
            // keyframe still links it, which the keyframe-side pass checks, and
            // that its records name only stored keyframes.
            for obs in mp.observations() {
                assert!(
                    map.get_keyframe(obs.key.keyframe_idx).is_some(),
                    "retired {mp_idx} keeps a record of removed kf {}",
                    obs.key.keyframe_idx
                );
            }
            continue;
        }

        // An active landmark is observed, and its reference is one of those
        // observations rather than a dangling id.
        assert!(
            !mp.observations().is_empty(),
            "active {mp_idx} has no observations"
        );
        assert!(
            mp.is_observed_by(mp.keyframe_idx),
            "active {mp_idx} references kf {} without observing it",
            mp.keyframe_idx
        );

        let mut kfs: HashSet<usize> = HashSet::new();
        for obs in mp.observations() {
            assert!(kfs.insert(obs.key.keyframe_idx), "duplicate observer");
            let kf = map
                .get_keyframe(obs.key.keyframe_idx)
                .expect("observer exists");
            assert_eq!(kf.map_point(obs.key.feature_idx), Some(mp_idx));

            // The referenced feature exists in both arrays, and the record
            // carries that feature's own descriptor.
            assert!(
                obs.key.feature_idx < kf.frame.features.descriptors.len()
                    && obs.key.feature_idx < kf.frame.features.keypoints_xy.len(),
                "record on kf {} feature {} is outside the feature arrays",
                obs.key.keyframe_idx,
                obs.key.feature_idx
            );
            assert_eq!(
                obs.descriptor, kf.frame.features.descriptors[obs.key.feature_idx],
                "record on kf {} feature {} carries a foreign descriptor",
                obs.key.keyframe_idx, obs.key.feature_idx
            );

            // The reference octave agrees with its feature, with the same
            // fallback insertion uses when octave data is absent.
            if obs.key.keyframe_idx == mp.keyframe_idx {
                let expected = kf
                    .frame
                    .features
                    .octaves
                    .get(obs.key.feature_idx)
                    .copied()
                    .unwrap_or(0);
                assert_eq!(
                    mp.reference_octave, expected,
                    "landmark {mp_idx} reference octave disagrees with its feature"
                );
            }
        }
    }

    // IMU edges connect stored keyframes, and each directed edge is unique.
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for factor in map.imu_factors() {
        assert!(
            map.get_keyframe(factor.prev_kf_idx).is_some()
                && map.get_keyframe(factor.curr_kf_idx).is_some(),
            "imu edge {} -> {} has a missing endpoint",
            factor.prev_kf_idx,
            factor.curr_kf_idx
        );
        assert!(
            edges.insert((factor.prev_kf_idx, factor.curr_kf_idx)),
            "duplicate imu edge {} -> {}",
            factor.prev_kf_idx,
            factor.curr_kf_idx
        );
    }
}

/// The numbers of a preintegration as bits, so renaming a type or field
/// leaves the fingerprint alone.
fn preintegration_bits(pre: &kornia_sensors::imu::PreintegratedImu) -> String {
    let noise = &pre.calib;
    let mat3 = |m: &kornia_algebra::Mat3F64| m.to_cols_array();
    hex_bits(
        mat3(&pre.delta_rotation)
            .into_iter()
            .chain(pre.delta_velocity.to_array())
            .chain(pre.delta_position.to_array())
            .chain([pre.dt])
            .chain(pre.bias.gyro.to_array())
            .chain(pre.bias.accel.to_array())
            .chain([
                noise.gyro_noise,
                noise.accel_noise,
                noise.gyro_bias_noise,
                noise.accel_bias_noise,
            ])
            .chain(pre.covariance.iter().copied())
            .chain(pre.bias_covariance.iter().copied())
            .chain(mat3(&pre.d_rotation_d_bias_gyro))
            .chain(mat3(&pre.d_velocity_d_bias_gyro))
            .chain(mat3(&pre.d_velocity_d_bias_accel))
            .chain(mat3(&pre.d_position_d_bias_gyro))
            .chain(mat3(&pre.d_position_d_bias_accel)),
    )
}

fn hex_bits(values: impl IntoIterator<Item = f64>) -> String {
    values
        .into_iter()
        // NaN payloads differ across targets; one canonical NaN keeps digests portable.
        .map(|v| format!("{:016x}", if v.is_nan() { f64::NAN } else { v }.to_bits()))
        .collect::<Vec<_>>()
        .join(" ")
}
