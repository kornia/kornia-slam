//! Frames re-anchored to their reference keyframe's final pose at shutdown,
//! ORB-SLAM3's `SaveTrajectoryEuRoC`.

use std::collections::HashMap;

use kornia_3d::pose::Pose3d;

/// Keyframe `T_cw`s (world to camera) by frame index, and the map's world
/// scale, read at one instant.
#[derive(Debug, Clone, Default)]
pub struct KeyframePoses {
    poses: HashMap<usize, Pose3d>,
    world_scale: f64,
}

impl KeyframePoses {
    pub fn new(poses: impl IntoIterator<Item = (usize, Pose3d)>, world_scale: f64) -> Self {
        Self {
            poses: poses.into_iter().collect(),
            world_scale,
        }
    }

    /// `T_cw` of keyframe `kf`, if the map held it.
    pub fn get(&self, kf: usize) -> Option<Pose3d> {
        self.poses.get(&kf).copied()
    }

    /// See [`Map::world_scale`](crate::mapping::map::Map::world_scale).
    pub fn world_scale(&self) -> f64 {
        self.world_scale
    }
}

/// World-to-camera poses of a frame and its reference from one map state.
#[derive(Debug)]
pub struct TrajectoryAnchor {
    pose_world_to_cam: Pose3d,
    reference: Option<(usize, Pose3d)>,
    parent: Option<(usize, Pose3d)>,
    world_scale: f64,
}

/// Each scored frame stored against its reference keyframe, so its pose can be
/// re-read from that keyframe's pose at shutdown. A keyframe culled by then
/// stands in through its parent, the reference keyframe it replaced, as
/// ORB-SLAM3 walks `GetParent`. Poses are `T_cw` (world to camera).
///
/// A parent link is re-read while its keyframe is the reference, and once more
/// when it is culled, by [`Self::record_cull`]: from there on it is fixed, as
/// ORB-SLAM3 fixes `mTcp` in `KeyFrame::SetBadFlag`. A caller that removes
/// keyframes without calling it keeps the link from the keyframe's last frame
/// as the reference, which misses any later correction.
#[derive(Debug, Default)]
pub struct KeyframeAnchoredTrajectory {
    frames: Vec<AnchoredFrame>,
    /// Keyframe -> its parent link.
    parents: HashMap<usize, ParentLink>,
    last_reference: Option<usize>,
    /// Scored frames with no reference keyframe the map held.
    unreferenced: usize,
}

#[derive(Debug, Clone, Copy)]
struct ParentLink {
    parent: usize,
    /// `T_kf_from_parent`, camera frames.
    kf_from_parent: Pose3d,
    /// World scale `kf_from_parent` was measured at.
    world_scale: f64,
}

#[derive(Debug)]
struct AnchoredFrame {
    timestamp_ns: i64,
    /// `None` without a reference keyframe: the causal pose is written.
    reference_kf: Option<usize>,
    /// `T_frame_from_kf`, camera frames, when the frame was scored.
    frame_from_kf: Pose3d,
    /// World scale `frame_from_kf` was measured at.
    world_scale: f64,
    /// The causal `T_cw`, kept when no keyframe of the chain survives.
    pose_world_to_cam: Pose3d,
}

impl KeyframeAnchoredTrajectory {
    pub(crate) fn capture_anchor(
        &self,
        pose_world_to_cam: Pose3d,
        reference_kf: Option<usize>,
        world_scale: f64,
        get: impl Fn(usize) -> Option<Pose3d>,
    ) -> TrajectoryAnchor {
        let lookup = |id| get(id).map(|pose| (id, pose));
        let reference = reference_kf.and_then(lookup);
        // A repeated reference's recorded parent can differ from the last reference.
        let parent = reference
            .and_then(|(id, _)| match self.parents.get(&id) {
                Some(link) => Some(link.parent),
                None => self.last_reference.filter(|&kf| kf != id),
            })
            .and_then(lookup);
        TrajectoryAnchor {
            pose_world_to_cam,
            reference,
            parent,
            world_scale,
        }
    }

    /// Records a scored frame against `reference_kf`, with `poses` read at
    /// this frame (the reference and its parent, or [`Self::last_reference`]
    /// for a new reference). With an asynchronous mapper, use
    /// [`crate::SlamSystem::process_with_trajectory`] and [`Self::record_anchor`]
    /// so a map correction cannot land between tracking and the pose reads.
    /// A frame without a reference keyframe the map holds keeps only its
    /// causal pose and is counted as unreferenced.
    pub fn record(
        &mut self,
        timestamp_ns: i64,
        pose_world_to_cam: &Pose3d,
        reference_kf: Option<usize>,
        poses: &KeyframePoses,
    ) {
        let anchor = self.capture_anchor(
            *pose_world_to_cam,
            reference_kf,
            poses.world_scale(),
            |kf| poses.get(kf),
        );
        self.record_anchor(timestamp_ns, anchor);
    }

    /// Records the next scored frame from [`SlamSystem::process_with_trajectory`](crate::SlamSystem::process_with_trajectory).
    pub fn record_anchor(&mut self, timestamp_ns: i64, anchor: TrajectoryAnchor) {
        let TrajectoryAnchor {
            pose_world_to_cam,
            reference,
            parent,
            world_scale,
        } = anchor;
        let Some((reference_kf, reference_pose)) = reference else {
            self.unreferenced += 1;
            self.frames.push(AnchoredFrame {
                timestamp_ns,
                reference_kf: None,
                frame_from_kf: Pose3d::IDENTITY,
                world_scale,
                pose_world_to_cam,
            });
            return;
        };
        // Both poses now, while both keyframes live: a pose read earlier may
        // predate a correction that moved only one of them.
        if let Some((parent, parent_pose)) = parent {
            self.parents.insert(
                reference_kf,
                ParentLink {
                    parent,
                    kf_from_parent: Pose3d::between(&parent_pose, &reference_pose),
                    world_scale,
                },
            );
        }
        self.last_reference = Some(reference_kf);
        self.frames.push(AnchoredFrame {
            timestamp_ns,
            reference_kf: Some(reference_kf),
            frame_from_kf: Pose3d::between(&reference_pose, &pose_world_to_cam),
            world_scale,
            pose_world_to_cam,
        });
    }

    /// Fixes the parent links of the keyframes in `culled` (such as
    /// [`KeyframeCullReport::removed`](crate::mapping::culling::KeyframeCullReport::removed))
    /// at `before`, every keyframe's pose read under the map lock that removed
    /// them, before the removal. A keyframe whose parent was culled earlier is
    /// linked to the nearest ancestor `before` holds, as ORB-SLAM3 gives the
    /// children of a culled keyframe another parent; without one its link
    /// stays as recorded. Record pending anchors first: one captured before
    /// the cull would overwrite the link with older poses.
    pub fn record_cull(&mut self, culled: &[usize], before: &KeyframePoses) {
        for &kf in culled {
            if let Some(link) = self.link_at(kf, before) {
                self.parents.insert(kf, link);
            }
        }
    }

    /// `kf` linked to its nearest ancestor in `poses`, at those poses.
    fn link_at(&self, kf: usize, poses: &KeyframePoses) -> Option<ParentLink> {
        let pose = poses.get(kf)?;
        let recorded = self.parents.get(&kf)?.parent;
        // A looping chain can lead back to `kf`, which cannot stand in for itself.
        let live = |id| poses.get(id).filter(|_| id != kf).map(|pose| (id, pose));
        let ((parent, parent_pose), _) = self.walk_parents(recorded, poses.world_scale(), live)?;
        Some(ParentLink {
            parent,
            kf_from_parent: Pose3d::between(&parent_pose, &pose),
            world_scale: poses.world_scale(),
        })
    }

    /// The reference keyframe of the last frame recorded against one.
    pub fn last_reference(&self) -> Option<usize> {
        self.last_reference
    }

    /// Scored frames recorded without a reference keyframe.
    pub fn unreferenced(&self) -> usize {
        self.unreferenced
    }

    /// Frames recorded.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Every recorded frame as `(timestamp_ns, T_cw)` at its keyframe's
    /// final pose in `poses`, read at shutdown. Relative translations recorded
    /// before an inertial alignment are rescaled with the world, as ORB-SLAM3
    /// `Tracking::UpdateFrameIMU` scales its relative frame poses. A frame
    /// with no surviving keyframe up its chain, or none at all, keeps its
    /// causal pose and is counted in the returned total.
    pub fn final_poses(&self, poses: &KeyframePoses) -> (Vec<(i64, Pose3d)>, usize) {
        let final_scale = poses.world_scale();
        let mut unanchored = 0;
        let written = self
            .frames
            .iter()
            .map(|frame| {
                let anchored = frame
                    .reference_kf
                    .and_then(|kf| self.walk_parents(kf, final_scale, |kf| poses.get(kf)));
                let pose = match anchored {
                    Some((kf_pose, kf_from_ancestor)) => {
                        let frame_from_kf =
                            rescaled(&frame.frame_from_kf, final_scale / frame.world_scale);
                        frame_from_kf.compose(&kf_from_ancestor.compose(&kf_pose))
                    }
                    None => {
                        unanchored += 1;
                        frame.pose_world_to_cam
                    }
                };
                (frame.timestamp_ns, pose)
            })
            .collect();
        (written, unanchored)
    }

    /// Every recorded frame as `(timestamp_ns, keyframe, T_frame_from_kf)`
    /// against the nearest keyframe of its parent chain that `kept` holds,
    /// at the world scale it was recorded at; a frame with no such keyframe
    /// is left out. After [`Self::record_cull`], `kept` should hold only
    /// keyframes the map still holds: the chain of a keyframe culled later
    /// can skip one culled before it.
    pub fn anchored_frames<'a>(
        &'a self,
        kept: impl Fn(usize) -> bool + 'a,
    ) -> impl Iterator<Item = (i64, usize, Pose3d)> + 'a {
        self.frames.iter().filter_map(move |frame| {
            let (kf, kf_from_ancestor) =
                self.walk_parents(frame.reference_kf?, frame.world_scale, |kf| {
                    kept(kf).then_some(kf)
                })?;
            Some((
                frame.timestamp_ns,
                kf,
                frame.frame_from_kf.compose(&kf_from_ancestor),
            ))
        })
    }

    /// The first `found(ancestor)` up the parent chain from `kf`, with
    /// `T_kf_from_ancestor` at `world_scale`; `None` when the chain ends or
    /// loops first.
    fn walk_parents<T>(
        &self,
        kf: usize,
        world_scale: f64,
        found: impl Fn(usize) -> Option<T>,
    ) -> Option<(T, Pose3d)> {
        let mut kf_from_ancestor = Pose3d::IDENTITY;
        let mut current = kf;
        // A return to an older reference keyframe (A, B, A) records A's
        // parent as B after B's as A, so a chain can loop: a walk longer
        // than the parent map has revisited a keyframe.
        for _ in 0..=self.parents.len() {
            if let Some(value) = found(current) {
                return Some((value, kf_from_ancestor));
            }
            let link = self.parents.get(&current)?;
            let child_from_parent = rescaled(&link.kf_from_parent, world_scale / link.world_scale);
            kf_from_ancestor = kf_from_ancestor.compose(&child_from_parent);
            current = link.parent;
        }
        None
    }
}

/// `relative` with its translation scaled by `scale`: a relative pose between
/// two camera frames after the world was scaled by `scale`.
fn rescaled(relative: &Pose3d, scale: f64) -> Pose3d {
    Pose3d::new(relative.rotation, relative.translation * scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3F64, Vec3F64};

    fn translation(x: f64) -> Pose3d {
        Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0))
    }

    fn poses(kfs: &[(usize, f64)]) -> KeyframePoses {
        poses_at(kfs, 1.0)
    }

    fn poses_at(kfs: &[(usize, f64)], world_scale: f64) -> KeyframePoses {
        KeyframePoses::new(kfs.iter().map(|&(kf, x)| (kf, translation(x))), world_scale)
    }

    /// Keyframe k stays at k / 10 m.
    fn record(trajectory: &mut KeyframeAnchoredTrajectory, t: i64, frame_x: f64, kf: usize) {
        let kfs: Vec<_> = [10, 20, 30].map(|k| (k, k as f64 / 10.0)).to_vec();
        trajectory.record(t, &translation(frame_x), Some(kf), &poses(&kfs));
    }

    fn xs(poses: &[(i64, Pose3d)]) -> Vec<f64> {
        poses.iter().map(|(_, pose)| pose.translation.x).collect()
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    /// A frame follows its keyframe's final pose; a culled keyframe is
    /// reached through its parent; with no survivor the causal pose is kept.
    #[test]
    fn frames_follow_their_keyframe_or_its_parent_to_the_final_pose() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        let all = poses(&[(10, 1.0), (20, 2.0), (30, 3.0)]);
        trajectory.record(0, &translation(1.5), Some(10), &all);
        trajectory.record(1, &translation(2.5), Some(20), &all);
        trajectory.record(2, &translation(3.5), Some(30), &all);
        trajectory.parents.remove(&30);
        // Keyframe 10 moved by +1 m, 20 was culled, 30's chain is gone too.
        let (written, unanchored) = trajectory.final_poses(&poses(&[(10, 2.0)]));
        assert_eq!(xs(&written), vec![2.5, 3.5, 3.5]);
        assert_eq!(unanchored, 1);
    }

    /// Each frame stands on the nearest kept keyframe up its chain, with the
    /// relative pose composed along the way.
    #[test]
    fn frames_are_anchored_to_the_nearest_kept_ancestor() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        record(&mut trajectory, 0, 1.5, 10);
        record(&mut trajectory, 1, 2.5, 20);
        record(&mut trajectory, 2, 3.5, 30);
        let anchored: Vec<_> = trajectory
            .anchored_frames(|kf| kf == 10)
            .map(|(t, kf, pose)| (t, kf, pose.translation.x))
            .collect();
        assert_eq!(anchored, vec![(0, 10, 0.5), (1, 10, 1.5), (2, 10, 2.5)]);
        assert_eq!(trajectory.anchored_frames(|kf| kf == 99).count(), 0);
    }

    /// A loop correction moves keyframe 10 between the frame on 10 and the
    /// frame on 20. The 20-from-10 link comes from both poses after the
    /// correction, so the frame on 20 lands where it was scored once 20 is
    /// culled and 10 stands in for it.
    #[test]
    fn a_parent_link_never_spans_a_correction() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        trajectory.record(0, &translation(1.5), Some(10), &poses(&[(10, 1.0)]));
        // The correction shifts every keyframe by 0.4 m.
        let after = poses(&[(10, 1.4), (20, 2.4)]);
        trajectory.record(1, &translation(2.9), Some(20), &after);

        let (written, unanchored) = trajectory.final_poses(&poses(&[(10, 1.4)]));
        assert_eq!(unanchored, 0);
        assert!(near(written[1].1.translation.x, 2.9), "{written:?}");
    }

    /// Keyframe 20 is corrected relative to its parent 10 after the link
    /// exists (20 from 2 m to 3 m, 10 stays); a frame scored on 20 after the
    /// correction lands where it was scored once 20 is culled.
    #[test]
    fn a_parent_link_follows_a_correction_while_its_keyframe_is_the_reference() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        trajectory.record(0, &translation(1.5), Some(10), &poses(&[(10, 1.0)]));
        trajectory.record(
            1,
            &translation(2.5),
            Some(20),
            &poses(&[(10, 1.0), (20, 2.0)]),
        );
        trajectory.record(
            2,
            &translation(3.5),
            Some(20),
            &poses(&[(10, 1.0), (20, 3.0)]),
        );

        let (written, _) = trajectory.final_poses(&poses(&[(10, 1.0)]));
        assert!(near(written[2].1.translation.x, 3.5), "{written:?}");
    }

    /// Keyframe 20 stops being the reference at 2 m from the origin, a
    /// correction then turns it by 0.3 rad and moves it to 3 m while its
    /// parent 10 moves by 0.2 m, and it is culled. Its frame follows the
    /// relative pose of that cull through a later move of 10 and a doubling of
    /// the world, not the one from when 20 was the reference.
    #[test]
    fn a_parent_link_is_fixed_at_the_cull() {
        let turned = |angle: f64, x: f64| {
            let (sin, cos) = angle.sin_cos();
            Pose3d::new(
                Mat3F64::from_cols(
                    Vec3F64::new(cos, sin, 0.0),
                    Vec3F64::new(-sin, cos, 0.0),
                    Vec3F64::new(0.0, 0.0, 1.0),
                ),
                Vec3F64::new(x, 0.5, 0.0),
            )
        };
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        let frame = turned(0.1, 2.5);
        let recorded = [
            (10, turned(0.0, 1.0)),
            (20, turned(0.0, 2.0)),
            (30, turned(0.0, 3.0)),
        ];
        let all = KeyframePoses::new(recorded, 1.0);
        trajectory.record(0, &recorded[0].1, Some(10), &all);
        trajectory.record(1, &frame, Some(20), &all);
        trajectory.record(2, &recorded[2].1, Some(30), &all);

        let (parent, culled) = (turned(0.0, 1.2), turned(0.3, 3.0));
        let before = KeyframePoses::new([(10, parent), (20, culled), recorded[2]], 1.0);
        trajectory.record_cull(&[20], &before);

        let last = turned(-0.2, 5.0);
        let kept = KeyframePoses::new([(10, last), recorded[2]], 2.0);
        let (written, unanchored) = trajectory.final_poses(&kept);
        assert_eq!(unanchored, 0);
        // ORB-SLAM3's `Trw * mTcp * Tpw`, the relative translations doubled.
        let frame_from_kf = frame.compose(&recorded[1].1.inverse());
        let kf_from_parent = culled.compose(&parent.inverse());
        let expected = rescaled(&frame_from_kf, 2.0)
            .compose(&rescaled(&kf_from_parent, 2.0))
            .compose(&last);
        let error = written[1].1.compose(&expected.inverse());
        assert!(error.translation.length() < 1e-12, "{written:?}");
        assert!((error.rotation.x_axis.x - 1.0).abs() < 1e-12);

        // `anchored_frames` reads the same link, at the recorded scale.
        let (_, kf, frame_from_10) = trajectory.anchored_frames(|kf| kf == 10).nth(1).unwrap();
        let expected = frame_from_kf.compose(&kf_from_parent);
        assert_eq!(kf, 10);
        assert!((frame_from_10.translation - expected.translation).length() < 1e-12);
    }

    /// Keyframe 20, the parent of 30, is culled first; 30 then moves by 0.5 m
    /// and 10 by 0.1 m before 30 is culled too. 30 links straight to 10.
    #[test]
    fn a_culled_keyframe_links_past_a_parent_culled_before_it() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        for (t, kf) in [(0, 10), (1, 20), (2, 30)] {
            record(&mut trajectory, t, kf as f64 / 10.0 + 0.5, kf);
        }
        trajectory.record_cull(&[20], &poses(&[(10, 1.0), (20, 2.2), (30, 3.0)]));
        trajectory.record_cull(&[30], &poses(&[(10, 1.1), (30, 3.5)]));
        assert_eq!(trajectory.parents[&30].parent, 10);

        let (written, _) = trajectory.final_poses(&poses(&[(10, 2.0)]));
        // 2 m + (2.2 - 1.0) + 0.5, and 2 m + (3.5 - 1.1) + 0.5.
        assert!(near(written[1].1.translation.x, 3.7), "{written:?}");
        assert!(near(written[2].1.translation.x, 4.9), "{written:?}");
    }

    /// Reference sequence 10, 20, 10: with 20 gone, the chain of 10 leads only
    /// back to 10. A keyframe never becomes its own parent; its link stays.
    #[test]
    fn a_cull_with_no_live_ancestor_keeps_the_link() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        for (t, kf) in [(0, 10), (1, 20), (2, 10)] {
            record(&mut trajectory, t, 1.5, kf);
        }
        trajectory.record_cull(&[10, 99], &poses(&[(10, 4.0)]));
        let link = trajectory.parents[&10];
        assert_eq!((link.parent, link.kf_from_parent.translation.x), (20, -1.0));
        assert!(!trajectory.parents.contains_key(&99));
    }

    /// An inertial alignment doubles the world after a frame is recorded
    /// 0.5 m from its keyframe: at shutdown the frame is 1.0 m from it, as
    /// the keyframe moved from 1 m to 2 m, so it lands at 3 m, not 2.5 m.
    /// The parent link is rescaled alike.
    #[test]
    fn relative_poses_recorded_before_an_inertial_alignment_are_rescaled() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        trajectory.record(0, &translation(1.5), Some(10), &poses(&[(10, 1.0)]));
        trajectory.record(
            1,
            &translation(2.5),
            Some(20),
            &poses(&[(10, 1.0), (20, 2.0)]),
        );

        let (written, _) = trajectory.final_poses(&poses_at(&[(10, 2.0)], 2.0));
        assert!(near(written[0].1.translation.x, 3.0), "{written:?}");
        assert!(near(written[1].1.translation.x, 5.0), "{written:?}");
    }

    /// A reference sequence 10, 20, 10 gives 20 the parent 10 and 10 the
    /// parent 20; a walk that finds neither ends instead of spinning.
    #[test]
    fn walk_parents_ends_on_a_cycle() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        record(&mut trajectory, 0, 1.5, 10);
        record(&mut trajectory, 1, 2.5, 20);
        record(&mut trajectory, 2, 1.5, 10);
        assert_eq!(trajectory.parents.get(&20).map(|p| p.parent), Some(10));
        assert_eq!(trajectory.parents.get(&10).map(|p| p.parent), Some(20));
        assert!(trajectory.walk_parents(10, 1.0, |_| None::<()>).is_none());
        assert_eq!(trajectory.anchored_frames(|_| false).count(), 0);
        assert_eq!(
            trajectory
                .walk_parents(20, 1.0, |kf| (kf == 10).then_some(kf))
                .map(|f| f.0),
            Some(10)
        );
    }

    /// A scored frame without a reference keyframe the map holds is kept at
    /// its causal pose and counted, so the smoothed file has every scored
    /// frame the causal one has.
    #[test]
    fn unreferenced_frames_keep_their_causal_pose() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        record(&mut trajectory, 0, 1.5, 10);
        trajectory.record(1, &translation(1.6), None, &KeyframePoses::default());
        trajectory.record(2, &translation(1.7), Some(10), &KeyframePoses::default());
        assert_eq!(trajectory.frame_count(), 3);
        assert_eq!(trajectory.unreferenced(), 2);

        let (written, unanchored) = trajectory.final_poses(&poses(&[(10, 1.0)]));
        assert_eq!(xs(&written), vec![1.5, 1.6, 1.7]);
        assert_eq!(unanchored, 2);
    }
}
