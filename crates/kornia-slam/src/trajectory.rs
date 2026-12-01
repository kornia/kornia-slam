//! Frames re-anchored to their reference keyframe's final pose at shutdown,
//! ORB-SLAM3's `SaveTrajectoryEuRoC`.

use std::collections::HashMap;

use kornia_3d::pose::Pose3d;

/// Each scored frame stored against its reference keyframe, so its pose can be
/// re-read from that keyframe's pose at shutdown. A keyframe culled by then
/// stands in through its parent, the reference keyframe it replaced, as
/// ORB-SLAM3 walks `GetParent`. Poses are `T_cw` (world to camera).
#[derive(Debug, Default)]
pub struct KeyframeAnchoredTrajectory {
    frames: Vec<AnchoredFrame>,
    /// Keyframe -> (parent keyframe, `T_kf_from_parent`), at first reference.
    parents: HashMap<usize, (usize, Pose3d)>,
    last_reference: Option<usize>,
    /// Scored frames with no reference keyframe to record against.
    unrecorded: usize,
}

#[derive(Debug)]
struct AnchoredFrame {
    timestamp_ns: i64,
    reference_kf: usize,
    /// `T_frame_from_kf`, camera frames, when the frame was scored.
    frame_from_kf: Pose3d,
    /// The causal `T_cw`, kept when no keyframe of the chain survives.
    pose_world_to_cam: Pose3d,
}

impl KeyframeAnchoredTrajectory {
    /// Records a scored frame against `reference_kf`; `pose_of(kf)` is a
    /// keyframe's current `T_cw`. A frame without a reference keyframe, or
    /// whose keyframe the map no longer holds, is counted as unrecorded.
    pub fn record(
        &mut self,
        timestamp_ns: i64,
        pose_world_to_cam: &Pose3d,
        reference_kf: Option<usize>,
        pose_of: impl Fn(usize) -> Option<Pose3d>,
    ) {
        let Some((reference_kf, reference_pose)) =
            reference_kf.and_then(|kf| pose_of(kf).map(|pose| (kf, pose)))
        else {
            self.unrecorded += 1;
            return;
        };
        // Both poses now: a pose cached from an earlier frame may predate a
        // correction that moved only one of them (R074).
        if let Some(parent) = self.last_reference
            && parent != reference_kf
            && !self.parents.contains_key(&reference_kf)
            && let Some(parent_pose) = pose_of(parent)
        {
            self.parents.insert(
                reference_kf,
                (parent, Pose3d::between(&parent_pose, &reference_pose)),
            );
        }
        self.last_reference = Some(reference_kf);
        self.frames.push(AnchoredFrame {
            timestamp_ns,
            reference_kf,
            frame_from_kf: Pose3d::between(&reference_pose, pose_world_to_cam),
            pose_world_to_cam: *pose_world_to_cam,
        });
    }

    /// Scored frames [`Self::record`] could not record.
    pub fn unrecorded(&self) -> usize {
        self.unrecorded
    }

    /// Frames recorded.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Every recorded frame as `(timestamp_ns, T_cw)` at its keyframe's final
    /// pose; `final_pose(kf)` is the keyframe's `T_cw` at shutdown, `None`
    /// once culled. A frame with no surviving keyframe up its chain keeps its
    /// causal pose and is counted in the returned total.
    pub fn final_poses(
        &self,
        final_pose: impl Fn(usize) -> Option<Pose3d>,
    ) -> (Vec<(i64, Pose3d)>, usize) {
        let mut unanchored = 0;
        let poses = self
            .frames
            .iter()
            .map(|frame| {
                let pose = match self.walk_parents(frame.reference_kf, &final_pose) {
                    Some((kf_pose, kf_from_ancestor)) => frame
                        .frame_from_kf
                        .compose(&kf_from_ancestor.compose(&kf_pose)),
                    None => {
                        unanchored += 1;
                        frame.pose_world_to_cam
                    }
                };
                (frame.timestamp_ns, pose)
            })
            .collect();
        (poses, unanchored)
    }

    /// Every recorded frame as `(timestamp_ns, keyframe, T_frame_from_kf)`
    /// against the nearest keyframe of its parent chain that `kept` holds;
    /// a frame with no such keyframe is left out.
    pub fn anchored_frames<'a>(
        &'a self,
        kept: impl Fn(usize) -> bool + 'a,
    ) -> impl Iterator<Item = (i64, usize, Pose3d)> + 'a {
        self.frames.iter().filter_map(move |frame| {
            let (kf, kf_from_ancestor) =
                self.walk_parents(frame.reference_kf, |kf| kept(kf).then_some(kf))?;
            Some((
                frame.timestamp_ns,
                kf,
                frame.frame_from_kf.compose(&kf_from_ancestor),
            ))
        })
    }

    /// The first `found(ancestor)` up the parent chain from `kf`, with
    /// `T_kf_from_ancestor`; `None` when the chain ends or loops first.
    fn walk_parents<T>(
        &self,
        kf: usize,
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
            let (parent, child_from_parent) = self.parents.get(&current)?;
            kf_from_ancestor = kf_from_ancestor.compose(child_from_parent);
            current = *parent;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3F64, Vec3F64};

    fn translation(x: f64) -> Pose3d {
        Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0))
    }

    /// Keyframe poses as a lookup, the way the system answers `pose_of`.
    fn poses(kfs: &[(usize, Pose3d)]) -> impl Fn(usize) -> Option<Pose3d> + '_ {
        |kf| kfs.iter().find(|(k, _)| *k == kf).map(|(_, pose)| *pose)
    }

    fn record(trajectory: &mut KeyframeAnchoredTrajectory, t: i64, frame_x: f64, kf: usize) {
        // Keyframe k stays at k / 10 m.
        trajectory.record(t, &translation(frame_x), Some(kf), |k| {
            Some(translation(k as f64 / 10.0))
        });
    }

    fn xs(poses: &[(i64, Pose3d)]) -> Vec<f64> {
        poses.iter().map(|(_, pose)| pose.translation.x).collect()
    }

    /// A frame follows its keyframe's final pose; a culled keyframe is
    /// reached through its parent; with no survivor the causal pose is kept.
    #[test]
    fn frames_follow_their_keyframe_or_its_parent_to_the_final_pose() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        let all = [
            (10, translation(1.0)),
            (20, translation(2.0)),
            (30, translation(3.0)),
        ];
        trajectory.record(0, &translation(1.5), Some(10), poses(&all));
        trajectory.record(1, &translation(2.5), Some(20), poses(&all));
        trajectory.record(2, &translation(3.5), Some(30), poses(&all));
        trajectory.parents.remove(&30);
        // Keyframe 10 moved by +1 m, 20 was culled, 30's chain is gone too.
        let (written, unanchored) =
            trajectory.final_poses(|kf| (kf == 10).then(|| translation(2.0)));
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

    /// R074: a loop correction moves keyframe 10 between the frame on 10 and
    /// the frame on 20. The 20-from-10 link must come from both poses after
    /// the correction, so the frame on 20 lands exactly where it was scored
    /// once 20 is culled and 10 stands in for it.
    #[test]
    fn a_parent_link_never_spans_a_correction() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        let before = [(10, translation(1.0))];
        trajectory.record(0, &translation(1.5), Some(10), poses(&before));
        // The correction shifts every keyframe by 0.4 m.
        let after = [(10, translation(1.4)), (20, translation(2.4))];
        trajectory.record(1, &translation(2.9), Some(20), poses(&after));

        let (written, unanchored) = trajectory.final_poses(|kf| (kf == 10).then(|| after[0].1));
        assert_eq!(unanchored, 0);
        assert!(
            (written[1].1.translation.x - 2.9).abs() < 1e-12,
            "{written:?}"
        );
    }

    /// R-F6: a reference sequence 10, 20, 10 gives 20 the parent 10 and 10
    /// the parent 20; a walk that finds neither ends instead of spinning.
    #[test]
    fn walk_parents_ends_on_a_cycle() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        record(&mut trajectory, 0, 1.5, 10);
        record(&mut trajectory, 1, 2.5, 20);
        record(&mut trajectory, 2, 1.5, 10);
        assert_eq!(trajectory.parents.get(&20).map(|p| p.0), Some(10));
        assert_eq!(trajectory.parents.get(&10).map(|p| p.0), Some(20));
        assert!(trajectory.walk_parents(10, |_| None::<()>).is_none());
        assert_eq!(trajectory.anchored_frames(|_| false).count(), 0);
        assert_eq!(
            trajectory
                .walk_parents(20, |kf| (kf == 10).then_some(kf))
                .map(|f| f.0),
            Some(10)
        );
    }

    /// A scored frame without a reference keyframe, or with one the map no
    /// longer holds, is counted rather than recorded.
    #[test]
    fn unrecorded_scored_frames_are_counted() {
        let mut trajectory = KeyframeAnchoredTrajectory::default();
        record(&mut trajectory, 0, 1.5, 10);
        trajectory.record(1, &translation(1.6), None, |_| None);
        trajectory.record(2, &translation(1.6), Some(10), |_| None);
        record(&mut trajectory, 3, 1.7, 10);
        assert_eq!(trajectory.frame_count(), 2);
        assert_eq!(trajectory.unrecorded(), 2);
    }
}
