//! Which old keyframes a newer one stands in for.

use std::collections::{HashMap, HashSet};

use kornia_3d::pose::Pose3d;

use super::Scan;
use crate::fusion::KeyframeId;
use crate::graph::{GraphError, PoseGraph};
use crate::planar::PlanarConfig;
use crate::planar::information::{laser_motion, planar_of, planar_part};
use crate::planar::odometry::exact_motion;
use crate::planar::recovery::Window;

/// A keyframe that is no longer in the graph, and the one to hang on what hung
/// on it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Retired {
    pub keyframe: KeyframeId,
    /// A newer keyframe of the same source at the same place, still in the graph.
    pub heir: KeyframeId,
    /// The body at `keyframe`, in the frame of the body at `heir`.
    pub heir_from_keyframe: Pose3d,
}

/// A scan that the graph knows well from the current one.
struct Near {
    at: usize,
    id: KeyframeId,
    body: Pose3d,
    laser: Pose3d,
}

/// The scans before the `held`th that both an older and a newer one up to
/// `current` cover.
///
/// `current` has just closed a loop: through it the graph knows how the old
/// scans near it lie to the new ones. One that it does not know to within the
/// distance of two keyframes stays, until the robot closes a loop nearer to it.
pub(super) fn covered(
    graph: &PoseGraph,
    scans: &[Scan],
    held: usize,
    current: KeyframeId,
    config: &PlanarConfig,
) -> Result<Vec<Retired>, GraphError> {
    let gate = Window {
        linear: config.min_travel,
        angular: config.min_turn,
    };
    let mount = exact_motion(config.laser_mount).delta_pose();
    let lever = laser_motion(config.laser_mount);
    let uncertainty = graph.uncertainty_of(current)?;
    let near: HashMap<KeyframeId, Pose3d> = graph
        .keyframes()
        .iter()
        .zip(uncertainty)
        .filter_map(|(&(id, body), covariance)| {
            let covariance = lever * planar_part(&covariance?) * lever.transpose();
            gate.holds(Window::of_covariance(&covariance))
                .then_some((id, body))
        })
        .collect();
    let near: Vec<Near> = scans
        .iter()
        .enumerate()
        .filter_map(|(at, scan)| {
            let &body = near.get(&scan.id)?;
            let laser = body.compose(&mount);
            let id = scan.id;
            Some(Near {
                at,
                id,
                body,
                laser,
            })
        })
        .collect();
    let covers = |by: &Near, scan: &Near| {
        (by.laser.translation - scan.laser.translation).length() < gate.linear
            && !config.is_new_place(planar_of(&by.laser.inverse().compose(&scan.laser)))
    };

    // The oldest one at each place stays too. Without any, each round would be
    // tied to the last one only, and the whole map would wander off.
    let mut oldest: Vec<&Near> = Vec::new();
    for scan in &near {
        if !oldest.iter().any(|by| covers(by, scan)) {
            oldest.push(scan);
        }
    }
    let oldest: HashSet<KeyframeId> = oldest.iter().map(|scan| scan.id).collect();
    // The first one holds the map in place.
    let first = graph.keyframes().first().map(|&(id, _)| id);
    let stays =
        |scan: &Near| scan.at >= held || Some(scan.id) == first || oldest.contains(&scan.id);
    let mut stay: Vec<&Near> = Vec::new();
    let mut retired = Vec::new();
    // From the newest on: what stands in for another one stays itself.
    for scan in near.iter().rev() {
        let heir = (!stays(scan))
            .then(|| stay.iter().find(|by| covers(by, scan)))
            .flatten();
        match heir {
            Some(by) => retired.push(Retired {
                keyframe: scan.id,
                heir: by.id,
                heir_from_keyframe: by.body.inverse().compose(&scan.body),
            }),
            None => stay.push(scan),
        }
    }
    Ok(retired)
}
