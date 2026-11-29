//! Post-solve outlier erase of the local VI-BA.
//!
//! Tracking links every match into a new keyframe, outliers included, so that
//! bundle adjustment decides (ORB-SLAM3 `Tracking.cc:2259-2267`). This is the
//! deciding half: after an accepted merge, each window observation whose
//! residual at the solution fails the 95 % χ² test is unlinked (ORB-SLAM3
//! `Optimizer::LocalInertialBA`, `Optimizer.cc:2857-2902`), and a landmark
//! left with a weighted view count of 2 or less is retired
//! (`MapPoint.cc:168-201`). VI-BA only.
//!
//! The thresholds are χ² bounds, so they hold only for a residual whitened by
//! the keypoint's octave sigma, as ORB-SLAM3's `invSigma2` does. The test
//! whitens by that sigma whatever weights the solve used.

use crate::features::Descriptor;
use crate::mapping::ba::schur::ObservationResidual;
use crate::mapping::map::{Map, ObservationKey};

/// Whether local VI-BA unlinks the observations its solution rejects.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OutlierErase {
    #[default]
    Off,
    ChiSquare(ChiSquareErase),
}

/// χ² thresholds on the residual whitened by the keypoint's octave sigma.
/// The defaults are ORB-SLAM3's.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
#[non_exhaustive]
pub struct ChiSquareErase {
    /// Reprojection-only row (2 dof); 95 % is 5.991.
    pub reprojection_chi2: f64,
    /// Reprojection plus stereo depth row (3 dof); 95 % is 7.815.
    pub stereo_chi2: f64,
    /// Factor on `reprojection_chi2` for a landmark nearer than `close_range_m`.
    pub close_factor: f64,
    /// Depth along the observing camera's axis, metres (ORB-SLAM3's
    /// `mTrackDepth`, `Optimizer.cc:2862`).
    pub close_range_m: f64,
}

impl Default for ChiSquareErase {
    fn default() -> Self {
        Self {
            reprojection_chi2: 5.991,
            stereo_chi2: 7.815,
            close_factor: 1.5,
            close_range_m: 10.0,
        }
    }
}

impl OutlierErase {
    pub fn is_enabled(&self) -> bool {
        matches!(self, Self::ChiSquare(_))
    }

    /// Whether the observation is erased, `residual` whitened by its
    /// keypoint's octave sigma. Stereo rows get no close factor and no
    /// depth-sign test, as ORB-SLAM3's (`Optimizer.cc:2879`). A non-finite
    /// χ² or depth is erased: the tests are written as inlier tests, which
    /// NaN fails.
    pub fn is_outlier(&self, residual: &ObservationResidual) -> bool {
        let Self::ChiSquare(rule) = self else {
            return false;
        };
        if !residual.depth_m.is_finite() {
            return true;
        }
        if let Some(depth_chi2) = residual.depth_chi2 {
            return !within(residual.reprojection_chi2 + depth_chi2, rule.stereo_chi2);
        }
        if !in_front(residual.depth_m) {
            return true;
        }
        let threshold = if residual.depth_m < rule.close_range_m {
            rule.close_factor * rule.reprojection_chi2
        } else {
            rule.reprojection_chi2
        };
        !within(residual.reprojection_chi2, threshold)
    }
}

/// `chi2 <= bound`; false for NaN, so a NaN residual is not an inlier.
fn within(chi2: f64, bound: f64) -> bool {
    chi2 <= bound
}

/// `depth_m > 0`; false for NaN.
fn in_front(depth_m: f64) -> bool {
    depth_m > 0.0
}

/// A keyframe feature's link to a landmark, as the solve's snapshot held it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutlierLink {
    pub key: ObservationKey,
    pub landmark: usize,
    /// On the newest keyframe of the solve.
    pub newest: bool,
}

/// Observations one solve tested, counted at the solve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ErasedTested {
    pub tested: usize,
    pub tested_newest: usize,
}

/// One observation of the solve, for [`select_outliers`].
pub(crate) struct EraseCandidate<'a> {
    pub link: OutlierLink,
    pub fixed_pose: bool,
    pub residual: Option<&'a ObservationResidual>,
    /// The keypoint's octave sigma (`VisualInformation::OctaveScaled`) the
    /// residual still has to be divided by: `Some` after a solve at unit
    /// weights, whose χ² is raw px²; `None` when the solve already whitened
    /// it by that sigma.
    pub sigma_px: Option<f32>,
    /// The write-back guard kept the landmark's old position: its residual
    /// is of a position the map does not take.
    pub guarded: bool,
}

/// What [`select_outliers`] decided, for the debug line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct OutlierSelection {
    pub links: Vec<OutlierLink>,
    pub tested: ErasedTested,
    pub tested_fixed: usize,
    pub erased_newest: usize,
    pub erased_fixed: usize,
    pub depth_nonpositive: usize,
    pub guard_skipped: usize,
}

/// The candidates `rule` erases, and how many it tested.
pub(crate) fn select_outliers<'a>(
    rule: &OutlierErase,
    candidates: impl IntoIterator<Item = EraseCandidate<'a>>,
) -> OutlierSelection {
    let mut selection = OutlierSelection::default();
    for candidate in candidates {
        let Some(residual) = candidate.residual else {
            continue;
        };
        if candidate.guarded {
            selection.guard_skipped += 1;
            continue;
        }
        // Only the reprojection part: the depth χ² is whitened by the depth
        // sigma in the solve already.
        let whitened;
        let residual = match candidate.sigma_px {
            Some(sigma) => {
                whitened = ObservationResidual {
                    reprojection_chi2: residual.reprojection_chi2 / f64::from(sigma).powi(2),
                    ..*residual
                };
                &whitened
            }
            None => residual,
        };
        let newest = candidate.link.newest;
        selection.tested.tested += 1;
        selection.tested.tested_newest += usize::from(newest);
        selection.tested_fixed += usize::from(candidate.fixed_pose);
        selection.depth_nonpositive += usize::from(residual.depth_m <= 0.0);
        if rule.is_outlier(residual) {
            selection.erased_newest += usize::from(newest);
            selection.erased_fixed += usize::from(candidate.fixed_pose);
            selection.links.push(candidate.link);
        }
    }
    selection
}

/// What one erase did to the live map, with the solve's tested counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EraseReport {
    pub tested: usize,
    pub tested_newest: usize,
    pub unlinked: usize,
    pub unlinked_newest: usize,
    /// Landmarks retired by the erase: no view left, or a weighted count of 2
    /// or less.
    pub landmarks_retired: usize,
    /// Links the live map no longer holds as the solve saw them: keyframe
    /// gone, feature re-linked, or landmark culled since the snapshot.
    pub stale_links: usize,
}

/// Unlinks each `links` entry the live map still holds, then retires each
/// touched landmark left at a weighted view count of 2 or less, a stereo view
/// counting 2 (ORB-SLAM3 `MapPoint::EraseObservation`). Untouched landmarks
/// are not judged.
pub fn erase<D: Descriptor>(map: &mut Map<D>, links: &[OutlierLink]) -> EraseReport {
    let mut report = EraseReport::default();
    if links.is_empty() {
        return report;
    }
    let mut touched = Vec::with_capacity(links.len());
    for link in links {
        if !holds_link(map, link) {
            report.stale_links += 1;
            continue;
        }
        match map.unlink_observation(link.key.keyframe_idx, link.key.feature_idx) {
            Ok(Some(_)) => {
                report.unlinked += 1;
                report.unlinked_newest += usize::from(link.newest);
                touched.push(link.landmark);
            }
            Ok(None) | Err(_) => report.stale_links += 1,
        }
    }
    touched.sort_unstable();
    touched.dedup();
    for landmark in touched {
        let retired = match map.map_points().get(landmark) {
            Some(mp) if mp.culled => true,
            Some(_) if weighted_views(map, landmark) <= 2 => {
                map.remove_landmark(landmark).unwrap_or(false)
            }
            _ => false,
        };
        report.landmarks_retired += usize::from(retired);
    }
    report
}

/// The live feature still holds the snapshot's landmark, and it is live.
fn holds_link<D>(map: &Map<D>, link: &OutlierLink) -> bool {
    let held = map
        .get_keyframe(link.key.keyframe_idx)
        .and_then(|kf| kf.map_point(link.key.feature_idx));
    held == Some(link.landmark)
        && map
            .map_points()
            .get(link.landmark)
            .is_some_and(|mp| !mp.culled)
}

/// Views of a live landmark, a feature with stereo depth counting 2.
fn weighted_views<D: Descriptor>(map: &Map<D>, landmark: usize) -> usize {
    map.map_points().get(landmark).map_or(0, |mp| {
        mp.observations()
            .iter()
            .map(|obs| {
                let stereo = map
                    .get_keyframe(obs.key.keyframe_idx)
                    .is_some_and(|kf| kf.frame.stereo_depth(obs.key.feature_idx).is_some());
                if stereo { 2 } else { 1 }
            })
            .sum()
    })
}

#[cfg(test)]
#[path = "tests/outlier_erase.rs"]
mod tests;
